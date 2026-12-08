//! Port of `highs/util/HighsSolverSelect.h` and `HighsSolverSelect.cpp`:
//! the choice of an LP algorithm (dual simplex, IPX or HiPO) from cheap
//! structural features of the LP. The fitted models are the tables of
//! `HighsSolverSelectModels.h`, translated by a script into
//! `util::highs_solver_select_models`.
//!
//! # Differences in form (not in behaviour)
//!
//! - `selectSolver` takes the strategy as the `HighsInt` value of
//!   `SolverSelectStrategy` (the option `solver_select_strategy` is cast to
//!   the enumeration by the original); a value outside the enumerators
//!   falls through the original's `switch` to dual simplex, as here.
//! - `kLpFeatures` (pointers to members) is `HighsLpFeatures::feature`, a
//!   match on the index, with the names in `K_LP_FEATURE_NAMES`.
//! - `evaluateModel` and `selectSolverByHeuristic` are `static` in the
//!   original; they are public here so that the gate can count leaves.
//!
//! # Domain
//!
//! `relativeNumberOfAlmostIdentical` sorts with `std::sort`, whose
//! behaviour with NaN (not a strict weak order) is undefined: a NaN cost,
//! bound or matrix value is noted (`cxx::ub`). Every other sort order of
//! equal values gives the same result (the only equal values that differ,
//! `-0.0` and `0.0`, have a zero difference either way).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx;
use crate::cxx::ub;
use crate::lp_data::hconst::K_HIGHS_INF;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_solver_select_models::{K_S1_MODEL, K_S2_MODEL};

/// `HighsSolverSelect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighsSolverSelect {
    DualSimplex = 0,
    Ipx = 1,
    Hipo = 2,
}

/// `SolverSelectStrategy`: the values of the option
/// `solver_select_strategy` (see the original header for their effect).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverSelectStrategy {
    SimplexOnly = 0,
    ColsRowsNnz = 1,
    RankedFeatures = 2,
    Heuristic = 3,
    DualSimplex = 4,
    Ipx = 5,
    Hipo = 6,
    IpxIfLarge = 7,
    HipoIfLarge = 8,
}

/// `useSolverSelection(strategy)`: whether LPs go through solver selection
/// with this strategy.
pub fn use_solver_selection(strategy: HighsInt) -> bool {
    strategy > SolverSelectStrategy::SimplexOnly as HighsInt
}

/// `solverSelectionMayChooseIpm(strategy)`.
pub fn solver_selection_may_choose_ipm(strategy: HighsInt) -> bool {
    use_solver_selection(strategy) && strategy != SolverSelectStrategy::DualSimplex as HighsInt
}

/// `HighsLpFeatures`: all doubles, as the fitted models read them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsLpFeatures {
    pub num_row: f64,
    pub num_col: f64,
    pub num_nz: f64,
    pub num_integer_col: f64,
    pub relative_num_equalities: f64,
    pub relative_num_inequalities: f64,
    pub relative_num_ranged_rows: f64,
    pub relative_num_free_rows: f64,
    pub relative_num_cols_without_upper: f64,
    pub relative_num_cols_without_lower: f64,
    pub relative_num_free_cols: f64,
    pub relative_num_boxed_cols: f64,
    pub relative_num_singly_bounded_cols: f64,
    pub relative_num_fixed_cols: f64,
    pub relative_num_almost_identical_nonzeros: f64,
    pub relative_num_identical_obj_values: f64,
    pub relative_num_identical_rhs_values: f64,
    pub relative_max_matrix_coefficient: f64,
    pub relative_max_obj_coefficient: f64,
    pub relative_max_rhs_value: f64,
    pub max_abs_matrix_coefficient: f64,
    pub min_abs_matrix_coefficient: f64,
    pub max_abs_obj_coefficient: f64,
    pub min_abs_obj_coefficient: f64,
    pub max_abs_rhs_value: f64,
    pub min_abs_rhs_value: f64,
    pub matrix_nonzero_density: f64,
    pub avg_nonzeros_per_col: f64,
    pub avg_nonzeros_per_row: f64,
    pub relative_num_dense_rows: f64,
    pub max_nonzeros_in_row: f64,
    pub max_nonzeros_in_col: f64,
}

/// The number of features (`kLpFeatures`).
pub const K_NUM_LP_FEATURES: usize = 32;

/// The names of `kLpFeatures`, in the order that the fitted models index.
pub const K_LP_FEATURE_NAMES: [&str; K_NUM_LP_FEATURES] = [
    "num_row",
    "num_col",
    "num_nz",
    "num_integer_col",
    "relative_num_equalities",
    "relative_num_inequalities",
    "relative_num_ranged_rows",
    "relative_num_free_rows",
    "relative_num_cols_without_upper",
    "relative_num_cols_without_lower",
    "relative_num_free_cols",
    "relative_num_boxed_cols",
    "relative_num_singly_bounded_cols",
    "relative_num_fixed_cols",
    "relative_num_almost_identical_nonzeros",
    "relative_num_identical_obj_values",
    "relative_num_identical_rhs_values",
    "relative_max_matrix_coefficient",
    "relative_max_obj_coefficient",
    "relative_max_rhs_value",
    "max_abs_matrix_coefficient",
    "min_abs_matrix_coefficient",
    "max_abs_obj_coefficient",
    "min_abs_obj_coefficient",
    "max_abs_rhs_value",
    "min_abs_rhs_value",
    "matrix_nonzero_density",
    "avg_nonzeros_per_col",
    "avg_nonzeros_per_row",
    "relative_num_dense_rows",
    "max_nonzeros_in_row",
    "max_nonzeros_in_col",
];

impl HighsLpFeatures {
    /// `f.*kLpFeatures[index].second`. Domain: `index < 32` (the original
    /// reads past `kLpFeatures` otherwise).
    pub fn feature(&self, index: usize) -> f64 {
        match index {
            0 => self.num_row,
            1 => self.num_col,
            2 => self.num_nz,
            3 => self.num_integer_col,
            4 => self.relative_num_equalities,
            5 => self.relative_num_inequalities,
            6 => self.relative_num_ranged_rows,
            7 => self.relative_num_free_rows,
            8 => self.relative_num_cols_without_upper,
            9 => self.relative_num_cols_without_lower,
            10 => self.relative_num_free_cols,
            11 => self.relative_num_boxed_cols,
            12 => self.relative_num_singly_bounded_cols,
            13 => self.relative_num_fixed_cols,
            14 => self.relative_num_almost_identical_nonzeros,
            15 => self.relative_num_identical_obj_values,
            16 => self.relative_num_identical_rhs_values,
            17 => self.relative_max_matrix_coefficient,
            18 => self.relative_max_obj_coefficient,
            19 => self.relative_max_rhs_value,
            20 => self.max_abs_matrix_coefficient,
            21 => self.min_abs_matrix_coefficient,
            22 => self.max_abs_obj_coefficient,
            23 => self.min_abs_obj_coefficient,
            24 => self.max_abs_rhs_value,
            25 => self.min_abs_rhs_value,
            26 => self.matrix_nonzero_density,
            27 => self.avg_nonzeros_per_col,
            28 => self.avg_nonzeros_per_row,
            29 => self.relative_num_dense_rows,
            30 => self.max_nonzeros_in_row,
            31 => self.max_nonzeros_in_col,
            _ => panic!("kLpFeatures[{index}]: past the end"),
        }
    }

    /// The feature at `index`, mutable (for building feature vectors).
    pub fn feature_mut(&mut self, index: usize) -> &mut f64 {
        match index {
            0 => &mut self.num_row,
            1 => &mut self.num_col,
            2 => &mut self.num_nz,
            3 => &mut self.num_integer_col,
            4 => &mut self.relative_num_equalities,
            5 => &mut self.relative_num_inequalities,
            6 => &mut self.relative_num_ranged_rows,
            7 => &mut self.relative_num_free_rows,
            8 => &mut self.relative_num_cols_without_upper,
            9 => &mut self.relative_num_cols_without_lower,
            10 => &mut self.relative_num_free_cols,
            11 => &mut self.relative_num_boxed_cols,
            12 => &mut self.relative_num_singly_bounded_cols,
            13 => &mut self.relative_num_fixed_cols,
            14 => &mut self.relative_num_almost_identical_nonzeros,
            15 => &mut self.relative_num_identical_obj_values,
            16 => &mut self.relative_num_identical_rhs_values,
            17 => &mut self.relative_max_matrix_coefficient,
            18 => &mut self.relative_max_obj_coefficient,
            19 => &mut self.relative_max_rhs_value,
            20 => &mut self.max_abs_matrix_coefficient,
            21 => &mut self.min_abs_matrix_coefficient,
            22 => &mut self.max_abs_obj_coefficient,
            23 => &mut self.min_abs_obj_coefficient,
            24 => &mut self.max_abs_rhs_value,
            25 => &mut self.min_abs_rhs_value,
            26 => &mut self.matrix_nonzero_density,
            27 => &mut self.avg_nonzeros_per_col,
            28 => &mut self.avg_nonzeros_per_row,
            29 => &mut self.relative_num_dense_rows,
            30 => &mut self.max_nonzeros_in_row,
            31 => &mut self.max_nonzeros_in_col,
            _ => panic!("kLpFeatures[{index}]: past the end"),
        }
    }
}

/// `HighsSolverSelectModel`: one solver's ensemble of trees predicts its
/// regret, `initial + learning_rate * (sum of the leaves reached)`.
pub struct HighsSolverSelectModel {
    pub num_solver: HighsInt,
    pub solver: &'static [HighsSolverSelect],
    pub initial: &'static [f64],
    pub learning_rate: f64,
    pub num_tree: HighsInt,
    /// num_solver x num_tree, row-wise.
    pub root: &'static [HighsInt],
    /// `left[node] < 0`: a leaf.
    pub left: &'static [HighsInt],
    pub right: &'static [HighsInt],
    /// Index into `highsLpFeatureVector()`.
    pub feature: &'static [HighsInt],
    pub threshold: &'static [f64],
    pub value: &'static [f64],
    /// Below this many nonzeros, dual simplex is used.
    pub min_num_nz: f64,
}

/// The fitted model of strategy 1 (columns, rows, nonzeros).
pub fn s1_model() -> &'static HighsSolverSelectModel {
    &K_S1_MODEL
}

/// The fitted model of strategy 2 (ranked features).
pub fn s2_model() -> &'static HighsSolverSelectModel {
    &K_S2_MODEL
}

// Tolerance for coefficients being "almost identical": see
// relativeNumberOfAlmostIdentical
const K_ALMOST_IDENTICAL_TOL: f64 = 1e-9;
// A row is "dense" when its nonzero count exceeds this multiple of the
// mean row length, and is also at least kDenseRowMinCount long
const K_DENSE_ROW_FACTOR: f64 = 10.0;
const K_DENSE_ROW_MIN_COUNT: f64 = 10.0;

/// `relativeNumberOfAlmostIdentical(values, tol)`: the fraction of `values`
/// that lie in a cluster of size >= 2, where neighbouring sorted values join
/// a cluster when they differ by at most tol * max(1, |value|). `values` is
/// sorted in place.
fn relative_number_of_almost_identical(values: &mut [f64], tol: f64) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    if values.iter().any(|v| v.is_nan()) {
        ub::note("HighsSolverSelect: std::sort of a NaN (not a strict weak order)");
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mut num_in_cluster: usize = 0;
    let mut run: usize = 1;
    for i in 1..=n {
        let close = i < n && (values[i] - values[i - 1]) <= tol * cxx::max(1.0, values[i].abs());
        if close {
            run += 1;
        } else {
            if run >= 2 {
                num_in_cluster += run;
            }
            run = 1;
        }
    }
    num_in_cluster as f64 / n as f64
}

/// `safeRatio(numerator, denominator)`.
fn safe_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator <= 0.0 {
        return 0.0;
    }
    numerator / denominator
}

/// `computeLpFeatures(lp)`.
pub fn compute_lp_features(lp: &HighsLp) -> HighsLpFeatures {
    let mut f = HighsLpFeatures::default();
    let num_col = lp.num_col_;
    let num_row = lp.num_row_;
    let matrix = &lp.a_matrix_;
    let num_nz = matrix.num_nz();

    f.num_row = num_row as f64;
    f.num_col = num_col as f64;
    f.num_nz = num_nz as f64;

    let d_num_col = num_col as f64;
    let d_num_row = num_row as f64;
    let d_num_nz = num_nz as f64;

    // Column bounds and objective coefficients.
    let mut num_cols_without_upper: HighsInt = 0;
    let mut num_cols_without_lower: HighsInt = 0;
    let mut num_free_cols: HighsInt = 0;
    let mut num_boxed_cols: HighsInt = 0;
    let mut num_singly_bounded_cols: HighsInt = 0;
    let mut num_fixed_cols: HighsInt = 0;

    let mut max_abs_obj = 0.0;
    let mut min_abs_obj = K_HIGHS_INF;
    let mut obj_values: Vec<f64> = Vec::with_capacity(num_col.max(0) as usize);

    for i_col in 0..num_col.max(0) as usize {
        let has_lower = lp.col_lower_[i_col] > -K_HIGHS_INF;
        let has_upper = lp.col_upper_[i_col] < K_HIGHS_INF;
        if !has_upper {
            num_cols_without_upper += 1;
        }
        if !has_lower {
            num_cols_without_lower += 1;
        }
        if !has_lower && !has_upper {
            num_free_cols += 1;
        } else if has_lower && has_upper {
            if lp.col_lower_[i_col] == lp.col_upper_[i_col] {
                num_fixed_cols += 1;
            } else {
                num_boxed_cols += 1;
            }
        } else {
            num_singly_bounded_cols += 1;
        }

        let cost = lp.col_cost_[i_col];
        obj_values.push(cost);
        let abs_cost = cost.abs();
        if abs_cost > 0.0 {
            max_abs_obj = cxx::max(max_abs_obj, abs_cost);
            min_abs_obj = cxx::min(min_abs_obj, abs_cost);
        }
    }
    if min_abs_obj == K_HIGHS_INF {
        min_abs_obj = 0.0;
    }

    // Row activity bounds ("right-hand sides").
    let mut num_equalities: HighsInt = 0;
    let mut num_inequalities: HighsInt = 0;
    let mut num_ranged_rows: HighsInt = 0;
    let mut num_free_rows: HighsInt = 0;

    let mut max_abs_rhs = 0.0;
    let mut min_abs_rhs = K_HIGHS_INF;
    // one representative per row
    let mut rhs_values: Vec<f64> = Vec::with_capacity(num_row.max(0) as usize);

    for i_row in 0..num_row.max(0) as usize {
        let lower = lp.row_lower_[i_row];
        let upper = lp.row_upper_[i_row];
        let has_lower = lower > -K_HIGHS_INF;
        let has_upper = upper < K_HIGHS_INF;
        if !has_lower && !has_upper {
            num_free_rows += 1;
        } else if has_lower && has_upper {
            if lower == upper {
                num_equalities += 1;
            } else {
                num_ranged_rows += 1;
            }
        } else {
            num_inequalities += 1;
        }

        // Representative rhs: finite upper if present, else finite lower.
        if has_upper {
            rhs_values.push(upper);
        } else if has_lower {
            rhs_values.push(lower);
        }

        for k in 0..2 {
            let bound = if k == 0 { lower } else { upper };
            let abs_bound = bound.abs();
            if abs_bound > 0.0 && abs_bound < K_HIGHS_INF {
                max_abs_rhs = cxx::max(max_abs_rhs, abs_bound);
                min_abs_rhs = cxx::min(min_abs_rhs, abs_bound);
            }
        }
    }
    if min_abs_rhs == K_HIGHS_INF {
        min_abs_rhs = 0.0;
    }

    // Single pass over the constraint matrix: per-row / per-column nonzero
    // counts and coefficient magnitude statistics.
    let mut row_count: Vec<HighsInt> = vec![0; num_row.max(0) as usize];
    let mut col_count: Vec<HighsInt> = vec![0; num_col.max(0) as usize];
    let mut max_abs_matrix = 0.0;
    let mut min_abs_matrix = K_HIGHS_INF;
    let mut abs_matrix_values: Vec<f64> = Vec::with_capacity(num_nz.max(0) as usize);

    let colwise = matrix.is_colwise();
    let num_major = if colwise { num_col } else { num_row };
    let have_matrix = num_nz > 0 && matrix.start_.len() as HighsInt >= num_major + 1;
    if have_matrix {
        for major in 0..num_major.max(0) as usize {
            let from = matrix.start_[major];
            let to = matrix.start_[major + 1];
            if colwise {
                col_count[major] = to - from;
            } else {
                row_count[major] = to - from;
            }
            for el in from.max(0) as usize..to.max(0) as usize {
                let minor = matrix.index_[el] as usize;
                if colwise {
                    row_count[minor] += 1;
                } else {
                    col_count[minor] += 1;
                }
                let abs_value = matrix.value_[el].abs();
                abs_matrix_values.push(abs_value);
                if abs_value > 0.0 {
                    max_abs_matrix = cxx::max(max_abs_matrix, abs_value);
                    min_abs_matrix = cxx::min(min_abs_matrix, abs_value);
                }
            }
        }
    }
    if min_abs_matrix == K_HIGHS_INF {
        min_abs_matrix = 0.0;
    }

    let mut max_row_count: HighsInt = 0;
    for &count in &row_count {
        max_row_count = cxx::max(max_row_count, count);
    }
    let mut max_col_count: HighsInt = 0;
    for &count in &col_count {
        max_col_count = cxx::max(max_col_count, count);
    }

    let mean_row_count = safe_ratio(d_num_nz, d_num_row);
    let dense_row_threshold = cxx::max(K_DENSE_ROW_FACTOR * mean_row_count, K_DENSE_ROW_MIN_COUNT);
    let mut num_dense_rows: HighsInt = 0;
    for &count in &row_count {
        if count as f64 > dense_row_threshold {
            num_dense_rows += 1;
        }
    }

    // Assemble the feature record.
    // How constrained is the problem?
    f.relative_num_equalities = safe_ratio(num_equalities as f64, d_num_row);
    f.relative_num_inequalities = safe_ratio(num_inequalities as f64, d_num_row);
    f.relative_num_ranged_rows = safe_ratio(num_ranged_rows as f64, d_num_row);
    f.relative_num_free_rows = safe_ratio(num_free_rows as f64, d_num_row);
    f.relative_num_cols_without_upper = safe_ratio(num_cols_without_upper as f64, d_num_col);
    f.relative_num_cols_without_lower = safe_ratio(num_cols_without_lower as f64, d_num_col);
    f.relative_num_free_cols = safe_ratio(num_free_cols as f64, d_num_col);
    f.relative_num_boxed_cols = safe_ratio(num_boxed_cols as f64, d_num_col);
    f.relative_num_singly_bounded_cols = safe_ratio(num_singly_bounded_cols as f64, d_num_col);
    f.relative_num_fixed_cols = safe_ratio(num_fixed_cols as f64, d_num_col);

    // How degenerate is the problem?
    f.relative_num_almost_identical_nonzeros = relative_number_of_almost_identical(&mut abs_matrix_values, K_ALMOST_IDENTICAL_TOL);
    f.relative_num_identical_obj_values = relative_number_of_almost_identical(&mut obj_values, 0.0);
    f.relative_num_identical_rhs_values = relative_number_of_almost_identical(&mut rhs_values, 0.0);

    // How stable is the problem?
    f.max_abs_matrix_coefficient = max_abs_matrix;
    f.min_abs_matrix_coefficient = min_abs_matrix;
    f.max_abs_obj_coefficient = max_abs_obj;
    f.min_abs_obj_coefficient = min_abs_obj;
    f.max_abs_rhs_value = max_abs_rhs;
    f.min_abs_rhs_value = min_abs_rhs;
    f.relative_max_matrix_coefficient = safe_ratio(max_abs_matrix, min_abs_matrix);
    f.relative_max_obj_coefficient = safe_ratio(max_abs_obj, min_abs_obj);
    f.relative_max_rhs_value = safe_ratio(max_abs_rhs, min_abs_rhs);

    // How dense is the problem?
    f.matrix_nonzero_density = safe_ratio(d_num_nz, d_num_row * d_num_col);
    f.avg_nonzeros_per_col = safe_ratio(d_num_nz, d_num_col);
    f.avg_nonzeros_per_row = safe_ratio(d_num_nz, d_num_row);
    f.relative_num_dense_rows = safe_ratio(num_dense_rows as f64, d_num_row);
    f.max_nonzeros_in_row = max_row_count as f64;
    f.max_nonzeros_in_col = max_col_count as f64;

    f
}

/// `highsLpFeatureVector(features)`: (name, value) pairs in the order that
/// the fitted models index.
pub fn highs_lp_feature_vector(f: &HighsLpFeatures) -> Vec<(Vec<u8>, f64)> {
    let mut feature = Vec::new();
    for (k, name) in K_LP_FEATURE_NAMES.iter().enumerate() {
        feature.push((name.as_bytes().to_vec(), f.feature(k)));
    }
    feature
}

/// `highsLpFeatureNames()`.
pub fn highs_lp_feature_names() -> Vec<Vec<u8>> {
    let mut names = Vec::new();
    for name in K_LP_FEATURE_NAMES.iter() {
        names.push(name.as_bytes().to_vec());
    }
    names
}

/// `selectSolverByHeuristic(f)` (`static` in the original).
pub fn select_solver_by_heuristic(f: &HighsLpFeatures) -> HighsSolverSelect {
    // NOTE: provisional heuristic
    if f.num_nz == 0.0 || f.num_row == 0.0 || f.num_col == 0.0 {
        return HighsSolverSelect::DualSimplex;
    }

    let large = f.num_nz > 500000.0;
    let very_large = f.num_nz > 5000000.0;
    let dense = f.matrix_nonzero_density > 1e-2 || f.avg_nonzeros_per_row > 25.0 || f.relative_num_dense_rows > 1e-2;
    let ill_conditioned = f.relative_max_matrix_coefficient > 1e8 || f.relative_max_rhs_value > 1e8;

    // Simplex is the safe default for small, sparse, well-scaled models: it
    // thrives on sparsity and warm-starts cheaply.
    if !large && !dense {
        return HighsSolverSelect::DualSimplex;
    }

    // Large and/or dense: an interior-point method amortises the
    // factorisation cost better. Keep ill-conditioned models on IPX; send
    // the very largest well-scaled models to HiPO.
    if very_large && !ill_conditioned {
        return HighsSolverSelect::Hipo;
    }
    HighsSolverSelect::Ipx
}

/// The leaf that tree `t` of solver `s` reaches for `f` (the inner loop of
/// `evaluateModel`).
pub fn model_leaf(model: &HighsSolverSelectModel, s: HighsInt, t: HighsInt, f: &HighsLpFeatures) -> usize {
    let mut node = model.root[(s * model.num_tree + t) as usize] as usize;
    while model.left[node] >= 0 {
        // The trees were fitted by scikit-learn, which compares in single
        // precision
        let value = f.feature(model.feature[node] as usize) as f32;
        node = if value as f64 <= model.threshold[node] { model.left[node] } else { model.right[node] } as usize;
    }
    node
}

/// `evaluateModel(model, f)` (`static` in the original): each solver's
/// trees predict its regret, and the smallest is selected.
pub fn evaluate_model(model: &HighsSolverSelectModel, f: &HighsLpFeatures) -> HighsSolverSelect {
    if f.num_nz < model.min_num_nz {
        return HighsSolverSelect::DualSimplex;
    }
    let mut best_solver = HighsSolverSelect::DualSimplex;
    let mut best_regret = K_HIGHS_INF;
    for s in 0..model.num_solver {
        let mut sum = 0.0;
        for t in 0..model.num_tree {
            let node = model_leaf(model, s, t, f);
            sum += model.value[node];
        }
        let regret = model.initial[s as usize] + model.learning_rate * sum;
        if regret < best_regret {
            best_regret = regret;
            best_solver = model.solver[s as usize];
        }
    }
    best_solver
}

/// `selectSolver(lp, strategy)`: the solver that the strategy (a
/// `SolverSelectStrategy` value) chooses for the LP.
pub fn select_solver(lp: &HighsLp, strategy: HighsInt) -> HighsSolverSelect {
    const SIMPLEX_ONLY: HighsInt = SolverSelectStrategy::SimplexOnly as HighsInt;
    const COLS_ROWS_NNZ: HighsInt = SolverSelectStrategy::ColsRowsNnz as HighsInt;
    const RANKED_FEATURES: HighsInt = SolverSelectStrategy::RankedFeatures as HighsInt;
    const HEURISTIC: HighsInt = SolverSelectStrategy::Heuristic as HighsInt;
    const DUAL_SIMPLEX: HighsInt = SolverSelectStrategy::DualSimplex as HighsInt;
    const IPX: HighsInt = SolverSelectStrategy::Ipx as HighsInt;
    const HIPO: HighsInt = SolverSelectStrategy::Hipo as HighsInt;
    const IPX_IF_LARGE: HighsInt = SolverSelectStrategy::IpxIfLarge as HighsInt;
    const HIPO_IF_LARGE: HighsInt = SolverSelectStrategy::HipoIfLarge as HighsInt;
    match strategy {
        SIMPLEX_ONLY => HighsSolverSelect::DualSimplex,
        COLS_ROWS_NNZ => {
            // Only the size features are used, so don't compute the rest
            let f = HighsLpFeatures {
                num_row: lp.num_row_ as f64,
                num_col: lp.num_col_ as f64,
                num_nz: lp.a_matrix_.num_nz() as f64,
                ..HighsLpFeatures::default()
            };
            evaluate_model(&K_S1_MODEL, &f)
        }
        RANKED_FEATURES => {
            // The model chooses dual simplex below min_num_nz, so don't pay
            // for the features
            if (lp.a_matrix_.num_nz() as f64) < K_S2_MODEL.min_num_nz {
                return HighsSolverSelect::DualSimplex;
            }
            evaluate_model(&K_S2_MODEL, &compute_lp_features(lp))
        }
        HEURISTIC => select_solver_by_heuristic(&compute_lp_features(lp)),
        DUAL_SIMPLEX => HighsSolverSelect::DualSimplex,
        IPX => HighsSolverSelect::Ipx,
        HIPO => HighsSolverSelect::Hipo,
        IPX_IF_LARGE | HIPO_IF_LARGE => {
            if (lp.a_matrix_.num_nz() as f64) < K_S2_MODEL.min_num_nz {
                return HighsSolverSelect::DualSimplex;
            }
            if strategy == IPX_IF_LARGE {
                HighsSolverSelect::Ipx
            } else {
                HighsSolverSelect::Hipo
            }
        }
        _ => HighsSolverSelect::DualSimplex,
    }
}
