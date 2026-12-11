//! Serial simplex path from HiGHS v1.16.1 HighsLpRelaxation.cpp (MIT).

use super::highs_clique_table::HighsCliqueTable;
use super::highs_cut_pool::HighsCutPool;
use super::highs_domain::BoundHistory;
use super::highs_implications::HighsImplications;
use super::highs_pseudocost::HighsPseudocost;
use crate::highs::Highs;
use crate::lp_data::hconst::{HighsBasisStatus, HighsModelStatus, HighsVarType, ObjSense, K_CALLBACK_SIMPLEX_INTERRUPT, K_SOLUTION_STATUS_FEASIBLE};
use crate::lp_data::highs_callback::HighsCallbackFunctionType;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::{HighsBasis, HighsProfiling};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::{fractionality, term_is_zero};
use crate::util::hvector::HVector;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpRow {
    Model(HighsInt),
    Cut { pool: HighsInt, index: HighsInt },
}

pub struct LpCuts<'a> {
    pub pool: &'a [HighsInt],
    pub index: &'a [HighsInt],
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub starts: &'a [HighsInt],
    pub columns: &'a [HighsInt],
    pub values: &'a [f64],
}

#[derive(Clone, Copy, Debug)]
pub struct LpResult {
    pub call_status: HighsStatus,
    pub model_status: HighsModelStatus,
    pub simplex_iterations: HighsInt,
}

/// The simplex iterate used for temporary strong-branching LPs.
pub(crate) struct BranchingIterate {
    saved: bool,
}

impl BranchingIterate {
    pub(crate) fn new() -> Self {
        Self { saved: false }
    }

    pub(crate) fn solve(
        &mut self, lp: &mut HighsLpRelaxation, domain: &mut BoundHistory<'_>,
        remaining_time: f64, iteration_limit: HighsInt, objective_limit: f64,
    ) -> Result<LpStatus, HighsStatus> {
        if !self.saved {
            let status = lp.solver.put_iterate();
            if status == HighsStatus::Error {
                return Err(status);
            }
        }
        let status = lp.flush_domain(domain, false);
        if status == HighsStatus::Error {
            return Err(status);
        }
        if self.saved {
            let status = lp.solver.get_iterate();
            if status == HighsStatus::Error {
                return Err(status);
            }
        }
        self.saved = true;
        let result = lp.run(remaining_time, iteration_limit, objective_limit);
        Ok(lp.classify(result, domain.feasibility_tolerance()))
    }

    pub(crate) fn restore(
        self, lp: &mut HighsLpRelaxation, domain: &mut BoundHistory<'_>,
        remaining_time: f64, iteration_limit: HighsInt, objective_limit: f64,
    ) -> HighsStatus {
        if !self.saved {
            return HighsStatus::Ok;
        }
        if lp.flush_domain(domain, false) == HighsStatus::Error || lp.solver.get_iterate() == HighsStatus::Error {
            return HighsStatus::Error;
        }
        let result = lp.run(remaining_time, iteration_limit, objective_limit);
        lp.classify(result, domain.feasibility_tolerance());
        result.call_status
    }
}

pub struct DualProof {
    pub columns: Vec<HighsInt>,
    pub values: Vec<f64>,
    pub rhs: f64,
}

impl DualProof {
    pub fn violated_by_domain(&self, lower: &[f64], upper: &[f64], tolerance: f64) -> bool {
        let mut violation = HighsCDouble::from(-self.rhs);
        for (&col, &value) in self.columns.iter().zip(&self.values) {
            let bound = if value > 0.0 { lower[col as usize] } else { upper[col as usize] };
            if !bound.is_finite() {
                return false;
            }
            violation += value * bound;
        }
        violation > tolerance
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum LpStatus {
    #[default]
    NotSet,
    Optimal,
    Infeasible,
    UnscaledDualFeasible,
    UnscaledPrimalFeasible,
    UnscaledInfeasible,
    Unbounded,
    Error,
}

impl LpStatus {
    pub fn dual_feasible(self) -> bool {
        matches!(self, Self::Optimal | Self::UnscaledDualFeasible)
    }

    pub(crate) fn primal_feasible(self) -> bool {
        matches!(self, Self::Optimal | Self::UnscaledPrimalFeasible)
    }

    pub(crate) fn has_point(self) -> bool {
        self.dual_feasible() || self.primal_feasible() || self == Self::UnscaledInfeasible
    }
}

/// Model indices and lock counts used by the serial LP and its rounding step.
pub struct LpResolveModel<'a> {
    model: &'a HighsLp,
    integral_cols: Vec<HighsInt>,
    uplocks: Vec<HighsInt>,
    downlocks: Vec<HighsInt>,
}

impl<'a> LpResolveModel<'a> {
    pub fn new(model: &'a HighsLp, domain: &BoundHistory<'_>) -> Self {
        let ncol = model.num_col_ as usize;
        let mut uplocks = vec![0; ncol];
        let mut downlocks = vec![0; ncol];
        let matrix = &model.a_matrix_;
        for col in 0..ncol {
            for entry in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                let row = matrix.index_[entry] as usize;
                let negative = matrix.value_[entry] < 0.0;
                if model.row_lower_[row].is_finite() {
                    if negative {
                        uplocks[col] += 1;
                    } else {
                        downlocks[col] += 1;
                    }
                }
                if model.row_upper_[row].is_finite() {
                    if negative {
                        downlocks[col] += 1;
                    } else {
                        uplocks[col] += 1;
                    }
                }
            }
        }
        let mut result = Self {
            model,
            integral_cols: (0..model.num_col_)
                .filter(|&col| domain.variable_type(col) != HighsVarType::Continuous)
                .collect(),
            uplocks,
            downlocks,
        };
        result.remove_fixed_indices(domain);
        result
    }

    pub fn remove_fixed_indices(&mut self, domain: &BoundHistory<'_>) {
        let (lower, upper) = domain.bounds();
        self.integral_cols.retain(|&col| lower[col as usize] != upper[col as usize]);
    }

    pub(crate) fn integral_columns(&self) -> &[HighsInt] {
        &self.integral_cols
    }

    pub(crate) fn locks(&self, col: HighsInt) -> (HighsInt, HighsInt) {
        let col = col as usize;
        (self.uplocks[col], self.downlocks[col])
    }

    pub fn objective(&self, point: &[f64]) -> f64 {
        let mut sum = HighsCDouble::from(0.0);
        for (&value, &cost) in point.iter().zip(&self.model.col_cost_) {
            sum += HighsCDouble::from(value) * cost;
        }
        sum.into()
    }

    pub(crate) fn objective_lower_bound(&self, domain: &BoundHistory<'_>) -> f64 {
        let (lower, upper) = domain.bounds();
        let mut sum = HighsCDouble::default();
        for (col, &cost) in self.model.col_cost_.iter().enumerate() {
            if cost != 0.0 {
                let bound = if cost > 0.0 { lower[col] } else { upper[col] };
                if !bound.is_finite() {
                    return f64::NEG_INFINITY;
                }
                sum += HighsCDouble::from(bound) * cost;
            }
        }
        sum.into()
    }

    pub fn check_solution(&self, point: &[f64], feastol: f64) -> bool {
        self.check_point(point, feastol, |value, lower, upper| value >= lower - feastol && value <= upper + feastol)
    }

    pub(crate) fn verify_original_point(&self, point: &[f64], tolerances: (f64, f64)) -> bool {
        let (feasibility, integrality) = tolerances;
        self.check_point(point, integrality, |value, lower, upper| {
            (!lower.is_finite() || lower - value <= feasibility)
                && (!upper.is_finite() || value - upper <= feasibility)
        })
    }

    fn check_point(
        &self, point: &[f64], feastol: f64, within_bounds: impl Fn(f64, f64, f64) -> bool,
    ) -> bool {
        let model = self.model;
        if point.len() != model.num_col_ as usize
            || point.iter().enumerate().any(|(col, &value)| {
                !value.is_finite()
                    || !within_bounds(value, model.col_lower_[col], model.col_upper_[col])
                    || (model.integrality_[col] == HighsVarType::Integer
                        && fractionality(value).0 > feastol)
            })
        {
            return false;
        }
        let mut rows = Vec::new();
        model.a_matrix_.product(&mut rows, point);
        rows.iter().enumerate().all(|(row, &value)| {
            value.is_finite() && within_bounds(value, model.row_lower_[row], model.row_upper_[row])
        })
    }
}

pub struct HighsLpRelaxation {
    solver: Highs,
    rows: Vec<LpRow>,
    row_age: Vec<HighsInt>,
    age_epoch: HighsInt,
    last_aged_at: u64,
    age_limit: HighsInt,
    lower: Vec<f64>,
    upper: Vec<f64>,
    pub simplex_iterations: u64,
    pub status: LpStatus,
    pub objective: f64,
    pub fractional: Vec<(HighsInt, f64)>,
    max_fractional: u64,
    solved: u64,
    pub average_iterations: f64,
}

impl HighsLpRelaxation {
    /// Load the minimization model owned by the MIP solver, including the
    /// active domain bounds. The MIP layer owns the objective offset.
    pub fn new(
        mut model: HighsLp,
        lower: &[f64],
        upper: &[f64],
        options: &HighsOptions,
        presolve: bool,
    ) -> Result<Self, HighsStatus> {
        let n = model.num_col_ as usize;
        if lower.len() != n || upper.len() != n || model.sense_ != ObjSense::Minimize {
            return Err(HighsStatus::Error);
        }
        model.col_lower_.copy_from_slice(lower);
        model.col_upper_.copy_from_slice(upper);
        model.integrality_.clear();
        model.offset_ = 0.0;
        let rows: Vec<_> = (0..model.num_row_).map(LpRow::Model).collect();
        let mut solver = Highs::new();
        solver.set_option_value_bool("output_flag", false);
        solver.set_option_value_int("threads", 1);
        solver.set_option_value_int("random_seed", options.random_seed);
        solver.set_option_value_string("solver", "simplex");
        solver.set_option_value_string("presolve", if presolve { "on" } else { "off" });
        solver.set_option_value_double(
            "primal_feasibility_tolerance",
            options.mip_feasibility_tolerance,
        );
        solver.set_option_value_double(
            "dual_feasibility_tolerance",
            options.mip_feasibility_tolerance * 0.1,
        );
        let status = solver.pass_model_lp(model);
        if status == HighsStatus::Error {
            return Err(status);
        }
        solver.initialize_single_threaded_profiling(Some(Rc::new(RefCell::new(HighsProfiling::default()))));
        Ok(Self {
            solver,
            row_age: vec![0; rows.len()],
            age_epoch: 0,
            last_aged_at: u64::MAX,
            age_limit: options.mip_lp_age_limit,
            rows,
            lower: Vec::with_capacity(n),
            upper: Vec::with_capacity(n),
            simplex_iterations: 0,
            status: LpStatus::NotSet,
            objective: f64::NEG_INFINITY,
            fractional: Vec::new(),
            max_fractional: 0,
            solved: 0,
            average_iterations: 0.0,
        })
    }

    pub fn solver(&self) -> &Highs {
        &self.solver
    }

    pub(super) fn install_pool_cuts(
        &mut self, pool: &mut HighsCutPool, domain: &BoundHistory<'_>,
    ) -> Result<usize, HighsStatus> {
        let point = self.solver.get_solution();
        if !point.value_valid {
            return Err(HighsStatus::Error);
        }
        let (lower, upper) = domain.bounds();
        let selected = pool.separate(&point.col_value, lower, upper, domain.feasibility_tolerance());
        let cuts = selected.as_lp_cuts();
        let count = cuts.index.len();
        if count != 0 && self.add_cuts(cuts) == HighsStatus::Error {
            pool.cancel_selection(selected.as_lp_cuts().index);
            return Err(HighsStatus::Error);
        }
        Ok(count)
    }

    pub(super) fn set_interrupt_callback(&mut self, callback: HighsCallbackFunctionType) {
        self.solver.set_callback(Some(callback));
        self.solver.start_callback(K_CALLBACK_SIMPLEX_INTERRUPT);
    }

    pub(super) fn copy_for_heuristic(&self, options: &HighsOptions) -> Result<Self, HighsStatus> {
        let model = self.solver.get_lp();
        let mut local = Self::new(model.clone(), &model.col_lower_, &model.col_upper_, options, false)?;
        if local.solver.pass_options(&self.solver.get_options()) == HighsStatus::Error
            || local.restore_basis(self.solver.get_basis()) == HighsStatus::Error
        {
            return Err(HighsStatus::Error);
        }
        local.rows.clone_from(&self.rows);
        local.solver.set_option_value_string("presolve", "off");
        Ok(local)
    }

    pub(super) fn use_pump_objective(&mut self, mask: &[HighsInt], cost: &[f64]) -> HighsStatus {
        use crate::simplex::simplex_const::K_SIMPLEX_STRATEGY_PRIMAL;
        self.solver.set_option_value_int("simplex_strategy", K_SIMPLEX_STRATEGY_PRIMAL);
        self.solver.set_option_value_double("primal_simplex_bound_perturbation_multiplier", 0.0);
        self.solver.change_cols_cost_by_mask(Some(mask), Some(cost))
    }

    pub(crate) fn sparse_basis_inverse_row(&mut self, row: HighsInt, buffer: &mut HVector) -> HighsStatus {
        self.solver.get_basis_inverse_row_sparse(row, buffer)
    }

    pub fn best_estimate(&self, model: &LpResolveModel<'_>, pseudocost: &HighsPseudocost, tolerance: f64) -> f64 {
        let mut estimate = HighsCDouble::from(self.objective);
        if !self.fractional.is_empty() {
            let offset = tolerance * self.objective.abs().max(1.0) / model.integral_cols.len() as f64;
            let mut increase = HighsCDouble::default();
            for &(col, value) in &self.fractional {
                let col = col as usize;
                let up = pseudocost.pseudocost_with_offset(col, value, offset, true);
                let down = pseudocost.pseudocost_with_offset(col, value, offset, false);
                increase += up.min(down);
            }
            estimate += f64::from(increase);
        }
        estimate.into()
    }

    pub fn degeneracy(&self, domain: &BoundHistory<'_>) -> f64 {
        let basis = self.solver.get_basis();
        let point = self.solver.get_solution();
        if !basis.valid || !point.dual_valid {
            return 1.0;
        }
        let tolerance = self.solver.get_info().max_dual_infeasibility;
        let lp = self.solver.get_lp();
        let mut fixed_rows = 0;
        let mut inequalities = 0;
        let mut basic_equalities = 0;
        for row in 0..lp.num_row_ as usize {
            let basic = basis.row_status[row] == HighsBasisStatus::Basic;
            if lp.row_lower_[row] != lp.row_upper_[row] {
                inequalities += 1;
                fixed_rows += HighsInt::from(!basic && point.row_dual[row].abs() > tolerance);
            } else {
                basic_equalities += HighsInt::from(basic);
            }
        }
        let (lo, hi) = domain.bounds();
        let mut prior_fixed = 0;
        let mut fixed_columns = 0;
        for col in 0..lp.num_col_ as usize {
            if basis.col_status[col] != HighsBasisStatus::Basic {
                if point.col_dual[col].abs() > tolerance {
                    fixed_columns += 1;
                } else {
                    prior_fixed += HighsInt::from(lo[col] == hi[col]);
                }
            }
        }
        let total = lp.num_col_ + inequalities + basic_equalities - prior_fixed;
        let base = total - lp.num_row_;
        let fixed = fixed_columns + fixed_rows;
        let share = if base > 0 { 1.0 - fixed as f64 / base as f64 } else { 0.0 };
        let ratio = if lp.num_row_ > 0 { (total - fixed) as f64 / lp.num_row_ as f64 } else { 1.0 };
        let share_factor = if share < 0.8 { 1.0 } else { crate::cxx::libm::pow(10.0, 10.0 * (share - 0.7)) };
        let ratio_factor = if ratio < 2.0 { 1.0 } else { 10.0 * ratio };
        share_factor * ratio_factor
    }

    pub fn rows(&self) -> &[LpRow] {
        &self.rows
    }

    pub fn slack_bounds(&self, row: HighsInt, domain: &BoundHistory<'_>, cuts: &HighsCutPool) -> Option<(f64, f64)> {
        let lp = self.solver.get_lp();
        let lo = lp.row_lower_[row as usize];
        let hi = lp.row_upper_[row as usize];
        match self.rows[row as usize] {
            LpRow::Model(source) => {
                let (min, max) = domain.row_activities(source)?;
                let low = if lo.is_finite() || min.num_infinite != 0 { lo } else { min.finite.into() };
                let high = if hi.is_finite() || max.num_infinite != 0 { hi } else { max.finite.into() };
                Some((low, high))
            }
            LpRow::Cut { pool: 0, index } => {
                let (columns, values, _) = cuts.row(index);
                let min = domain.compute_min_activity(columns, values);
                let low = if min.num_infinite == 0 { min.finite.into() } else { f64::NEG_INFINITY };
                Some((low, hi))
            }
            LpRow::Cut { .. } => None,
        }
    }

    pub fn finish_root_presolve(&mut self) {
        self.solver.set_option_value_string("presolve", "off");
        self.solver.set_option_value_string("parallel", "off");
    }

    pub fn flush_domain(&mut self, domain: &mut BoundHistory<'_>, continuous: bool) -> HighsStatus {
        if !continuous {
            domain.remove_continuous_changed_cols();
        }
        let columns = domain.changed_cols();
        if columns.is_empty() {
            return HighsStatus::Ok;
        }
        let (lower, upper) = domain.bounds();
        self.lower.clear();
        self.upper.clear();
        for &col in columns {
            self.lower.push(lower[col as usize]);
            self.upper.push(upper[col as usize]);
        }
        let status = self.solver.change_cols_bounds_by_set(
            columns.len() as HighsInt,
            Some(columns),
            Some(&self.lower),
            Some(&self.upper),
        );
        if status != HighsStatus::Error {
            domain.clear_changed_cols(0);
        }
        status
    }

    pub fn add_cuts(&mut self, cuts: LpCuts<'_>) -> HighsStatus {
        let count = cuts.index.len();
        if cuts.pool.len() != count
            || cuts.lower.len() != count
            || cuts.upper.len() != count
            || cuts.starts.len() < count
            || cuts.columns.len() != cuts.values.len()
        {
            return HighsStatus::Error;
        }
        let status = self.solver.add_rows(
            count as HighsInt,
            Some(cuts.lower),
            Some(cuts.upper),
            cuts.values.len() as HighsInt,
            Some(cuts.starts),
            Some(cuts.columns),
            Some(cuts.values),
        );
        if status != HighsStatus::Error {
            self.status = LpStatus::NotSet;
            self.rows.extend(
                cuts.pool
                    .iter()
                    .zip(cuts.index)
                    .map(|(&pool, &index)| LpRow::Cut { pool, index }),
            );
            self.row_age.resize(self.rows.len(), 0);
        }
        status
    }

    pub fn remove_cuts(&mut self, mut rows: Vec<HighsInt>) -> HighsStatus {
        if rows
            .iter()
            .any(|&row| !matches!(self.rows.get(row as usize), Some(LpRow::Cut { .. })))
        {
            return HighsStatus::Error;
        }
        rows.sort_unstable();
        rows.dedup();
        let status = self
            .solver
            .delete_rows_by_set(rows.len() as HighsInt, Some(&rows));
        if status != HighsStatus::Error {
            let mut retained_age = Vec::with_capacity(self.rows.len() - rows.len());
            let mut next = rows.iter().peekable();
            let mut row = 0;
            self.rows.retain(|_| {
                let keep = next.peek() != Some(&&row);
                if !keep {
                    next.next();
                } else {
                    retained_age.push(self.row_age[row as usize]);
                }
                row += 1;
                keep
            });
            self.row_age = retained_age;
        }
        status
    }

    /// Age active cuts and remove basic rows at the serial deletion epochs.
    pub fn age_active_cuts(&mut self, pool: &mut HighsCutPool, tolerance: f64, delete: bool) -> HighsStatus {
        use crate::lp_data::hconst::{K_BASIS_VALIDITY_INVALID, K_HIGHS_I_INF};
        let info = self.solver.get_info();
        let point = self.solver.get_solution();
        if info.basis_validity == HighsInt::from(K_BASIS_VALIDITY_INVALID) || info.max_dual_infeasibility > tolerance || !point.dual_valid {
            return HighsStatus::Ok;
        }
        let mut limit = K_HIGHS_I_INF;
        if delete {
            self.age_epoch += 1;
            if self.age_epoch % (self.age_limit >> 1).max(2) == 0 {
                limit = self.age_epoch.min(self.age_limit);
            }
        } else if self.last_aged_at == self.simplex_iterations {
            return HighsStatus::Ok;
        }
        self.last_aged_at = self.simplex_iterations;
        let basis = self.solver.get_basis();
        let dual_tolerance = self.solver.get_options().dual_feasibility_tolerance;
        let mut remove = Vec::new();
        for (row, (&origin, age)) in self.rows.iter().zip(&mut self.row_age).enumerate() {
            let LpRow::Cut { .. } = origin else { continue };
            if basis.row_status[row] == HighsBasisStatus::Basic {
                *age += HighsInt::from(delete || *age != 0);
                if *age > limit {
                    remove.push(row as HighsInt);
                }
            } else if point.row_dual[row].abs() > dual_tolerance {
                *age = 0;
            }
        }
        self.remove_active_cuts(pool, remove)
    }

    /// Drop basic cut rows before installing the serial search root basis.
    pub fn remove_obsolete_cuts(&mut self, pool: &mut HighsCutPool) -> HighsStatus {
        let basis = self.solver.get_basis();
        if !basis.valid || basis.row_status.len() != self.rows.len() {
            return HighsStatus::Error;
        }
        let remove = self.rows.iter().zip(&basis.row_status).enumerate()
            .filter_map(|(row, (origin, status))| {
                (matches!(origin, LpRow::Cut { .. }) && *status == HighsBasisStatus::Basic)
                    .then_some(row as HighsInt)
            })
            .collect();
        self.remove_active_cuts(pool, remove)
    }

    fn remove_active_cuts(&mut self, pool: &mut HighsCutPool, remove: Vec<HighsInt>) -> HighsStatus {
        if remove.is_empty() {
            return HighsStatus::Ok;
        }
        let mut removed_pool_rows = Vec::with_capacity(remove.len());
        for &row in &remove {
            let LpRow::Cut { pool: 0, index } = self.rows[row as usize] else {
                return HighsStatus::Error;
            };
            removed_pool_rows.push(index);
        }
        let mut basis = self.solver.get_basis().clone();
        for &row in remove.iter().rev() {
            basis.row_status.remove(row as usize);
        }
        let status = self.remove_cuts(remove);
        if status == HighsStatus::Error {
            return status;
        }
        for cut in removed_pool_rows {
            pool.remove_from_lp(cut);
        }
        let status = self.solver.set_basis(&basis, b"HighsLpRelaxation::removeCuts");
        if status == HighsStatus::Error { status } else { self.solver.optimize_lp() }
    }

    pub fn restore_basis(&mut self, basis: &HighsBasis) -> HighsStatus {
        self.solver
            .set_basis(basis, b"HighsLpRelaxation::recoverBasis")
    }

    /// Recover reduced costs at degenerate basic integer columns for root fixing.
    pub(crate) fn compute_root_degenerate_duals(
        &mut self, integral_columns: &[HighsInt], tolerance: f64, epsilon: f64,
    ) {
        self.compute_basic_degenerate_duals(integral_columns, tolerance, tolerance, epsilon, true);
    }

    pub(super) fn compute_node_degenerate_duals(
        &mut self, integral_columns: &[HighsInt], cutoff: f64, tolerance: f64, epsilon: f64,
    ) {
        let gap = cutoff - self.objective;
        let threshold = gap + (10.0 * tolerance).max(epsilon * gap);
        self.compute_basic_degenerate_duals(integral_columns, threshold, tolerance, epsilon, false);
    }

    fn compute_basic_degenerate_duals(
        &mut self, integral_columns: &[HighsInt], threshold: f64, tolerance: f64,
        epsilon: f64, allow_infinite: bool,
    ) {
        if !self.solver.has_invert() || !self.solver.get_solution().dual_valid {
            return;
        }
        let lp = self.solver.get_lp();
        let solution = self.solver.get_solution();
        let basis = self.solver.get_basis();
        let mut markers = Vec::new();
        for &column in integral_columns {
            let col = column as usize;
            let (lower, upper) = (lp.col_lower_[col], lp.col_upper_[col]);
            if basis.col_status[col] != HighsBasisStatus::Basic || upper - lower < tolerance {
                continue;
            }
            let value = solution.col_value[col];
            if value - lower < upper - value {
                if value <= lower + tolerance {
                    markers.push((col, 1.0));
                }
            } else if value >= upper - tolerance {
                markers.push((col, -1.0));
            }
        }
        if markers.is_empty() {
            return;
        }
        let mut rows = None;
        let mut inverse = HVector::default();
        inverse.setup(lp.num_row_);
        let mut combined = HighsSparseVectorSum::new(lp.num_col_);
        let num_cols = lp.num_col_;
        let basic_variables = self.solver.get_basic_variables_array().to_vec();
        let mut remaining = markers.len();
        for (column, sign) in markers {
            self.solver.solution_.col_dual[column] = sign;
        }
        for (row, var) in basic_variables.into_iter().enumerate() {
            if var >= num_cols || self.solver.solution_.col_dual[var as usize].abs() != 1.0 {
                continue;
            }
            let col = var as usize;
            let sign = std::mem::replace(&mut self.solver.solution_.col_dual[col], 0.0);
            let mut dual = f64::INFINITY;
            if self.solver.get_basis_inverse_row_sparse(row as HighsInt, &mut inverse) != HighsStatus::Error {
                let lp = self.solver.get_lp();
                let solution = self.solver.get_solution();
                for &index in &inverse.index[..inverse.count as usize] {
                    let i = index as usize;
                    let (lower, upper) = (lp.row_lower_[i], lp.row_upper_[i]);
                    if lower == upper {
                        continue;
                    }
                    let value = -sign * inverse.array[i];
                    let distance = if value > 0.0 { solution.row_value[i] - lower }
                        else { upper - solution.row_value[i] };
                    if distance > tolerance {
                        dual = crate::cxx::min(dual, -solution.row_dual[i] / value);
                        if dual < threshold {
                            break;
                        }
                    }
                }
                if dual >= threshold {
                    let rows = rows.get_or_insert_with(|| {
                        let mut rows = HighsSparseMatrix::default();
                        rows.create_rowwise(&lp.a_matrix_);
                        rows
                    });
                    combined.clear();
                    for &index in &inverse.index[..inverse.count as usize] {
                        let i = index as usize;
                        for nz in rows.start_[i] as usize..rows.start_[i + 1] as usize {
                            combined.add(rows.index_[nz], inverse.array[i] * rows.value_[nz]);
                        }
                    }
                    combined.cleanup(|_, value| value.abs() <= epsilon);
                    for &index in combined.get_nonzeros() {
                        let i = index as usize;
                        let (lower, upper) = (lp.col_lower_[i], lp.col_upper_[i]);
                        if i == col || lower == upper {
                            continue;
                        }
                        let value = sign * combined.get_value(index);
                        let material = (value > epsilon && solution.col_value[i] - lower > tolerance)
                            || (value < -epsilon && upper - solution.col_value[i] > tolerance);
                        if material {
                            dual = crate::cxx::min(dual, -solution.col_dual[i] / value);
                            if dual < threshold {
                                break;
                            }
                        }
                    }
                }
                if dual >= threshold && (allow_infinite || dual.is_finite()) {
                    self.solver.solution_.col_dual[col] = sign * dual;
                }
            }
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
    }

    /// Derive the objective-cutoff inequality from the current row duals.
    pub fn objective_dual_proof(
        &self, global: &BoundHistory<'_>, cutoff: f64, epsilon: f64,
    ) -> Option<DualProof> {
        let lp = self.solver.get_lp();
        let solution = self.solver.get_solution();
        if !cutoff.is_finite() || !solution.dual_valid {
            return None;
        }
        let mut row_dual = solution.row_dual.clone();
        let mut rhs = HighsCDouble::from(cutoff);
        for (row, value) in row_dual.iter_mut().enumerate() {
            if *value == 0.0 {
                continue;
            }
            let bound = if *value > 0.0 { lp.row_lower_[row] } else { lp.row_upper_[row] };
            if bound.is_finite() {
                rhs -= HighsCDouble::from(*value) * bound;
            } else {
                *value = 0.0;
            }
        }
        let matrix = &lp.a_matrix_;
        let coefficients = (0..lp.num_col_).map(|col| {
            let c = col as usize;
            let mut coefficient = HighsCDouble::from(lp.col_cost_[c]);
            for entry in matrix.start_[c] as usize..matrix.start_[c + 1] as usize {
                let dual = row_dual[matrix.index_[entry] as usize];
                if dual != 0.0 {
                    coefficient -= HighsCDouble::from(matrix.value_[entry]) * dual;
                }
            }
            (col, coefficient)
        });
        Self::finish_dual_proof(global, epsilon, coefficients, rhs, |col, _| {
            solution.col_value[col]
        })
    }

    /// Combine the simplex dual ray with active rows in sparse BTRAN order.
    pub fn infeasibility_dual_proof(
        &mut self, global: &BoundHistory<'_>, epsilon: f64,
    ) -> Option<DualProof> {
        if !self.solver.get_basis().valid || !self.solver.has_invert() {
            return None;
        }
        let mut ray = HVector::default();
        ray.setup(self.solver.get_lp().num_row_);
        let mut has_ray = false;
        self.solver.get_dual_ray_sparse(&mut has_ray, &mut ray);
        if !has_ray {
            return None;
        }
        let lp = self.solver.get_lp();
        let mut rows = HighsSparseMatrix::default();
        rows.create_rowwise(&lp.a_matrix_);
        let mut sum = HighsSparseVectorSum::new(lp.num_col_);
        let mut rhs = HighsCDouble::default();
        for &row in &ray.index[..ray.count as usize] {
            let row = row as usize;
            let weight = -ray.array[row];
            let entries = rows.start_[row] as usize..rows.start_[row + 1] as usize;
            let max_coefficient = entries.clone().map(|pos| rows.value_[pos].abs()).fold(0.0, f64::max);
            if weight.abs() * max_coefficient <= epsilon {
                continue;
            }
            let bound = if weight > 0.0 { lp.row_upper_[row] } else { lp.row_lower_[row] };
            if !bound.is_finite() {
                continue;
            }
            let weight = HighsCDouble::from(weight);
            rhs += weight * bound;
            for pos in entries {
                sum.add_cd(rows.index_[pos], weight * rows.value_[pos]);
            }
        }
        let coefficients = sum.get_nonzeros().iter().map(|&col| (col, sum.get_value_cd(col)));
        Self::finish_dual_proof(global, epsilon, coefficients, rhs, |col, positive| {
            if positive { lp.col_lower_[col] } else { lp.col_upper_[col] }
        })
    }

    fn finish_dual_proof(
        global: &BoundHistory<'_>, epsilon: f64,
        coefficients: impl Iterator<Item = (HighsInt, HighsCDouble)>,
        mut rhs: HighsCDouble,
        probe_value: impl Fn(usize, bool) -> f64,
    ) -> Option<DualProof> {
        let (lower, upper) = global.bounds();
        let tolerance = global.feasibility_tolerance();
        let mut columns = Vec::new();
        let mut values = Vec::new();
        for (col, exact) in coefficients {
            let index = col as usize;
            let value = f64::from(exact);
            let (lo, hi) = (lower[index], upper[index]);
            if term_is_zero(value, lo, hi, epsilon) {
                continue;
            }
            let positive = value > 0.0;
            let can_relax = value.abs() <= tolerance || ((lo == hi || global.variable_type(col) == HighsVarType::Continuous) && {
                let reference = probe_value(index, positive);
                if positive { reference - lo <= tolerance } else { hi - reference <= tolerance }
            });
            if can_relax {
                let bound = if positive { lo } else { hi };
                if !bound.is_finite() {
                    return None;
                }
                rhs -= exact * bound;
            } else {
                columns.push(col);
                values.push(value);
            }
        }
        let mut rhs = f64::from(rhs);
        if !rhs.is_finite() {
            return None;
        }
        global.tighten_coefficients(&columns, &mut values, &mut rhs);
        Some(DualProof { columns, values, rhs })
    }

    pub fn run(
        &mut self,
        parent_remaining_time: f64,
        simplex_iteration_limit: HighsInt,
        objective_limit: f64,
    ) -> LpResult {
        let time_limit = (self.solver.get_run_time() + parent_remaining_time).max(0.0);
        self.solver
            .set_option_value_double("time_limit", time_limit);
        self.solver
            .set_option_value_int("simplex_iteration_limit", simplex_iteration_limit);
        self.solver
            .set_option_value_double("objective_bound", objective_limit);
        let call_status = self.solver.run();
        let model_status = *self.solver.get_model_status();
        let simplex_iterations = self.solver.get_info().simplex_iteration_count.max(0);
        self.simplex_iterations += simplex_iterations as u64;
        LpResult {
            call_status,
            model_status,
            simplex_iterations,
        }
    }

    /// Resolve the serial relaxation and offer the lock-rounded point to
    /// the caller, which owns postsolve and the incumbent check.
    pub fn resolve(
        &mut self,
        model: &LpResolveModel<'_>,
        domain: &mut BoundHistory<'_>,
        cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
        remaining_time: impl Fn() -> f64,
        iteration_limit: HighsInt,
        objective_limit: f64,
        mut try_incumbent: impl FnMut(&[f64], f64),
    ) -> LpStatus {
        self.fractional.clear();
        let feastol = domain.feasibility_tolerance();
        loop {
            if domain.infeasible() {
                self.status = LpStatus::Infeasible;
                self.objective = f64::INFINITY;
                break;
            }
            // Local continuous propagations remain in the domain. The shared
            // simplex relaxation carries only globally valid continuous bounds.
            let continuous = domain.is_global();
            if self.flush_domain(domain, continuous) == HighsStatus::Error {
                self.status = LpStatus::Error;
                break;
            }
            let result = self.run(remaining_time(), iteration_limit, objective_limit);
            self.status = self.classify(result, feastol);
            if self.status == LpStatus::Infeasible {
                self.objective = f64::INFINITY;
            }
            if self.status == LpStatus::Unbounded
                && self.solver.get_info().primal_solution_status == HighsInt::from(K_SOLUTION_STATUS_FEASIBLE)
            {
                let point = &self.solver.get_solution().col_value;
                try_incumbent(point, model.objective(point));
            }
            if !self.status.has_point() {
                break;
            }

            let lp = self.solver.get_lp();
            let solution = &self.solver.get_solution().col_value;
            let mut fracints = HighsHashTable::<HighsInt, (f64, i32)>::with_capacity(self.max_fractional);
            let mut roundable = true;
            for &col in &model.integral_cols {
                let index = col as usize;
                let mut value = solution[index].min(lp.col_upper_[index]).max(lp.col_lower_[index]);
                if fractionality(value).0 <= feastol {
                    continue;
                }
                roundable &= model.uplocks[index] == 0 || model.downlocks[index] == 0;
                let mut col = col;
                while let Some(subst) = cliques.substitution(col) {
                    let replace = subst.replace.col as usize;
                    if lp.col_lower_[replace] == lp.col_upper_[replace] {
                        let fixed = lp.col_lower_[replace];
                        let fixed = if subst.replace.val { fixed } else { 1.0 - fixed };
                        domain.fix_col_with_model_rows(col, fixed, cliques, implications);
                        if domain.infeasible() {
                            self.status = LpStatus::Infeasible;
                            self.objective = f64::INFINITY;
                            return self.status;
                        }
                    }
                    let replaced = if subst.replace.val { value } else { 1.0 - value };
                    let (lower, upper) = domain.bounds();
                    if replaced < lower[replace] - feastol || replaced > upper[replace] + feastol {
                        break;
                    }
                    col = subst.replace.col;
                    value = replaced;
                }
                let pair = fracints.get_or_insert(&col);
                pair.0 += value;
                pair.1 += 1;
            }
            self.max_fractional = self.max_fractional.max(fracints.size() as u64);
            if !domain.changed_cols().is_empty() {
                continue;
            }
            self.fractional.extend(fracints.iter().map(|entry| {
                let (sum, count) = entry.value();
                (*entry.key(), sum / f64::from(*count))
            }));

            if roundable && !self.fractional.is_empty() {
                let mut point = solution.clone();
                for &(col, value) in &self.fractional {
                    let col = col as usize;
                    point[col] = if model.uplocks[col] == 0
                        && (lp.col_cost_[col] < 0.0 || model.downlocks[col] != 0)
                    {
                        (value - feastol).ceil().min((lp.col_upper_[col] + feastol).floor())
                    } else {
                        (value + feastol).floor().max((lp.col_lower_[col] - feastol).ceil())
                    };
                }
                for subst in cliques.substitutions().iter().rev() {
                    let value = point[subst.replace.col as usize];
                    point[subst.substcol as usize] = if subst.replace.val { value } else { 1.0 - value };
                }
                try_incumbent(&point, model.objective(&point));
            }
            self.objective = model.objective(solution);
            if self.fractional.is_empty() && !self.status.primal_feasible() {
                let mut point = solution.clone();
                for (col, value) in point.iter_mut().enumerate() {
                    if *value < lp.col_lower_[col] {
                        *value = lp.col_lower_[col];
                    } else if *value > lp.col_upper_[col] {
                        *value = lp.col_upper_[col];
                    } else if domain.variable_type(col as HighsInt) != HighsVarType::Continuous {
                        *value = value.round();
                    }
                }
                if model.check_solution(&point, feastol) {
                    self.solver.solution_.col_value = point;
                    self.status = if self.status.dual_feasible() {
                        LpStatus::Optimal
                    } else {
                        LpStatus::UnscaledPrimalFeasible
                    };
                }
            }
            break;
        }
        self.status
    }

    pub(crate) fn classify(&mut self, result: LpResult, feastol: f64) -> LpStatus {
        let info = self.solver.get_info();
        let status = match result.model_status {
            HighsModelStatus::Infeasible | HighsModelStatus::ObjectiveBound => LpStatus::Infeasible,
            HighsModelStatus::Unbounded => return LpStatus::Unbounded,
            HighsModelStatus::Unknown if !self.solver.get_basis().valid => return LpStatus::Error,
            HighsModelStatus::Optimal | HighsModelStatus::Unknown => {
                match (info.max_primal_infeasibility <= feastol, info.max_dual_infeasibility <= feastol) {
                    (true, true) => LpStatus::Optimal,
                    (true, false) => LpStatus::UnscaledPrimalFeasible,
                    (false, true) => LpStatus::UnscaledDualFeasible,
                    (false, false) if result.model_status == HighsModelStatus::Optimal => LpStatus::UnscaledInfeasible,
                    (false, false) => LpStatus::Error,
                }
            }
            _ => return LpStatus::Error,
        };
        self.solved += 1;
        self.average_iterations += (result.simplex_iterations as f64 - self.average_iterations) / self.solved as f64;
        status
    }
}
