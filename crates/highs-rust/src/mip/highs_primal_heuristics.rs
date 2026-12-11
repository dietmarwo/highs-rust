//! Serial rounding from HiGHS `HighsPrimalHeuristics.cpp` (MIT).

use super::highs_clique_table::{CliqueVar, HighsCliqueTable};
use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use super::highs_implications::HighsImplications;
use super::highs_lp_relaxation::{DualProof, HighsLpRelaxation, LpResolveModel, LpStatus};
use crate::ext::pdqsort::pdqsort;
use crate::highs::Highs;
use crate::lp_data::hconst::{HighsVarType, ObjSense, K_CALLBACK_MIP_INTERRUPT, K_HIGHS_I_INF, K_HIGHS_OFF_STRING, K_HIGHS_ON_STRING};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsBasis;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_utils::fractionality;
use std::collections::HashSet;
use std::rc::Rc;

pub enum RoundingOutcome {
    NoPoint,
    DomainInfeasible,
    LpInfeasible(Option<DualProof>),
    Candidate { point: Vec<f64>, objective: f64 },
}

pub struct RoundingResult {
    pub outcome: RoundingOutcome,
    pub simplex_iterations: u64,
}

pub(super) type RoundingConflictReport<'a> = dyn FnMut(&BoundHistory<'_>, &BoundHistory<'_>, Option<&DualProof>) + 'a;

pub(super) fn root_reduced_cost_neighborhood(
    model: &HighsLp, indices: &LpResolveModel<'_>, global: &BoundHistory<'_>,
    cliques: &HighsCliqueTable, implications: &HighsImplications,
    mut pending: Vec<(f64, HighsDomainChange)>, lower_bound: f64, cutoff: f64,
    options: &HighsOptions, interrupt: Option<&Rc<dyn Fn() -> bool>>, remaining_time: impl Fn() -> f64,
) -> Result<RoundingResult, HighsStatus> {
    let empty = RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 };
    let unfixed: Vec<_> = indices.integral_columns().iter().copied()
        .filter(|&col| global.fixed_value(col).is_none()).collect();
    if unfixed.is_empty() || pending.len() < unfixed.len().div_ceil(10) {
        return Ok(empty);
    }
    pdqsort(&mut pending, |left, right| left.0 > right.0);
    let mut local = BoundHistory::from_global_domain(global);
    let lower_bound = lower_bound + global.feasibility_tolerance();
    let mut count = 0;
    let mut counted = vec![false; model.num_col_ as usize];
    let sufficient = |count| count as f64 / unfixed.len() as f64 >= 0.3;
    for (threshold, change) in pending {
        if threshold <= lower_bound || remaining_time() <= 0.0 {
            break;
        }
        let col = change.column as usize;
        let (lower, upper) = local.bounds();
        let active = match change.boundtype {
            HighsBoundType::Lower => lower[col] >= change.boundval,
            HighsBoundType::Upper => upper[col] <= change.boundval,
        };
        if active {
            continue;
        }
        let before = local.changes().len();
        local.change_bound_with_implications(change, Reason::branching(), cliques, Some(implications));
        local.propagate_model_rows(cliques, Some(implications));
        if local.infeasible() {
            local.backtrack();
            break;
        }
        for change in &local.changes()[before..] {
            let col = change.column;
            if !counted[col as usize] && global.variable_type(col) != HighsVarType::Continuous
                && global.fixed_value(col).is_none() && local.fixed_value(col).is_some()
            {
                count += 1;
                counted[col as usize] = true;
            }
        }
        if count >= unfixed.len().div_ceil(2) {
            break;
        }
    }
    if !sufficient(count) || remaining_time() <= 0.0 {
        return Ok(empty);
    }
    solve_restricted_mip(model, indices, &local, options, interrupt, remaining_time(), cutoff)
}

pub(super) struct RandomizedRounding {
    columns: Vec<HighsInt>,
    initial_basis: HighsBasis,
    initial_iterations: u64,
    rng: HighsRandom,
}

impl RandomizedRounding {
    pub(super) fn new(
        lp: &HighsLpRelaxation,
        model: &LpResolveModel<'_>,
        domain: &BoundHistory<'_>,
        cliques: &HighsCliqueTable,
        random_seed: HighsInt,
    ) -> Self {
        let tolerance = domain.feasibility_tolerance();
        let mut columns: Vec<_> = model
            .integral_columns()
            .iter()
            .copied()
            .filter(|&col| domain.variable_type(col) == HighsVarType::Integer)
            .collect();
        let score = |col| {
            let (up, down) = model.locks(col);
            let count = |val| cliques.num_literal_implications(CliqueVar { col, val });
            (
                (tolerance + up as f64) * (tolerance + down as f64),
                (tolerance + count(false) as f64) * (tolerance + count(true) as f64),
                HighsHashHelpers::hash(&(col as u64)),
                col,
            )
        };
        pdqsort(&mut columns, |&left, &right| score(left) > score(right));
        Self {
            columns,
            initial_basis: lp.solver().get_basis().clone(),
            initial_iterations: lp.simplex_iterations,
            rng: HighsRandom::new(random_seed as _),
        }
    }

    pub(super) fn run(
        &mut self,
        model: &HighsLp,
        indices: &LpResolveModel<'_>,
        global: &BoundHistory<'_>,
        cliques: &HighsCliqueTable,
        implications: &HighsImplications,
        point: &[f64],
        options: &HighsOptions,
        remaining_time: f64,
        report_conflict: &mut RoundingConflictReport<'_>,
    ) -> Result<RoundingResult, HighsStatus> {
        if point.len() != model.num_col_ as usize {
            return Ok(RoundingResult {
                outcome: RoundingOutcome::NoPoint,
                simplex_iterations: 0,
            });
        }
        let mut local = global.clone();
        let tolerance = local.feasibility_tolerance();
        for &column in &self.columns {
            let (up, down) = indices.locks(column);
            let value = point[column as usize];
            let rounded = if up == 0 {
                (value - tolerance).ceil()
            } else if down == 0 {
                (value + tolerance).floor()
            } else {
                (value + self.rng.real(0.1, 0.9)).floor()
            };
            if !fix_rounding_column(&mut local, cliques, implications, column, rounded) {
                report_conflict(global, &local, None);
                return Ok(RoundingResult {
                    outcome: RoundingOutcome::DomainInfeasible,
                    simplex_iterations: 0,
                });
            }
        }
        let result = self.solve_fixed_domain(model, indices, global, &local, options, remaining_time)?;
        if let RoundingOutcome::LpInfeasible(Some(proof)) = &result.outcome {
            report_conflict(global, &local, Some(proof));
        }
        Ok(result)
    }

    pub(super) fn line_search(
        &self,
        model: &HighsLp,
        indices: &LpResolveModel<'_>,
        global: &BoundHistory<'_>,
        cliques: &HighsCliqueTable,
        implications: &HighsImplications,
        first: &[f64],
        target: &[f64],
        options: &HighsOptions,
        remaining_time: impl Fn() -> f64,
        report_conflict: &mut RoundingConflictReport<'_>,
    ) -> Result<RoundingResult, HighsStatus> {
        let mut total_iterations = 0;
        let ncol = model.num_col_ as usize;
        if first.len() != ncol || target.len() != ncol {
            return Ok(RoundingResult {
                outcome: RoundingOutcome::NoPoint,
                simplex_iterations: 0,
            });
        }
        let tolerance = global.feasibility_tolerance();
        let mut alpha = 0.0;
        let mut rounded = vec![0.0; ncol];
        while alpha < 1.0 && remaining_time() > 0.0 {
            let mut next_alpha = 1.0;
            let mut reached_target = true;
            for &column in &self.columns {
                let index = column as usize;
                let (up, down) = indices.locks(column);
                let (start, finish) = (first[index], target[index]);
                rounded[index] = if up == 0 {
                    (start.max(finish) - tolerance).ceil()
                } else if down == 0 {
                    (start.min(finish) + tolerance).floor()
                } else {
                    let value = ((1.0 - alpha) * start + alpha * finish + 0.5).floor();
                    if value != (finish + 0.5).floor() {
                        reached_target = false;
                        let next = (value + 0.5 + tolerance - start) / (finish - start).abs();
                        if next < next_alpha && next > alpha + 0.01 {
                            next_alpha = next;
                        }
                    }
                    value
                };
            }
            let mut local = global.clone();
            if self.columns.iter().all(|&col| {
                fix_rounding_column(
                    &mut local,
                    cliques,
                    implications,
                    col,
                    rounded[col as usize],
                )
            }) {
                let mut result = self.solve_fixed_domain(
                    model,
                    indices,
                    global,
                    &local,
                    options,
                    remaining_time(),
                )?;
                total_iterations += result.simplex_iterations;
                if matches!(result.outcome, RoundingOutcome::Candidate { .. }) {
                    result.simplex_iterations = total_iterations;
                    return Ok(result);
                }
                if let RoundingOutcome::LpInfeasible(Some(proof)) = &result.outcome {
                    report_conflict(global, &local, Some(proof));
                }
            } else {
                report_conflict(global, &local, None);
            }
            if reached_target {
                break;
            }
            alpha = next_alpha;
        }
        Ok(RoundingResult {
            outcome: RoundingOutcome::NoPoint,
            simplex_iterations: total_iterations,
        })
    }

    pub(super) fn feasibility_pump(
        &mut self, root: &HighsLpRelaxation, model: &HighsLp, indices: &LpResolveModel<'_>,
        global: &BoundHistory<'_>, cliques: &HighsCliqueTable, implications: &HighsImplications,
        options: &HighsOptions, remaining_time: impl Fn() -> f64,
        report_conflict: &mut RoundingConflictReport<'_>,
    ) -> Result<RoundingResult, HighsStatus> {
        let mut local = root.copy_for_heuristic(options)?;
        let tolerance = global.feasibility_tolerance();
        let mut work = 0;
        let mut seen = HashSet::new();
        let integer_cols: Vec<_> = indices.integral_columns().iter().copied()
            .filter(|&col| global.variable_type(col) == HighsVarType::Integer)
            .collect();
        let mut cost = vec![0.0; model.num_col_ as usize];
        let mask = vec![1; cost.len()];
        let iteration_budget = 5.0 * root.average_iterations;
        let limit = (iteration_budget as HighsInt).min(K_HIGHS_I_INF);
        let mut iteration_limit = K_HIGHS_I_INF;
        while remaining_time() > 0.0 {
            let previous_work = local.simplex_iterations;
            let result = local.run(remaining_time(), iteration_limit, f64::INFINITY);
            let status = local.classify(result, tolerance);
            let new_work = local.simplex_iterations - previous_work;
            work += new_work;
            if !status.has_point() {
                break;
            }
            let point = &local.solver().get_solution().col_value;
            let (lower, upper) = global.bounds();
            let lp = local.solver().get_lp();
            if indices.integral_columns().iter().all(|&col| {
                let i = col as usize;
                fractionality(point[i].clamp(lp.col_lower_[i], lp.col_upper_[i])).0 <= tolerance
            }) {
                if status.primal_feasible() {
                    return Ok(RoundingResult { outcome: candidate(indices, point, tolerance), simplex_iterations: work });
                }
                break;
            }
            if integer_cols.is_empty() || (iteration_limit != K_HIGHS_I_INF && new_work == 0) {
                break;
            }
            let mut rounded = point.clone();
            let mut reference = Vec::with_capacity(integer_cols.len());
            let mut rounding_domain = global.clone();
            for &col in &integer_cols {
                let i = col as usize;
                let (lo, up) = rounding_domain.bounds();
                let value = (point[i] + self.rng.real(0.4, 0.6)).floor().max(lo[i]).min(up[i]);
                rounded[i] = value;
                reference.push(value as HighsInt);
                if !rounding_domain.infeasible() {
                    if !fix_rounding_column(&mut rounding_domain, cliques, implications, col, value) {
                        report_conflict(global, &rounding_domain, None);
                    }
                }
            }
            let mut cycle = !seen.insert(reference.clone());
            for _ in 0..2 {
                if !cycle {
                    break;
                }
                for _ in 0..10 {
                    let pos = self.rng.integer_sup(integer_cols.len() as HighsInt) as usize;
                    let i = integer_cols[pos] as usize;
                    rounded[i] = if rounded[i] > point[i] {
                        point[i].floor()
                    } else if rounded[i] < point[i] {
                        point[i].ceil()
                    } else if rounded[i] < upper[i] {
                        upper[i]
                    } else {
                        lower[i]
                    };
                    reference[pos] = rounded[i] as HighsInt;
                }
                cycle = !seen.insert(reference.clone());
            }
            if cycle {
                break;
            }
            let mut rounding = self.line_search(
                model, indices, global, cliques, implications, point, &rounded, options, &remaining_time,
                report_conflict,
            )?;
            if matches!(rounding.outcome, RoundingOutcome::Candidate { .. }) {
                // The fixed-domain rounding LP is separate from the pump's
                // reported relaxation work.
                rounding.simplex_iterations = work;
                return Ok(rounding);
            }
            if local.simplex_iterations as f64 >= 1_000.0 + iteration_budget {
                break;
            }
            for &col in &integer_cols {
                let i = col as usize;
                let (up, down) = indices.locks(col);
                if up != 0 && down != 0 {
                    let direction = if point[i] > rounded[i] - tolerance { -1.0 } else { 1.0 };
                    cost[i] = direction + self.rng.real(-1e-4, 1e-4);
                }
            }
            if local.use_pump_objective(&mask, &cost) == HighsStatus::Error {
                return Err(HighsStatus::Error);
            }
            iteration_limit = limit;
        }
        Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: work })
    }

    /// Restrict each integer to the two nearest values in the root relaxation.
    pub(super) fn rens(
        &self, model: &HighsLp, indices: &LpResolveModel<'_>, global: &BoundHistory<'_>,
        cliques: &HighsCliqueTable, implications: &HighsImplications, point: &[f64],
        cutoff: f64, options: &HighsOptions, interrupt: Option<&Rc<dyn Fn() -> bool>>, remaining_time: impl Fn() -> f64,
    ) -> Result<RoundingResult, HighsStatus> {
        if point.len() != model.num_col_ as usize || remaining_time() <= 0.0 {
            return Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 });
        }
        let tolerance = global.feasibility_tolerance();
        let mut local = BoundHistory::from_global_domain(global);
        for &column in &self.columns {
            let i = column as usize;
            let (lower, upper) = local.bounds();
            let down = (point[i] + tolerance).floor().min(upper[i]);
            let up = (point[i] - tolerance).ceil().max(lower[i]);
            for (boundtype, boundval) in [(HighsBoundType::Lower, down), (HighsBoundType::Upper, up)] {
                local.change_bound_with_implications(HighsDomainChange { column, boundtype, boundval },
                    Reason::unspecified(), cliques, Some(implications));
                if !local.infeasible() {
                    local.propagate_model_rows(cliques, Some(implications));
                }
                if local.infeasible() {
                    return Ok(RoundingResult { outcome: RoundingOutcome::DomainInfeasible, simplex_iterations: 0 });
                }
            }
            if remaining_time() <= 0.0 {
                return Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 });
            }
        }
        let (mut fixed, mut free) = (0, 0_usize);
        for &col in &self.columns {
            if global.fixed_value(col).is_none() {
                free += 1;
                fixed += usize::from(local.fixed_value(col).is_some());
            }
        }
        if fixed == 0 || fixed < free.div_ceil(10) {
            return Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 });
        }
        solve_restricted_mip(model, indices, &local, options, interrupt, remaining_time(), cutoff)
    }

    pub(super) fn rins(
        &self, model: &HighsLp, indices: &LpResolveModel<'_>, global: &BoundHistory<'_>,
        cliques: &HighsCliqueTable, implications: &HighsImplications, point: &[f64], incumbent: &[f64],
        cutoff: f64, options: &HighsOptions, interrupt: Option<&Rc<dyn Fn() -> bool>>,
        remaining_time: impl Fn() -> f64,
    ) -> Result<RoundingResult, HighsStatus> {
        let empty = RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 };
        if point.len() != model.num_col_ as usize || incumbent.len() != point.len() || remaining_time() <= 0.0 {
            return Ok(empty);
        }
        let tolerance = global.feasibility_tolerance();
        let mut local = BoundHistory::from_global_domain(global);
        let free = self.columns.iter().filter(|&&col| global.fixed_value(col).is_none()).count();
        let mut fixed = 0;
        for &col in &self.columns {
            let index = col as usize;
            if global.fixed_value(col).is_some() || (point[index] - incumbent[index]).abs() > tolerance {
                continue;
            }
            if !fix_rounding_column(&mut local, cliques, implications, col, (incumbent[index] + 0.5).floor()) {
                return Ok(RoundingResult { outcome: RoundingOutcome::DomainInfeasible, simplex_iterations: 0 });
            }
            fixed += 1;
            if fixed >= (0.6 * free as f64).ceil() as usize || remaining_time() <= 0.0 {
                break;
            }
        }
        if fixed == 0 || fixed < free.div_ceil(10) || remaining_time() <= 0.0 {
            return Ok(empty);
        }
        solve_restricted_mip(model, indices, &local, options, interrupt, remaining_time(), cutoff)
    }

    pub(super) fn zi_round(
        &self, model: &HighsLp, indices: &LpResolveModel<'_>, point: &[f64], tolerance: f64,
    ) -> RoundingOutcome {
        if point.len() != model.num_col_ as usize {
            return RoundingOutcome::NoPoint;
        }
        let zi = |x: f64| ((x - tolerance).ceil() - x).min(x - (x + tolerance).floor());
        let mut sum = HighsCDouble::default();
        for &col in &self.columns {
            sum += zi(point[col as usize]);
        }
        if sum <= tolerance {
            return RoundingOutcome::NoPoint;
        }

        let mut point = point.to_vec();
        let mut activities = Vec::new();
        let mut improvement = HighsCDouble::from(f64::INFINITY);
        let matrix = &model.a_matrix_;
        for _ in 0..=5 {
            if sum <= tolerance || improvement <= tolerance {
                break;
            }
            let previous = sum;
            for &col in &self.columns {
                let col = col as usize;
                let value = point[col];
                if fractionality(value).0 <= tolerance {
                    continue;
                }
                matrix.product_quad(&mut activities, &point, -1);
                let mut up = model.col_upper_[col] - value;
                let mut down = value - model.col_lower_[col];
                for entry in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                    let row = matrix.index_[entry] as usize;
                    let coefficient = matrix.value_[entry];
                    let below = activities[row] - model.row_lower_[row];
                    let above = model.row_upper_[row] - activities[row];
                    up = up.min(if coefficient > 0.0 { above } else { -below } / coefficient);
                    down = down.min(if coefficient > 0.0 { below } else { -above } / coefficient);
                }
                let (higher, lower) = (value + up, value - down);
                let (old_zi, up_zi, down_zi) = (zi(value), zi(higher), zi(lower));
                let move_by = if (up_zi - down_zi).abs() <= tolerance && up_zi < old_zi {
                    let cost = model.col_cost_[col];
                    let upper_cheaper = cost * higher <= cost * lower;
                    if upper_cheaper == (model.sense_ == ObjSense::Minimize) { up } else { -down }
                } else if up_zi < down_zi && up_zi < old_zi {
                    up
                } else if up_zi > down_zi && down_zi < old_zi {
                    -down
                } else {
                    continue;
                };
                point[col] += move_by;
                sum = sum - old_zi + zi(point[col]);
            }
            improvement = previous - sum;
        }
        candidate(indices, &point, tolerance)
    }

    fn solve_fixed_domain(
        &self,
        model: &HighsLp,
        indices: &LpResolveModel<'_>,
        global: &BoundHistory<'_>,
        local: &BoundHistory<'_>,
        options: &HighsOptions,
        remaining_time: f64,
    ) -> Result<RoundingResult, HighsStatus> {
        let mut simplex_iterations = 0;
        let tolerance = local.feasibility_tolerance();
        let (lower, upper) = local.bounds();
        let outcome = if self.columns.len() == model.num_col_ as usize {
            candidate(indices, lower, tolerance)
        } else {
            let presolve = !options.mip_root_presolve_only
                && self.columns.len() >= (model.num_col_ as usize).div_ceil(5);
            let mut lp = HighsLpRelaxation::new(model.clone(), lower, upper, options, presolve)?;
            if !presolve && self.initial_basis.valid {
                let status = lp.restore_basis(&self.initial_basis);
                if status == HighsStatus::Error {
                    return Err(status);
                }
            }
            let limit = self.initial_iterations.saturating_mul(2).max(10_000);
            let limit = HighsInt::try_from(limit).unwrap_or(HighsInt::MAX);
            let result = lp.run(remaining_time, limit, f64::INFINITY);
            let status = lp.classify(result, tolerance);
            simplex_iterations = lp.simplex_iterations;
            if status == LpStatus::Infeasible {
                RoundingOutcome::LpInfeasible(
                    lp.infeasibility_dual_proof(global, options.small_matrix_value),
                )
            } else if status.primal_feasible() {
                candidate(indices, &lp.solver().get_solution().col_value, tolerance)
            } else {
                RoundingOutcome::NoPoint
            }
        };
        Ok(RoundingResult {
            outcome,
            simplex_iterations,
        })
    }
}

fn solve_restricted_mip(
    model: &HighsLp, indices: &LpResolveModel<'_>, domain: &BoundHistory<'_>, options: &HighsOptions,
    interrupt: Option<&Rc<dyn Fn() -> bool>>, remaining_time: f64, cutoff: f64,
) -> Result<RoundingResult, HighsStatus> {
    let mut subproblem = model.clone();
    let (lower, upper) = domain.bounds();
    subproblem.col_lower_.copy_from_slice(lower);
    subproblem.col_upper_.copy_from_slice(upper);
    subproblem.offset_ = 0.0;
    let mut options = options.clone();
    options.time_limit = remaining_time.max(0.0);
    options.presolve = if options.mip_root_presolve_only { K_HIGHS_OFF_STRING } else { K_HIGHS_ON_STRING }.into();
    options.mip_max_nodes = 200;
    options.mip_max_leaves = 500;
    options.mip_max_stall_nodes = 12;
    options.mip_pscost_minreliable = 0;
    options.mip_detect_symmetry = false;
    options.mip_allow_restart = false;
    options.mip_heuristic_run_rens = false;
    options.mip_heuristic_run_rins = false;
    options.mip_heuristic_run_root_reduced_cost = false;
    let mut solver = Highs::new();
    solver.rust_serial_mip_ = true;
    solver.mip_subproblem_ = true;
    solver.pass_options(&options);
    solver.set_option_value_bool("output_flag", false);
    if solver.pass_model_lp(subproblem) == HighsStatus::Error {
        return Err(HighsStatus::Error);
    }
    if cutoff.is_finite() {
        let (columns, values): (Vec<_>, Vec<_>) = model.col_cost_.iter().enumerate()
            .filter(|&(_, &cost)| cost != 0.0)
            .map(|(col, &cost)| (col as HighsInt, cost))
            .unzip();
        if solver.add_row(f64::NEG_INFINITY, cutoff, columns.len() as HighsInt, Some(&columns), Some(&values)) == HighsStatus::Error {
            return Err(HighsStatus::Error);
        }
    }
    if let Some(interrupt) = interrupt.cloned() {
        solver.set_callback(Some(Rc::new(move |_, _, _, input| input.user_interrupt = interrupt())));
        solver.start_callback(K_CALLBACK_MIP_INTERRUPT);
    }
    solver.run();
    let simplex_iterations = solver.get_info().simplex_iteration_count.max(0) as u64;
    let solution = solver.get_solution();
    let outcome = if solution.value_valid {
        candidate(indices, &solution.col_value, domain.feasibility_tolerance())
    } else {
        RoundingOutcome::NoPoint
    };
    Ok(RoundingResult { outcome, simplex_iterations })
}

fn fix_rounding_column(
    local: &mut BoundHistory<'_>,
    cliques: &HighsCliqueTable,
    implications: &HighsImplications,
    column: HighsInt,
    value: f64,
) -> bool {
    let index = column as usize;
    let (lower, upper) = local.bounds();
    let value = value.min(upper[index]).max(lower[index]);
    for boundtype in [HighsBoundType::Lower, HighsBoundType::Upper] {
        let (lower, upper) = local.bounds();
        let tighter = match boundtype {
            HighsBoundType::Lower => value > lower[index],
            HighsBoundType::Upper => value < upper[index],
        };
        if tighter {
            let change = HighsDomainChange {
                column,
                boundval: value,
                boundtype,
            };
            local.change_bound_with_implications(
                change,
                Reason::branching(),
                cliques,
                Some(implications),
            );
        }
        if local.infeasible() {
            return false;
        }
        if tighter || boundtype == HighsBoundType::Upper {
            local.propagate_model_rows(cliques, Some(implications));
        }
        if local.infeasible() {
            return false;
        }
    }
    true
}

fn candidate(indices: &LpResolveModel<'_>, point: &[f64], tolerance: f64) -> RoundingOutcome {
    if indices.check_solution(point, tolerance) {
        RoundingOutcome::Candidate {
            point: point.to_vec(),
            objective: indices.objective(point),
        }
    } else {
        RoundingOutcome::NoPoint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restricted_mip_lifts_its_points_without_changing_parent_bounds() {
        let mut model = HighsLp::new();
        model.num_col_ = 3;
        model.num_row_ = 1;
        model.col_cost_ = vec![0.0, 2.0, 3.0];
        model.col_lower_ = vec![0.0; 3];
        model.col_upper_ = vec![1.0, 4.0, 4.0];
        model.row_lower_ = vec![3.0];
        model.row_upper_ = vec![f64::INFINITY];
        model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Integer, HighsVarType::Continuous];
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = vec![0, 1, 2, 3];
        model.a_matrix_.index_ = vec![0; 3];
        model.a_matrix_.value_ = vec![3.0, 3.0, 1.0];
        let mut options = HighsOptions::default();
        options.threads = 1;
        options.mip_lp_solver = "simplex".into();
        options.mip_allow_restart = false;
        options.mip_detect_symmetry = false;
        options.mip_allow_cut_separation_at_nodes = false;
        options.mip_heuristic_run_feasibility_jump = false;
        options.mip_heuristic_run_rins = false;
        options.mip_heuristic_run_root_reduced_cost = false;
        options.mip_heuristic_effort = 0.0;
        options.mip_rel_gap = 0.0;
        options.mip_abs_gap = 0.0;
        let global = BoundHistory::new(model.col_lower_.clone(), model.col_upper_.clone(),
            &model.integrality_, options.mip_feasibility_tolerance);
        let mut local = BoundHistory::from_global_domain(&global);
        local.change_bound(HighsDomainChange { column: 0, boundtype: HighsBoundType::Upper, boundval: 0.0 },
            Reason::branching());
        let indices = LpResolveModel::new(&model, &global);
        let result = solve_restricted_mip(&model, &indices, &local, &options, None, f64::INFINITY, f64::INFINITY).unwrap();
        let RoundingOutcome::Candidate { point, objective } = result.outcome else {
            panic!("the restricted model has a feasible point");
        };
        assert_eq!(point, vec![0.0, 1.0, 0.0]);
        assert_eq!(objective, 2.0);
        assert_eq!(global.bounds().1[0], 1.0);
        assert_eq!(model.col_upper_[0], 1.0);

        let polls = Rc::new(std::cell::Cell::new(0));
        let interrupt: Rc<dyn Fn() -> bool> = {
            let polls = polls.clone();
            Rc::new(move || {
                polls.set(polls.get() + 1);
                true
            })
        };
        let cancelled = solve_restricted_mip(&model, &indices, &local, &options, Some(&interrupt), f64::INFINITY, f64::INFINITY).unwrap();
        assert!(matches!(cancelled.outcome, RoundingOutcome::NoPoint));
        assert!(polls.get() > 0);
    }
}
