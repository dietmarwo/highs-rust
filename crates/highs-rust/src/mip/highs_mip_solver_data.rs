//! Serial root relaxation setup from HiGHS v1.16.1 HighsMipSolverData.cpp (MIT).

use super::highs_analytic_center::{AnalyticCenter, PendingAnalyticCenter};
use super::highs_clique_table::HighsCliqueTable;
use super::highs_conflict_pool::{ConflictEvent, HighsConflictPool};
use super::highs_cut_pool::HighsCutPool;
use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use super::highs_feasibility_jump::{feasibility_jump, FeasibilityJumpResult};
use super::highs_implications::HighsImplications;
use super::highs_lp_aggregator::HighsLpAggregator;
use super::highs_lp_relaxation::{DualProof, HighsLpRelaxation, LpResolveModel, LpStatus};
use super::highs_machine_sched_separator::separate_schedule;
use super::highs_modk_separator::ModkSystem;
use super::highs_objective_function::HighsObjectiveFunction;
use super::highs_node_queue::{HighsNodeQueue, OpenNode};
use super::highs_path_separator::PathArcs;
use super::highs_primal_heuristics::{RandomizedRounding, RoundingConflictReport, root_reduced_cost_neighborhood};
pub use super::highs_primal_heuristics::{RoundingOutcome, RoundingResult};
use super::highs_pseudocost::HighsPseudocost;
use super::highs_redcost_fixing::RootReducedCostFixing;
use super::highs_search::{
    CutPropagationWork, NodeLimits, SearchPath, SerialNodePropagation, SerialNodeSeparation,
    SerialSearchStop, propagate_inference,
};
use super::highs_tableau_separator::HighsTableauSeparator;
use super::highs_transformed_lp::HighsTransformedLp;
use crate::cxx::printf::Arg;
use crate::highs::Highs;
use crate::io::highs_io::{highs_log_dev, K_HIGHS_LOG_DEV_LEVEL_DETAILED};
use crate::lp_data::hconst::{HighsLogType, HighsModelStatus, HighsVarType, K_CALLBACK_MIP_INTERRUPT, K_HIGHS_I_INF, K_HIGHS_OFF_STRING};
use crate::lp_data::highs_callback::{HighsCallbackFunctionType, HighsCallbackInput, HighsCallbackOutput};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsSolution;
use crate::presolve::highs_symmetry::SymmetryGraph;
#[cfg(feature = "structure-trace")]
use crate::study_trace::{mip_event, Event};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_utils::fractionality;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrivialSolutionSource {
    Zero,
    Lower,
    Upper,
    Locks,
}

#[cfg(test)]
mod restart_tests {
    use super::*;
    use crate::mip::highs_domain::Reason;

    #[test]
    fn root_restart_presolves_retained_rows_under_the_same_deadline() {
        let mut lp = HighsLp::new();
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![1.0, 2.0, 3.0];
        lp.col_lower_ = vec![0.0; 3];
        lp.col_upper_ = vec![1.0; 3];
        lp.row_lower_ = vec![1.0, f64::NEG_INFINITY];
        lp.row_upper_ = vec![f64::INFINITY, 1.0];
        lp.integrality_ = vec![HighsVarType::Integer; 3];
        lp.set_matrix_dimensions();
        lp.a_matrix_.start_ = vec![0, 2, 4, 6];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![1.0, 2.0, 1.0, 2.0, 1.0, 1.0];

        let mut options = HighsOptions::default();
        options.presolve = "on".into();
        options.threads = 1;
        options.mip_lp_solver = "simplex".into();
        options.mip_detect_symmetry = false;
        options.mip_heuristic_run_root_reduced_cost = false;
        options.mip_heuristic_run_feasibility_jump = false;
        options.mip_heuristic_effort = 0.0;
        options.mip_rel_gap = 0.0;
        options.mip_abs_gap = 0.0;
        let mut root = RootRelaxation::new(&lp, &options).unwrap();
        let mut objective = HighsObjectiveFunction::new(&lp);
        objective.check_integrality(root.epsilon);
        let mut limits = NodeLimits {
            lp: f64::INFINITY, cutoff: f64::INFINITY, optimality: f64::INFINITY, heuristic: false,
        };
        let mut incumbent = SerialIncumbent {
            objective: &objective, model: LpResolveModel::new(&lp, &root.domain),
            tolerance: root.domain.feasibility_tolerance(), epsilon: root.epsilon, value: f64::INFINITY,
            point: Vec::new(), accept: |_: &[f64], value: f64, _: f64, _: &str| Some(value),
        };
        assert!(!root.root_restart_rate_reached());
        assert!(root.restart_root(&options, None, &|| 1.0, &mut incumbent, &mut limits, 0).is_none());

        // Exercise the restart with one root fixing and a retained LP cut.
        root.domain.change_bound(HighsDomainChange { column: 0, boundval: 0.0, boundtype: HighsBoundType::Upper }, Reason::unspecified());
        assert!(root.root_restart_rate_reached());
        let mut columns = [1];
        let mut values = [1.0];
        let cut = root.cuts.add_cut(2, 6, &mut columns, &mut values, 0.0, true, false, false).unwrap();
        let selected = root.cuts.separate(&[0.0, 1.0, 0.0], &[0.0; 3], &[1.0; 3], 1e-6);
        assert_eq!(selected.as_lp_cuts().index, [cut]);
        assert_eq!(root.lp.add_cuts(selected.as_lp_cuts()), HighsStatus::Ok);
        assert!(root.restart_root(&options, None, &|| 0.0, &mut incumbent, &mut limits, 0).is_none());
        let run = root.restart_root(&options, None, &|| 1.0, &mut incumbent, &mut limits, 7).unwrap();
        assert_eq!(run.status, HighsModelStatus::Optimal);
        assert_eq!(run.lower_bound, 3.0);
        assert_eq!(incumbent.point, [0.0, 0.0, 1.0]);
        assert!(run.pivots >= 7);
    }
}

pub(crate) struct PresolvedInference {
    pub cliques: HighsCliqueTable,
    pub implications: HighsImplications,
}

pub(crate) struct SerialMipResult {
    pub status: HighsModelStatus,
    pub lower_bound: f64,
    pub nodes: i64,
    pub pivots: u64,
}

fn propagate_binary_orders(
    domain: &mut BoundHistory<'_>, groups: &[Vec<HighsInt>],
    cliques: &HighsCliqueTable, implications: &HighsImplications,
) {
    for group in groups {
        let (lower, upper) = domain.bounds();
        let first_zero = group.iter().position(|&col| upper[col as usize] == 0.0).unwrap_or(group.len());
        let ones = group.iter().rposition(|&col| lower[col as usize] == 1.0).map_or(0, |last| last + 1);
        for (columns, boundtype, boundval) in [
            (&group[..ones], HighsBoundType::Lower, 1.0), (&group[first_zero..], HighsBoundType::Upper, 0.0),
        ] {
            for &column in columns {
                domain.change_bound_with_implications(HighsDomainChange { column, boundtype, boundval },
                    Reason::unspecified(), cliques, Some(implications));
                if domain.infeasible() {
                    return;
                }
            }
        }
    }
}

struct RootConflicts<'a> {
    pool: &'a mut HighsConflictPool,
    queue: &'a HighsNodeQueue,
    added: Vec<ConflictEvent>,
    epsilon: f64,
    num_integral: usize,
}

impl RootConflicts<'_> {
    fn learn(&mut self, global: &BoundHistory<'_>, local: &BoundHistory<'_>, proof: Option<&DualProof>) {
        let frontier = if let Some(proof) = proof {
            local.explain_dual_conflict(global, proof, self.queue, self.epsilon)
        } else {
            local.explain_domain_conflict(global, self.queue, self.epsilon, None, None)
        };
        if let Some(mut frontier) = frontier {
            local.resolve_clique_conflict(&mut frontier);
            if !frontier.is_empty() && 10 * frontier.len() <= 1000 + 3 * self.num_integral {
                self.pool.add_conflict_cut(local, &frontier, |_, event| self.added.push(event));
            }
        }
    }

    fn publish(&mut self, domain: &mut BoundHistory<'_>, pseudocost: &mut HighsPseudocost) {
        for event in self.added.drain(..) {
            domain.notify_serial_conflict(self.pool, event);
            let ConflictEvent::Added(id) = event else { unreachable!() };
            let (start, end) = self.pool.ranges()[id as usize];
            pseudocost.increase_conflict_weight();
            for literal in &self.pool.entries()[start as usize..end as usize] {
                pseudocost.increase_conflict_score(literal.column as usize, literal.boundtype == HighsBoundType::Lower);
            }
        }
    }
}

struct SerialIncumbent<'a, 'model, F> {
    objective: &'a HighsObjectiveFunction,
    model: LpResolveModel<'model>,
    tolerance: f64,
    epsilon: f64,
    value: f64,
    point: Vec<f64>,
    accept: F,
}

impl<F: FnMut(&[f64], f64, f64, &'static str) -> Option<f64>> SerialIncumbent<'_, '_, F> {
    fn offer(&mut self, point: &[f64], value: f64, limits: &mut NodeLimits, origin: &'static str) {
        if value >= self.value || !value.is_finite() || !self.model.check_solution(point, self.tolerance) {
            return;
        }
        let Some(value) = (self.accept)(point, value, self.value, origin) else { return };
        self.value = value;
        self.point.clear();
        self.point.extend_from_slice(point);
        let cutoff = self.objective.improving_limit(value, 0.0, 0.0, self.tolerance, self.epsilon);
        limits.cutoff = cutoff;
        limits.optimality = cutoff;
        limits.lp = self.objective.lp_objective_limit(cutoff, self.tolerance);
    }

    fn offer_rounding(&mut self, rounding: RoundingResult, limits: &mut NodeLimits) -> u64 {
        if let RoundingOutcome::Candidate { point, objective } = rounding.outcome {
            self.offer(&point, objective, limits, "heuristic");
        }
        rounding.simplex_iterations
    }
}

pub struct RootSeparationState {
    first_point: Vec<f64>,
    first_objective: f64,
    last_objective: f64,
    average_direction: Vec<f64>,
    progress: f64,
    stalled: HighsInt,
    maximum_rounds: HighsInt,
    pub rounds: HighsInt,
    pub lp_iterations: u64,
}

impl RootSeparationState {
    fn observe(&mut self, objective: f64, point: &[f64], tolerance: f64) {
        let mut norm = HighsCDouble::default();
        for (&first, &value) in self.first_point.iter().zip(point) {
            let direction = first - value;
            norm += direction * direction;
        }
        let scale = f64::from(HighsCDouble::from(1.0) / norm.sqrt());
        let mut norm = HighsCDouble::default();
        let mut dot = HighsCDouble::default();
        for ((&first, &value), average) in self.first_point.iter().zip(point).zip(&mut self.average_direction) {
            let direction = first - value;
            *average = (scale * direction - *average) / self.rounds as f64;
            norm += *average * *average;
            dot += *average * direction;
        }
        let progress = f64::from(dot / norm.sqrt());
        if self.rounds == 1 {
            self.progress = progress;
        } else {
            let alpha = 1.0 / 3.0;
            let smoothed = (1.0 - alpha) * self.progress + alpha * progress;
            if smoothed < self.progress * 1.01 &&
                (objective - self.first_objective <= (self.last_objective - self.first_objective) * 1.001
                    || objective - self.last_objective < 0.0001 * tolerance)
            {
                self.stalled += 1;
            } else {
                self.stalled = 0;
            }
            self.progress = smoothed;
        }
        self.last_objective = objective;
    }
}

pub struct RootRelaxation<'a> {
    model: &'a HighsLp,
    model_indices: LpResolveModel<'a>,
    pub lp: HighsLpRelaxation,
    pub domain: BoundHistory<'a>,
    pub cliques: HighsCliqueTable,
    pub cuts: HighsCutPool,
    cut_propagation: CutPropagationWork,
    pub implications: HighsImplications,
    pub lower_bound: f64,
    pub pseudocost: HighsPseudocost,
    reduced_cost_fixing: RootReducedCostFixing,
    randomized_rounding: Option<RandomizedRounding>,
    first_lp_point: Vec<f64>,
    branching_root_point: Vec<f64>,
    tableau: HighsTableauSeparator,
    tried_machine_separator: bool,
    path_random: HighsRandom,
    pool_soft_limit: HighsInt,
    initial_clique_entries: HighsInt,
    next_clique_cleanup: HighsInt,
    analytic_center: Option<PendingAnalyticCenter>,
    presolve: bool,
    random_seed: HighsInt,
    epsilon: f64,
}

impl<'a> RootRelaxation<'a> {
    /// Generate the reference's pre-root zero, lower, upper and lock points.
    /// The caller checks and installs improving points in original coordinates.
    pub fn trivial_heuristics(
        &self, mut propose: impl FnMut(TrivialSolutionSource, &[f64], f64),
    ) -> HighsModelStatus {
        let model = self.model;
        let tolerance = self.domain.feasibility_tolerance();
        let mut integers = Vec::new();
        for (col, &kind) in model.integrality_.iter().enumerate() {
            if self.domain.fixed_value(col as _).is_some() {
                continue;
            }
            match kind {
                HighsVarType::Continuous => return HighsModelStatus::Notset,
                HighsVarType::Integer => integers.push(col),
                _ => {}
            }
        }
        let mut lower = model.col_lower_.clone();
        let mut upper = model.col_upper_.clone();
        let (mut lower_nonpositive, mut lower_zero, mut lower_finite, mut upper_finite) = (true, true, true, true);
        for &col in &integers {
            lower[col] = lower[col].ceil();
            upper[col] = upper[col].floor();
            if lower[col] > upper[col] || lower[col] == f64::INFINITY || upper[col] == f64::NEG_INFINITY {
                return HighsModelStatus::Infeasible;
            }
            lower_nonpositive &= lower[col] <= 0.0;
            lower_zero &= lower[col] == 0.0;
            lower_finite &= lower[col].is_finite();
            upper_finite &= upper[col].is_finite();
            if !(lower_nonpositive || lower_zero || upper_finite) {
                break;
            }
        }
        let mut point = vec![0.0; model.num_col_ as usize];
        let mut row_values = Vec::new();
        let mut check_rows = |point: &[f64]| {
            model.a_matrix_.product_quad(&mut row_values, point, -1);
            row_values.iter().enumerate().all(|(row, &value)| {
                !(value < model.row_lower_[row] - tolerance || value > model.row_upper_[row] + tolerance)
            })
        };
        if lower_nonpositive && check_rows(&point) {
            propose(TrivialSolutionSource::Zero, &point, self.model_indices.objective(&point));
        }
        if !lower_zero && check_rows(&lower) {
            point.clone_from(&lower);
            propose(TrivialSolutionSource::Lower, &point, self.model_indices.objective(&point));
        }
        if upper_finite && check_rows(&upper) {
            point.clone_from(&upper);
            propose(TrivialSolutionSource::Upper, &point, self.model_indices.objective(&point));
        }
        if lower_finite && upper_finite {
            let matrix = &model.a_matrix_;
            for col in integers {
                let values = &matrix.value_[matrix.start_[col] as usize..matrix.start_[col + 1] as usize];
                let positive = values.iter().filter(|&&value| value > 0.0).count();
                point[col] = if positive > values.len() - positive { lower[col] } else { upper[col] };
            }
            if check_rows(&point) {
                propose(TrivialSolutionSource::Locks, &point, self.model_indices.objective(&point));
            }
        }
        HighsModelStatus::Notset
    }

    pub(crate) fn round_integral_row_bounds(model: &mut HighsLp, options: &HighsOptions) {
        let mut integral = vec![true; model.num_row_ as usize];
        let matrix = &model.a_matrix_;
        for (col, &kind) in model.integrality_.iter().enumerate() {
            for entry in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                integral[matrix.index_[entry] as usize] &=
                    kind != HighsVarType::Continuous
                        && fractionality(matrix.value_[entry]).0 <= options.small_matrix_value;
            }
        }
        let tol = options.mip_feasibility_tolerance;
        for (row, is_integral) in integral.into_iter().enumerate() {
            if is_integral {
                model.row_lower_[row] = (model.row_lower_[row] - tol).ceil();
                model.row_upper_[row] = (model.row_upper_[row] + tol).floor();
            }
        }
    }

    pub fn new(model: &'a HighsLp, options: &HighsOptions) -> Result<Self, HighsStatus> {
        Self::with_presolved_inference(model, options, None)
    }

    pub(crate) fn with_presolved_inference(
        model: &'a HighsLp, options: &HighsOptions, inference: Option<PresolvedInference>,
    ) -> Result<Self, HighsStatus> {
        let domain = BoundHistory::new(
            model.col_lower_.clone(),
            model.col_upper_.clone(),
            &model.integrality_,
            options.mip_feasibility_tolerance,
        )
        .with_model_rows(model, options.small_matrix_value);
        let lp = HighsLpRelaxation::new(
            model.clone(), &model.col_lower_, &model.col_upper_, options, !options.mip_root_presolve_only,
        )?;
        let model_indices = LpResolveModel::new(model, &domain);
        let lower_bound = model_indices.objective_lower_bound(&domain);
        let inference = inference.unwrap_or_else(|| PresolvedInference {
            cliques: HighsCliqueTable::new(model.num_col_ as usize),
            implications: HighsImplications::new(model.num_col_ as usize, model.num_row_ as usize),
        });
        let initial_clique_entries = inference.cliques.num_entries();
        Ok(Self {
            model,
            model_indices,
            lp,
            domain,
            cliques: inference.cliques,
            cuts: HighsCutPool::new(model.num_col_, options.mip_pool_age_limit, options.mip_pool_soft_limit),
            cut_propagation: CutPropagationWork::default(),
            implications: inference.implications,
            lower_bound,
            pseudocost: HighsPseudocost::new(model.num_col_ as usize, options.mip_pscost_minreliable),
            reduced_cost_fixing: RootReducedCostFixing::default(),
            randomized_rounding: None,
            first_lp_point: Vec::new(),
            branching_root_point: Vec::new(),
            tableau: HighsTableauSeparator::default(),
            tried_machine_separator: false,
            path_random: HighsRandom::new(options.random_seed as _),
            pool_soft_limit: options.mip_pool_soft_limit,
            initial_clique_entries,
            next_clique_cleanup: model.num_nz(),
            analytic_center: options.mip_find_analytic_centre.then(|| PendingAnalyticCenter::start(model)),
            presolve: options.presolve != K_HIGHS_OFF_STRING,
            random_seed: options.random_seed,
            epsilon: options.small_matrix_value,
        })
    }

    /// Propagate and solve the first root relaxation. The caller owns the
    /// original-space incumbent test and subsequent root processing.
    pub fn evaluate(
        &mut self,
        remaining_time: impl Fn() -> f64,
        try_incumbent: impl FnMut(&[f64], f64),
    ) -> LpStatus {
        if !self.prepare_domain() {
            return LpStatus::Infeasible;
        }
        let status = self.lp.resolve(
            &self.model_indices,
            &mut self.domain,
            &self.cliques,
            Some(&self.implications),
            remaining_time,
            K_HIGHS_I_INF,
            f64::INFINITY,
            try_incumbent,
        );
        if status.dual_feasible() {
            self.lower_bound = self.lower_bound.max(self.lp.objective);
        } else if status == LpStatus::Infeasible {
            self.lower_bound = f64::INFINITY;
        }
        self.lp.finish_root_presolve();
        if self.randomized_rounding.is_none() && status.has_point() {
            self.first_lp_point.clone_from(&self.lp.solver().get_solution().col_value);
            self.randomized_rounding = Some(RandomizedRounding::new(
                &self.lp, &self.model_indices, &self.domain, &self.cliques, self.random_seed,
            ));
        }
        status
    }

    pub fn randomized_rounding(
        &mut self, options: &HighsOptions, remaining_time: f64,
    ) -> Result<RoundingResult, HighsStatus> {
        self.randomized_rounding_with_report(options, remaining_time, &mut |_, _, _| {})
    }

    fn randomized_rounding_with_report(
        &mut self, options: &HighsOptions, remaining_time: f64, report: &mut RoundingConflictReport<'_>,
    ) -> Result<RoundingResult, HighsStatus> {
        let Some(rounding) = self.randomized_rounding.as_mut() else {
            return Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 });
        };
        rounding.run(
            self.model, &self.model_indices, &self.domain, &self.cliques, &self.implications,
            &self.lp.solver().get_solution().col_value, options, remaining_time, report,
        )
    }

    pub fn zi_round_current_point(&self) -> RoundingOutcome {
        self.randomized_rounding.as_ref().map_or(RoundingOutcome::NoPoint, |rounding| {
            rounding.zi_round(self.model, &self.model_indices, &self.lp.solver().get_solution().col_value,
                self.domain.feasibility_tolerance())
        })
    }

    pub fn feasibility_pump(
        &mut self, options: &HighsOptions, remaining_time: impl Fn() -> f64,
    ) -> Result<RoundingResult, HighsStatus> {
        self.feasibility_pump_with_report(options, remaining_time, &mut |_, _, _| {})
    }

    fn feasibility_pump_with_report(
        &mut self, options: &HighsOptions, remaining_time: impl Fn() -> f64, report: &mut RoundingConflictReport<'_>,
    ) -> Result<RoundingResult, HighsStatus> {
        let Some(rounding) = self.randomized_rounding.as_mut() else {
            return Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 });
        };
        rounding.feasibility_pump(
            &self.lp, self.model, &self.model_indices, &self.domain, &self.cliques,
            &self.implications, options, remaining_time, report,
        )
    }

    /// Run the serial root and frontier under a shared time and interruption limit.
    pub(crate) fn solve_serial(
        &mut self, options: &HighsOptions, subproblem: bool, start: Option<&[f64]>,
        interrupt: Option<&std::rc::Rc<dyn Fn() -> bool>>,
        remaining_time: impl Fn() -> f64,
        accept: impl FnMut(&[f64], f64, f64, &'static str) -> Option<f64>,
    ) -> Result<SerialMipResult, HighsStatus> {
        let symmetry = if options.mip_detect_symmetry && remaining_time() > 0.0 {
            SymmetryGraph::new(self.model, self.epsilon).binary_orders(self.model, || remaining_time() <= 0.0)
        } else {
            Vec::new()
        };
        let child_interrupt: Option<HighsCallbackFunctionType> = interrupt.cloned().map(|poll| {
            std::rc::Rc::new(move |_, _: &[u8], _: &HighsCallbackOutput, input: &mut HighsCallbackInput| {
                input.user_interrupt = poll();
            }) as HighsCallbackFunctionType
        });
        if let Some(callback) = child_interrupt.clone() {
            self.lp.set_interrupt_callback(callback);
        }
        let mut objective = HighsObjectiveFunction::new(self.model);
        objective.check_integrality(self.epsilon);
        let mut incumbent = SerialIncumbent {
            objective: &objective, model: LpResolveModel::new(self.model, &self.domain),
            tolerance: self.domain.feasibility_tolerance(), epsilon: self.epsilon,
            value: f64::INFINITY, point: Vec::new(), accept,
        };
        let mut limits = NodeLimits {
            lp: f64::INFINITY, cutoff: f64::INFINITY, optimality: f64::INFINITY, heuristic: false,
        };
        if let Some(point) = start.filter(|point| point.len() == self.model.num_col_ as usize) {
            incumbent.offer(point, self.model_indices.objective(point), &mut limits, "supplied_start");
        }
        let mut queue = HighsNodeQueue::new(self.model.num_col_ as usize);
        let mut conflict_pool = HighsConflictPool::new(5 * options.mip_pool_age_limit, options.mip_pool_soft_limit);
        let mut heuristic_pivots = 0;
        let mut restart = None;
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Phase { name: "root_enter", status: None });
        let root_status = self.solve_serial_root(
            options, subproblem, interrupt, child_interrupt, &remaining_time, &queue, &mut conflict_pool, &mut incumbent, &mut limits,
            &mut heuristic_pivots, &mut restart,
        );
        #[cfg(feature = "structure-trace")]
        self.study_progress("root_exit", root_status, None);
        if !subproblem {
            self.trace_root(options, "finish", 0, 0, incumbent.value);
        }
        if let Some(run) = restart {
            return Ok(run);
        }
        let terminal = if root_status == LpStatus::Infeasible || self.lower_bound > limits.cutoff {
            Some(if incumbent.value.is_finite() {
                HighsModelStatus::Optimal
            } else {
                HighsModelStatus::Infeasible
            })
        } else if remaining_time() <= 0.0 || *self.lp.solver().get_model_status() == HighsModelStatus::TimeLimit {
            Some(HighsModelStatus::TimeLimit)
        } else if root_status == LpStatus::Unbounded {
            Some(if incumbent.value.is_finite() { HighsModelStatus::Unbounded } else { HighsModelStatus::UnboundedOrInfeasible })
        } else {
            None
        };
        if let Some(status) = terminal {
            let lower_bound = match status {
                HighsModelStatus::Optimal => incumbent.value,
                HighsModelStatus::Infeasible => f64::INFINITY,
                _ => self.lower_bound,
            };
            return Ok(SerialMipResult {
                status, lower_bound, nodes: i64::from(status != HighsModelStatus::TimeLimit),
                pivots: self.lp.simplex_iterations + heuristic_pivots,
            });
        }
        if !root_status.has_point() || self.lp.remove_obsolete_cuts(&mut self.cuts) == HighsStatus::Error {
            return Err(HighsStatus::Error);
        }
        if let Some(run) = self.restart_root(options, interrupt, &remaining_time, &mut incumbent, &mut limits, heuristic_pivots) {
            return Ok(run);
        }
        self.model_indices.remove_fixed_indices(&self.domain);
        let point = if self.branching_root_point.is_empty() {
            self.lp.solver().get_solution().col_value.clone()
        } else {
            std::mem::take(&mut self.branching_root_point)
        };
        let estimate = self.lp.best_estimate(&self.model_indices, &self.pseudocost, incumbent.tolerance);
        queue.insert(OpenNode {
            changes: Vec::new(), branchings: Vec::new(), lower_bound: self.lower_bound, estimate, depth: 1,
        });
        let mut search = SearchPath::new(&self.domain);
        search.use_conflict_pool(conflict_pool);
        search.use_root_fixing(std::mem::take(&mut self.reduced_cost_fixing), limits.cutoff);
        let propagation = SerialNodePropagation { global: &self.domain, objective: &objective, epsilon: self.epsilon };
        #[cfg(feature = "structure-trace")]
        self.study_progress("tree_enter", root_status, Some(0));
        let node_separation = options.mip_allow_cut_separation_at_nodes.then(|| SerialNodeSeparation {
            tableau: &mut self.tableau,
            domain: BoundHistory::from_global_domain(&self.domain),
            model: self.model,
            root_objective: self.model_indices.objective(&point),
            random_seed: self.random_seed,
            pool_soft_limit: self.pool_soft_limit,
        });
        let incumbent = std::cell::RefCell::new(incumbent);
        let remaining_time = &remaining_time;
        let report = search.run_serial_frontier_with_heuristics(
            &mut self.lp, &self.model_indices, &self.cliques, Some(&self.implications), &mut self.cuts,
            &mut queue, &mut self.pseudocost, remaining_time, i64::from(options.mip_max_nodes),
            i64::from(options.mip_max_leaves), (options.mip_max_stall_nodes != K_HIGHS_I_INF)
                .then_some(i64::from(options.mip_max_stall_nodes)), node_separation,
            &mut limits, &point, self.epsilon, Some(propagation),
            |domain, _| propagate_binary_orders(domain, &symmetry, &self.cliques, &self.implications), |lp, limits| {
                if !(options.mip_heuristic_run_rens || options.mip_heuristic_run_rins)
                    || heuristic_pivots >= 10_000 + (lp.simplex_iterations as f64 * options.mip_heuristic_effort) as u64
                {
                    return false;
                }
                let Some(rounding) = &self.randomized_rounding else { return false };
                let mut incumbent = incumbent.borrow_mut();
                let prior = incumbent.value;
                let point = &lp.solver().get_solution().col_value;
                let result = if prior.is_finite() && options.mip_heuristic_run_rins {
                    rounding.rins(self.model, &self.model_indices, &self.domain, &self.cliques,
                        &self.implications, point, &incumbent.point, limits.cutoff, options, interrupt, remaining_time)
                } else if !prior.is_finite() && options.mip_heuristic_run_rens {
                    rounding.rens(self.model, &self.model_indices, &self.domain, &self.cliques,
                        &self.implications, point, limits.cutoff, options, interrupt, remaining_time)
                } else {
                    return false;
                };
                if let Ok(rounding) = result {
                    heuristic_pivots += incumbent.offer_rounding(rounding, limits);
                }
                incumbent.value < prior
            }, |point, value, limits| incumbent.borrow_mut().offer(point, value, limits, "tree"),
        )?;
        let incumbent = incumbent.into_inner();
        let (status, lower_bound) = match report.stop {
            SerialSearchStop::Exhausted if incumbent.value.is_finite() => (HighsModelStatus::Optimal, incumbent.value),
            SerialSearchStop::Exhausted => (HighsModelStatus::Infeasible, f64::INFINITY),
            SerialSearchStop::NodeLimit | SerialSearchStop::LeafLimit | SerialSearchStop::StallLimit => (HighsModelStatus::SolutionLimit, report.lower_bound),
            SerialSearchStop::TimeLimit => (HighsModelStatus::TimeLimit, report.lower_bound),
            SerialSearchStop::NeedsBranching => return Err(HighsStatus::Error),
        };
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Progress {
            name: "tree_exit",
            status: crate::lp_data::highs_model_utils::util_model_status_to_string(status),
            rows: i64::from(self.lp.solver().get_lp().num_row_),
            columns: i64::from(self.model.num_col_),
            pivots: self.lp.simplex_iterations + heuristic_pivots,
            nodes: Some(report.nodes), bound: lower_bound + self.model.offset_,
            objective: incumbent.value + self.model.offset_,
        });
        Ok(SerialMipResult { status, lower_bound, nodes: report.nodes, pivots: self.lp.simplex_iterations + heuristic_pivots })
    }

    fn restart_root(
        &self, options: &HighsOptions, interrupt: Option<&std::rc::Rc<dyn Fn() -> bool>>,
        remaining_time: &impl Fn() -> f64, incumbent: &mut SerialIncumbent<'_, 'a, impl FnMut(&[f64], f64, f64, &'static str) -> Option<f64>>,
        limits: &mut NodeLimits, heuristic_pivots: u64,
    ) -> Option<SerialMipResult> {
        if !options.mip_allow_restart || !self.presolve || options.restart_presolve_reduction_limit == 0 {
            return None;
        }
        let (lower, upper) = self.domain.bounds();
        let fixed = self.model.integrality_.iter().enumerate().any(|(col, &kind)| {
            kind == HighsVarType::Integer && lower[col] == upper[col]
                && self.model.col_lower_[col] < self.model.col_upper_[col]
        });
        if !fixed || remaining_time() <= 0.0 {
            return None;
        }
        let mut model = self.lp.solver().get_lp().clone();
        model.col_lower_.copy_from_slice(lower);
        model.col_upper_.copy_from_slice(upper);
        model.integrality_.clone_from(&self.model.integrality_);
        model.offset_ = 0.0;
        let mut solver = Highs::new();
        solver.rust_serial_mip_ = true;
        let mut options = options.clone();
        options.mip_allow_restart = false;
        options.presolve_reduction_limit = options.restart_presolve_reduction_limit;
        options.time_limit = remaining_time().max(0.0);
        solver.pass_options(&options);
        solver.set_option_value_bool("output_flag", false);
        if solver.pass_model_lp(model) == HighsStatus::Error {
            return None;
        }
        if !incumbent.point.is_empty() {
            let model = solver.get_lp();
            let reduced = LpResolveModel::new(model, &self.domain);
            if reduced.check_solution(&incumbent.point, incumbent.tolerance) {
                solver.set_solution(&HighsSolution { col_value: incumbent.point.clone(), ..HighsSolution::default() });
            }
        }
        if let Some(interrupt) = interrupt.cloned() {
            solver.set_callback(Some(std::rc::Rc::new(move |_, _, _, input| input.user_interrupt = interrupt())));
            solver.start_callback(K_CALLBACK_MIP_INTERRUPT);
        }
        // Model conversion and incumbent validation also use the parent budget.
        let time_limit = remaining_time();
        if time_limit <= 0.0 {
            return None;
        }
        solver.set_option_value_double("time_limit", time_limit);
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Phase { name: "root_restart_enter", status: None });
        let child_status = solver.run();
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Phase { name: "root_restart_exit", status: Some(
            crate::lp_data::highs_model_utils::util_model_status_to_string(*solver.get_model_status())),
        });
        if child_status == HighsStatus::Error {
            return None;
        }
        let info = solver.get_info();
        let mut status = *solver.get_model_status();
        if !matches!(status, HighsModelStatus::Optimal | HighsModelStatus::Infeasible
            | HighsModelStatus::TimeLimit | HighsModelStatus::Interrupt | HighsModelStatus::SolutionLimit)
        {
            return None;
        }
        let solution = solver.get_solution();
        if solution.value_valid {
            let value = self.model_indices.objective(&solution.col_value);
            let improving = value < incumbent.value;
            incumbent.offer(&solution.col_value, value, limits, "restart");
            if improving && value < incumbent.value {
                return None;
            }
        } else if status == HighsModelStatus::Optimal {
            return None;
        }
        if status == HighsModelStatus::Infeasible && incumbent.value.is_finite() {
            status = HighsModelStatus::Optimal;
        }
        let lower_bound = match status {
            HighsModelStatus::Optimal => incumbent.value,
            HighsModelStatus::Infeasible => f64::INFINITY,
            _ => self.lower_bound.max(info.mip_dual_bound).min(incumbent.value),
        };
        Some(SerialMipResult {
            status, lower_bound, nodes: info.mip_node_count.max(0),
            pivots: self.lp.simplex_iterations + heuristic_pivots + info.simplex_iteration_count.max(0) as u64,
        })
    }

    fn root_restart_rate_reached(&self) -> bool {
        let (lower, upper) = self.domain.bounds();
        let mut integers = 0_usize;
        let mut fixed = 0;
        for (col, &kind) in self.model.integrality_.iter().enumerate() {
            if kind == HighsVarType::Integer && self.model.col_lower_[col] < self.model.col_upper_[col] {
                integers += 1;
                fixed += usize::from(lower[col] == upper[col]);
            }
        }
        fixed > 0 && fixed >= integers.div_ceil(10)
    }

    fn solve_serial_root(
        &mut self, options: &HighsOptions, subproblem: bool, interrupt: Option<&std::rc::Rc<dyn Fn() -> bool>>,
        child_interrupt: Option<HighsCallbackFunctionType>,
        remaining_time: &impl Fn() -> f64, queue: &HighsNodeQueue, conflict_pool: &mut HighsConflictPool,
        incumbent: &mut SerialIncumbent<'_, 'a, impl FnMut(&[f64], f64, f64, &'static str) -> Option<f64>>, limits: &mut NodeLimits,
        heuristic_pivots: &mut u64, restart: &mut Option<SerialMipResult>,
    ) -> LpStatus {
        let mut conflicts = RootConflicts {
            pool: conflict_pool, queue, added: Vec::new(), epsilon: self.epsilon,
            num_integral: self.model_indices.integral_columns().len(),
        };
        let trivial = self.trivial_heuristics(|_, point, value| incumbent.offer(point, value, limits, "heuristic"));
        if trivial == HighsModelStatus::Infeasible {
            return LpStatus::Infeasible;
        }
        if options.mip_heuristic_run_feasibility_jump && !cfg!(feature = "highsint64")
            && self.lower_bound <= limits.cutoff && remaining_time() > 0.0
        {
            let start = (!incumbent.point.is_empty()).then_some(incumbent.point.as_slice());
            match feasibility_jump(self.model, options, start, || remaining_time() <= 0.0) {
                FeasibilityJumpResult::Feasible { point, .. } => {
                    incumbent.offer(&point, self.model_indices.objective(&point), limits, "heuristic");
                }
                FeasibilityJumpResult::InconsistentBounds => return LpStatus::Infeasible,
                FeasibilityJumpResult::NoPoint => {}
            }
        }
        if self.lower_bound > limits.cutoff || remaining_time() <= 0.0 {
            return LpStatus::NotSet;
        }
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Model { name: "root_lp_enter", status: None, lp: self.lp.solver().get_lp() });
        let status = self.evaluate(remaining_time, |point, value| incumbent.offer(point, value, limits, "root"));
        #[cfg(feature = "structure-trace")]
        self.study_progress("root_lp_exit", status, None);
        if !subproblem {
            self.trace_root(options, "initial", 0, 0, incumbent.value);
        }
        if !status.has_point() {
            return status;
        }
        self.record_root_reduced_costs();
        self.offer_integral_root(incumbent, limits);
        if self.lower_bound > limits.cutoff {
            return status;
        }
        if options.mip_heuristic_run_zi_round {
            if let RoundingOutcome::Candidate { point, objective } = self.zi_round_current_point() {
                incumbent.offer(&point, objective, limits, "heuristic");
            }
        }
        if let Ok(rounding) = self.randomized_rounding_with_report(options, remaining_time(), &mut |global, local, proof| {
            conflicts.learn(global, local, proof);
        }) {
            *heuristic_pivots += incumbent.offer_rounding(rounding, limits);
        }
        conflicts.publish(&mut self.domain, &mut self.pseudocost);
        let mut separation = self.root_separation_state(subproblem, 0);
        let mut centre_pending = self.analytic_center.is_some();
        let mut tried_early_restart = false;
        loop {
            if let Err(status) = self.update_serial_root(remaining_time, conflicts.pool, incumbent, limits) {
                return status;
            }
            if self.lower_bound > limits.cutoff || remaining_time() <= 0.0 {
                return self.lp.status;
            }
            if !self.lp.status.has_point() || self.lp.fractional.is_empty()
                || separation.rounds >= separation.maximum_rounds || separation.stalled >= 3
            {
                break;
            }
            if !subproblem && !tried_early_restart && self.presolve && options.mip_allow_restart
                && options.restart_presolve_reduction_limit != 0 && self.root_restart_rate_reached()
            {
                tried_early_restart = true;
                self.trace_root(options, "restart", separation.rounds, 0, incumbent.value);
                *restart = self.restart_root(options, interrupt, remaining_time, incumbent, limits, *heuristic_pivots);
                if restart.is_some() {
                    return self.lp.status;
                }
            }
            let changes = match self.separate_root_step(
                &mut separation, queue, remaining_time, limits.lp,
                |point, value| incumbent.offer(point, value, limits, "root"),
            ) {
                Ok(changes) => changes,
                Err(status) => return status,
            };
            if let Err(status) = self.update_serial_root(remaining_time, conflicts.pool, incumbent, limits) {
                return status;
            }
            if !incumbent.value.is_finite() {
                if let Ok(rounding) = self.randomized_rounding_with_report(options, remaining_time(), &mut |global, local, proof| {
                    conflicts.learn(global, local, proof);
                }) {
                    *heuristic_pivots += incumbent.offer_rounding(rounding, limits);
                }
                conflicts.publish(&mut self.domain, &mut self.pseudocost);
                if let Err(status) = self.update_serial_root(remaining_time, conflicts.pool, incumbent, limits) {
                    return status;
                }
            }
            if centre_pending && !subproblem && separation.rounds >= 5 {
                centre_pending = false;
                if let Some(centre) = self.finish_analytic_center(remaining_time(), child_interrupt.clone()) {
                    Self::trace_centre(options, &centre);
                    if let Ok(rounding) = self.central_rounding_with_report(&centre, options, remaining_time, &mut |global, local, proof| {
                        conflicts.learn(global, local, proof);
                    }) {
                        *heuristic_pivots += incumbent.offer_rounding(rounding, limits);
                    }
                    conflicts.publish(&mut self.domain, &mut self.pseudocost);
                    if let Err(status) = self.update_serial_root(remaining_time, conflicts.pool, incumbent, limits) {
                        return status;
                    }
                }
            }
            separation.observe(self.lp.objective, &self.lp.solver().get_solution().col_value, self.domain.feasibility_tolerance());
            #[cfg(feature = "structure-trace")]
            self.study_progress("root_progress", self.lp.status, None);
            if !subproblem {
                self.trace_root(options, "round", separation.rounds, changes, incumbent.value);
            }
            if changes == 0 {
                break;
            }
        }
        if let Err(status) = self.update_serial_root(remaining_time, conflicts.pool, incumbent, limits) {
            return status;
        }
        self.branching_root_point.clone_from(&self.lp.solver().get_solution().col_value);
        if options.mip_heuristic_run_zi_round {
            if let Some(rounding) = &self.randomized_rounding {
                if let RoundingOutcome::Candidate { point, objective } = rounding.zi_round(
                    self.model, &self.model_indices, &self.first_lp_point, self.domain.feasibility_tolerance(),
                ) {
                    incumbent.offer(&point, objective, limits, "heuristic");
                }
            }
        }
        if centre_pending {
            if let Some(centre) = self.finish_analytic_center(remaining_time(), child_interrupt) {
                if !subproblem {
                    Self::trace_centre(options, &centre);
                }
                if let Ok(rounding) = self.central_rounding_with_report(&centre, options, remaining_time, &mut |global, local, proof| {
                    conflicts.learn(global, local, proof);
                }) {
                    *heuristic_pivots += incumbent.offer_rounding(rounding, limits);
                }
                conflicts.publish(&mut self.domain, &mut self.pseudocost);
                if let Err(status) = self.finish_root_heuristic(
                    &mut separation, queue, remaining_time, conflicts.pool, incumbent, limits,
                ) {
                    return status;
                }
            }
        }
        let within_budget = |incumbent: f64, lp_pivots: u64, heuristic_pivots: u64| {
            !incumbent.is_finite() || (heuristic_pivots as f64)
                < 10_000.0 + (lp_pivots + heuristic_pivots) as f64 * options.mip_heuristic_effort
        };
        if options.mip_heuristic_run_root_reduced_cost && self.lower_bound <= limits.cutoff
            && within_budget(incumbent.value, self.lp.simplex_iterations, *heuristic_pivots) && remaining_time() > 0.0
        {
            let pending = self.reduced_cost_fixing.lurking_bounds(self.model_indices.integral_columns(), &self.domain);
            if let Ok(result) = root_reduced_cost_neighborhood(
                self.model, &self.model_indices, &self.domain, &self.cliques, &self.implications,
                pending, self.lower_bound, limits.cutoff, options, interrupt, remaining_time,
            ) {
                *heuristic_pivots += incumbent.offer_rounding(result, limits);
            }
            if let Err(status) = self.finish_root_heuristic(
                &mut separation, queue, remaining_time, conflicts.pool, incumbent, limits,
            ) {
                return status;
            }
        }
        if options.mip_heuristic_run_rens && self.lower_bound <= limits.cutoff
            && within_budget(incumbent.value, self.lp.simplex_iterations, *heuristic_pivots) && remaining_time() > 0.0
        {
            if let Some(rounding) = &self.randomized_rounding {
                if let Ok(result) = rounding.rens(
                    self.model, &self.model_indices, &self.domain, &self.cliques, &self.implications,
                    &self.branching_root_point, limits.cutoff, options, interrupt, remaining_time,
                ) {
                    *heuristic_pivots += incumbent.offer_rounding(result, limits);
                }
            }
            if let Err(status) = self.finish_root_heuristic(
                &mut separation, queue, remaining_time, conflicts.pool, incumbent, limits,
            ) {
                return status;
            }
        }
        if !subproblem && !incumbent.value.is_finite() && remaining_time() > 0.0 {
            if let Ok(rounding) = self.feasibility_pump_with_report(options, remaining_time, &mut |global, local, proof| {
                conflicts.learn(global, local, proof);
            }) {
                *heuristic_pivots += incumbent.offer_rounding(rounding, limits);
            }
            conflicts.publish(&mut self.domain, &mut self.pseudocost);
        }
        self.finish_root_heuristic(&mut separation, queue, remaining_time, conflicts.pool, incumbent, limits)
            .err().unwrap_or(self.lp.status)
    }

    #[cfg(feature = "structure-trace")]
    fn study_progress(&self, name: &'static str, status: LpStatus, nodes: Option<i64>) {
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Progress {
            name,
            status: match status {
                LpStatus::NotSet => "NotSet",
                LpStatus::Optimal => "Optimal",
                LpStatus::Infeasible => "Infeasible",
                LpStatus::UnscaledDualFeasible => "UnscaledDualFeasible",
                LpStatus::UnscaledPrimalFeasible => "UnscaledPrimalFeasible",
                LpStatus::UnscaledInfeasible => "UnscaledInfeasible",
                LpStatus::Unbounded => "Unbounded",
                LpStatus::Error => "Error",
            },
            rows: i64::from(self.lp.solver().get_lp().num_row_),
            columns: i64::from(self.model.num_col_),
            pivots: self.lp.simplex_iterations, nodes, bound: self.lower_bound + self.model.offset_,
            objective: if status.has_point() { self.lp.objective + self.model.offset_ } else { f64::NAN },
        });
    }

    fn trace_root(&self, options: &HighsOptions, phase: &str, round: HighsInt, changes: usize, upper: f64) {
        highs_log_dev(&options.log_options, HighsLogType::Detailed,
            "SerialMIP root %s round=%d changes=%u rows=%d cols=%d fractional=%u pool=%d pivots=%u objective=%.17g lower=%.17g upper=%.17g\n",
            &[phase.into(), round.into(), changes.into(), self.lp.solver().get_lp().num_row_.into(),
                self.model.num_col_.into(), self.lp.fractional.len().into(), self.cuts.len().into(),
                self.lp.simplex_iterations.into(), Arg::F(self.lp.objective), self.lower_bound.into(), upper.into()]);
    }

    fn trace_centre(options: &HighsOptions, centre: &AnalyticCenter) {
        let log = &options.log_options;
        if !log.output_flag() || log.log_dev_level() < K_HIGHS_LOG_DEV_LEVEL_DETAILED {
            return;
        }
        // FNV-1a over the little-endian binary64 values, including their order.
        let mut digest = 0xcbf29ce484222325_u64;
        for value in &centre.values {
            for byte in value.to_le_bytes() {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        highs_log_dev(log, HighsLogType::Detailed,
            "SerialMIP centre status=%d iterations=%d size=%u digest=%016x\n",
            &[(centre.status as i32).into(), centre.iterations.into(), centre.values.len().into(), digest.into()]);
    }

    fn finish_root_heuristic(
        &mut self, separation: &mut RootSeparationState, queue: &HighsNodeQueue,
        remaining_time: &impl Fn() -> f64, conflicts: &mut HighsConflictPool,
        incumbent: &mut SerialIncumbent<'_, 'a, impl FnMut(&[f64], f64, f64, &'static str) -> Option<f64>>,
        limits: &mut NodeLimits,
    ) -> Result<(), LpStatus> {
        let pending = !self.domain.changed_cols().is_empty();
        let prior = self.domain.changes().len();
        self.update_serial_root(remaining_time, conflicts, incumbent, limits)?;
        if (pending || self.domain.changes().len() > prior) && self.lower_bound <= limits.cutoff
            && self.lp.status.has_point() && !self.lp.fractional.is_empty()
        {
            self.separate_root_step(separation, queue, remaining_time, limits.lp,
                |point, value| incumbent.offer(point, value, limits, "root"))?;
            self.update_serial_root(remaining_time, conflicts, incumbent, limits)?;
        }
        Ok(())
    }

    fn update_serial_root(
        &mut self, remaining_time: &impl Fn() -> f64, conflicts: &mut HighsConflictPool,
        incumbent: &mut SerialIncumbent<'_, 'a, impl FnMut(&[f64], f64, f64, &'static str) -> Option<f64>>, limits: &mut NodeLimits,
    ) -> Result<(), LpStatus> {
        if remaining_time() <= 0.0 {
            return Err(LpStatus::Error);
        }
        self.domain.propagate_objective_cutoff(
            incumbent.objective, limits.cutoff, self.epsilon, &self.cliques, Some(&self.implications),
        );
        if limits.cutoff.is_finite() {
            self.propagate_root_reduced_costs(limits.cutoff);
        }
        propagate_inference(
            &mut self.domain, Some(conflicts), &self.cuts, Some(&mut self.cut_propagation),
            &self.cliques, Some(&self.implications),
        );
        self.resolve_separation_domain(remaining_time, K_HIGHS_I_INF, limits.lp,
            |point, value| incumbent.offer(point, value, limits, "root"))?;
        if self.lp.status.dual_feasible() {
            self.lower_bound = self.lower_bound.max(self.lp.objective);
        }
        self.offer_integral_root(incumbent, limits);
        Ok(())
    }

    fn offer_integral_root(
        &self, incumbent: &mut SerialIncumbent<'_, 'a, impl FnMut(&[f64], f64, f64, &'static str) -> Option<f64>>, limits: &mut NodeLimits,
    ) {
        if self.lp.status.primal_feasible() && self.lp.fractional.is_empty() {
            incumbent.offer(&self.lp.solver().get_solution().col_value, self.lp.objective, limits, "root");
        }
    }

    pub(crate) fn prove_fractional_root(
        &mut self, options: &HighsOptions, remaining_time: f64,
    ) -> Option<(Vec<f64>, u64)> {
        let mut has_pre_root_incumbent = false;
        self.trivial_heuristics(|_, point, _| has_pre_root_incumbent |= self.check_reduced_point(point));
        if has_pre_root_incumbent {
            return None;
        }
        let rounding = self.randomized_rounding(options, remaining_time).ok()?;
        let RoundingOutcome::Candidate { point, objective } = rounding.outcome else {
            return None;
        };
        let mut function = HighsObjectiveFunction::new(self.model);
        function.check_integrality(self.epsilon);
        if function.integral_scale() == 0.0 {
            return None;
        }
        let cutoff = function.improving_limit(
            objective, 0.0, 0.0, self.domain.feasibility_tolerance(), self.epsilon,
        );
        self.record_root_reduced_costs();
        self.domain.propagate_objective_cutoff(&function, cutoff, self.epsilon, &self.cliques, Some(&self.implications));
        if !self.domain.infeasible() {
            self.domain.propagate_model_rows(&self.cliques, Some(&self.implications));
        }
        if !self.domain.infeasible() {
            self.propagate_root_reduced_costs(cutoff);
            if !self.domain.infeasible() && (self.lower_bound <= cutoff || !self.domain.changed_cols().is_empty()) {
                return None;
            }
        }
        // The reference leaves the rounding LP's iterations in the temporary
        // relaxation rather than adding them to the root's reported work.
        Some((point, self.lp.simplex_iterations))
    }

    pub(crate) fn prepare_domain(&mut self) -> bool {
        self.domain.propagate_model_rows(&self.cliques, Some(&self.implications));
        if self.domain.infeasible() {
            self.lower_bound = f64::INFINITY;
            return false;
        }
        self.model_indices.remove_fixed_indices(&self.domain);
        true
    }

    pub(crate) fn zero_objective_incumbent(
        &self, options: &HighsOptions, expired: impl Fn() -> bool,
    ) -> FeasibilityJumpResult {
        let mut incumbent = None;
        let trivial = self.trivial_heuristics(|_, point, _| {
            if incumbent.is_none() && self.check_reduced_point(point) {
                incumbent = Some(point.to_vec());
            }
        });
        if trivial == HighsModelStatus::Infeasible {
            return FeasibilityJumpResult::InconsistentBounds;
        }
        if let Some(point) = incumbent {
            return FeasibilityJumpResult::Feasible { point, effort: 0 };
        }
        match feasibility_jump(self.model, options, None, expired) {
            FeasibilityJumpResult::Feasible { point, effort } if self.check_reduced_point(&point) => {
                FeasibilityJumpResult::Feasible { point, effort }
            }
            FeasibilityJumpResult::Feasible { .. } => FeasibilityJumpResult::NoPoint,
            result => result,
        }
    }

    pub fn finish_analytic_center(
        &mut self, remaining_time: f64, interrupt: Option<HighsCallbackFunctionType>,
    ) -> Option<AnalyticCenter> {
        let center = self.analytic_center.take()?.finish(remaining_time, interrupt);
        center.apply_fixings(
            self.model,
            &mut self.domain,
            &self.cliques,
            Some(&self.implications),
            self.presolve,
        );
        Some(center)
    }

    /// Use the root's first LP point and the synchronized IPX centre.
    pub fn central_rounding(
        &self, centre: &AnalyticCenter, options: &HighsOptions, remaining_time: impl Fn() -> f64,
    ) -> Result<RoundingResult, HighsStatus> {
        self.central_rounding_with_report(centre, options, remaining_time, &mut |_, _, _| {})
    }

    fn central_rounding_with_report(
        &self, centre: &AnalyticCenter, options: &HighsOptions, remaining_time: impl Fn() -> f64,
        report: &mut RoundingConflictReport<'_>,
    ) -> Result<RoundingResult, HighsStatus> {
        let Some(rounding) = &self.randomized_rounding else {
            return Ok(RoundingResult { outcome: RoundingOutcome::NoPoint, simplex_iterations: 0 });
        };
        rounding.line_search(
            self.model, &self.model_indices, &self.domain, &self.cliques, &self.implications,
            &self.first_lp_point, &centre.values, options, remaining_time, report,
        )
    }

    pub(crate) fn check_reduced_point(&self, point: &[f64]) -> bool {
        self.model_indices.check_solution(point, self.domain.feasibility_tolerance())
    }

    /// Validate numeric violation and add a generated row to the serial pool.
    pub fn accept_cut(&mut self, columns: Vec<HighsInt>, values: Vec<f64>, rhs: f64, epsilon: f64) -> Option<HighsInt> {
        self.finish_cut(columns, values, rhs, epsilon, false, false)
    }

    fn finish_cut(&mut self, columns: Vec<HighsInt>, values: Vec<f64>, rhs: f64,
        epsilon: f64, integral: bool, extract_cliques: bool,
    ) -> Option<HighsInt> {
        let point = self.lp.solver().get_solution();
        if !point.value_valid {
            return None;
        }
        let mut cut = super::highs_cut_generation::finalize_cut(columns, values, rhs, &point.col_value, &self.domain, epsilon, integral)?;
        let id = self.cuts.add_cut(self.model.num_row_, self.model.num_nz(), &mut cut.columns, &mut cut.values,
            cut.rhs, cut.integral, true, false)?;
        if extract_cliques {
            self.cliques.extract_cut_cliques(
                &mut self.domain, &mut self.implications, &cut.columns, &cut.values, cut.rhs, epsilon,
                self.initial_clique_entries, self.model.num_nz(),
            );
        }
        Some(id)
    }

    pub fn separate_aggregate(
        &mut self, columns: Vec<HighsInt>, values: Vec<f64>, rhs: f64, epsilon: f64,
    ) -> Option<HighsInt> {
        use super::highs_cut_generation::generate_cut;
        let mut transformed = HighsTransformedLp::from_simple_bounds(
            &self.lp, &self.domain, &self.cuts, &self.implications, epsilon,
        )?;
        let seed = (self.random_seed as u64).wrapping_add(self.lp.simplex_iterations).wrapping_add(self.cuts.len() as u64);
        let mut rng = HighsRandom::new(seed as _);
        let cut = generate_cut(
            &mut transformed, columns, values, rhs, self.model.num_col_, &mut rng,
            self.domain.feasibility_tolerance(), epsilon, false,
        )?;
        self.finish_cut(cut.columns, cut.values, cut.rhs, epsilon, cut.integral, true)
    }

    pub fn separate_tableau(&mut self, queue: &HighsNodeQueue, nonheuristic_pivots: u64) -> usize {
        use super::highs_cut_generation::finalize_cut;
        let Some(transformed) = HighsTransformedLp::from_variable_bounds(
            &self.lp, &self.domain, &self.cuts, &self.implications, queue, self.epsilon,
        ) else {
            return 0;
        };
        self.tableau.separate(
            &mut self.lp, &self.model_indices, &mut self.domain, &mut self.cuts, transformed,
            self.random_seed, self.pool_soft_limit, nonheuristic_pivots, self.epsilon,
            |cut, lp, domain, cuts| {
                let point = &lp.solver().get_solution().col_value;
                let Some(mut cut) = finalize_cut(cut.columns, cut.values, cut.rhs, point, domain, self.epsilon, cut.integral)
                else { return };
                if cuts.add_cut(self.model.num_row_, self.model.num_nz(), &mut cut.columns, &mut cut.values,
                    cut.rhs, cut.integral, true, false).is_some()
                {
                    self.cliques.extract_cut_cliques(domain, &mut self.implications, &cut.columns, &cut.values,
                        cut.rhs, self.epsilon, self.initial_clique_entries, self.model.num_nz());
                }
            },
        )
    }

    pub fn separate_network_paths(&mut self, queue: &HighsNodeQueue) -> usize {
        use super::highs_cut_generation::{finalize_cut, generate_cut, Cut};

        let point = self.lp.solver().get_solution();
        if !point.value_valid || !point.dual_valid || self.domain.infeasible() {
            return 0;
        }
        let Some(mut transformed) = HighsTransformedLp::from_variable_bounds(
            &self.lp, &self.domain, &self.cuts, &self.implications, queue, self.epsilon,
        ) else {
            return 0;
        };
        let epsilon = self.epsilon;
        let tolerance = self.domain.feasibility_tolerance();
        let arcs = PathArcs::new(&self.lp, self.model, &transformed, tolerance);
        let mut aggregator = HighsLpAggregator::new(&self.lp);
        let initial_cuts = self.cuts.len();
        let seed = (self.random_seed as u64)
            .wrapping_add(self.lp.simplex_iterations)
            .wrapping_add(initial_cuts as u64);
        let mut cut_random = HighsRandom::new(seed as _);
        arcs.separate(&mut aggregator, &mut transformed, &mut self.path_random, &mut self.domain, epsilon,
            |domain, transformed, (columns, values), mixing_rhs| {
                if domain.infeasible() {
                    return false;
                }
                let cut = if let Some(rhs) = mixing_rhs {
                    Cut { columns, values, rhs, integral: false }
                } else {
                    let Some(cut) = generate_cut(transformed, columns, values, 0.0, self.model.num_col_,
                        &mut cut_random, tolerance, epsilon, false) else { return false };
                    cut
                };
                let Some(mut cut) = finalize_cut(cut.columns, cut.values, cut.rhs, &point.col_value,
                    domain, epsilon, cut.integral) else { return false };
                if self.cuts.add_cut(self.model.num_row_, self.model.num_nz(), &mut cut.columns,
                    &mut cut.values, cut.rhs, cut.integral, true, false).is_none()
                {
                    return false;
                }
                self.cliques.extract_cut_cliques(domain, &mut self.implications, &cut.columns,
                    &cut.values, cut.rhs, epsilon, self.initial_clique_entries, self.model.num_nz());
                true
            },
        );
        (self.cuts.len() - initial_cuts) as usize
    }

    pub fn separate_modk(&mut self, queue: &HighsNodeQueue) -> usize {
        use super::highs_cut_generation::generate_cut;

        let Some(mut transformed) = HighsTransformedLp::from_variable_bounds(
            &self.lp, &self.domain, &self.cuts, &self.implications, queue, self.epsilon,
        ) else {
            return 0;
        };
        let tolerance = self.domain.feasibility_tolerance();
        let Some(system) = ModkSystem::from_relaxation(
            &self.lp, self.model, &mut transformed, tolerance, self.epsilon,
        ) else {
            return 0;
        };
        let initial_cuts = self.cuts.len();
        let seed = (self.random_seed as u64)
            .wrapping_add(self.lp.simplex_iterations)
            .wrapping_add(initial_cuts as u64);
        let mut rng = HighsRandom::new(seed as _);
        let mut aggregator = HighsLpAggregator::new(&self.lp);
        system.separate(|terms, negate| {
            if self.domain.infeasible() {
                return false;
            }
            aggregator.clear();
            for &(row, weight) in terms {
                aggregator.add_row(row, weight);
            }
            let (lower, upper) = self.domain.bounds();
            let (columns, values) = aggregator.aggregation(lower, upper, self.epsilon, negate);
            let Some(cut) = generate_cut(
                &mut transformed, columns, values, 0.0, self.model.num_col_, &mut rng,
                tolerance, self.epsilon, true,
            ) else {
                return false;
            };
            self.finish_cut(cut.columns, cut.values, cut.rhs, self.epsilon, cut.integral, true)
                .is_some()
        });
        (self.cuts.len() - initial_cuts) as usize
    }

    pub fn separate_cached_implications(&mut self) -> usize {
        let point = self.lp.solver().get_solution();
        if !point.value_valid {
            return 0;
        }
        self.implications.separate_cached_bounds(
            &self.lp.fractional, &point.col_value, &self.domain, &mut self.cuts,
            self.model.num_row_, self.model.num_nz(),
        )
    }

    pub fn separate_machine_schedule(&mut self) -> usize {
        let point = self.lp.solver().get_solution();
        if self.tried_machine_separator || !point.value_valid || self.domain.infeasible() {
            return 0;
        }
        self.tried_machine_separator = true;
        let initial_cuts = self.cuts.len();
        let cuts = separate_schedule(self.model, &mut self.domain, &mut self.cliques, &self.implications, &point.col_value);
        for mut cut in cuts {
            if self.cuts.add_cut(self.model.num_row_, self.model.num_nz(), &mut cut.columns, &mut cut.values,
                cut.rhs, false, true, false).is_some()
            {
                self.cliques.extract_cut_cliques(&mut self.domain, &mut self.implications, &cut.columns,
                    &cut.values, cut.rhs, self.epsilon, self.initial_clique_entries, self.model.num_nz());
            }
        }
        (self.cuts.len() - initial_cuts) as usize
    }

    /// The serial implication stage first probes eligible fractional binaries.
    /// Its caller follows with propagation and a resolve for global bound changes.
    pub fn separate_implications(&mut self) -> usize {
        if !self.lp.solver().get_solution().value_valid || self.domain.infeasible() {
            return 0;
        }
        if !self.cliques.is_full() {
            let saved_queries = self.cliques.neighbourhood_queries();
            let previous_entries = self.cliques.num_entries();
            let nonzeros = self.model.num_nz();
            for &(col, _) in &self.lp.fractional {
                self.implications.probe(
                    col, &mut self.domain, &mut self.cliques, &mut self.pseudocost, nonzeros, false,
                );
                if self.domain.infeasible() {
                    return 0;
                }
                if self.cliques.is_full() {
                    break;
                }
            }
            self.next_clique_cleanup -= (self.cliques.num_entries() - previous_entries).max(0);
            if self.next_clique_cleanup < 0 {
                self.cliques.merge_cliques(&mut self.domain, &self.implications, nonzeros);
                self.next_clique_cleanup = self.initial_clique_entries.min(self.cliques.num_entries());
            }
            self.cliques.restore_neighbourhood_queries(saved_queries);
        }
        self.separate_cached_implications()
    }

    pub fn separate_cliques(&mut self, total_lp_iterations: u64) -> usize {
        let point = self.lp.solver().get_solution();
        if !point.value_valid || self.domain.infeasible() {
            return 0;
        }
        self.cliques.separate_cliques(
            self.model, self.model_indices.integral_columns(), &point.col_value,
            &self.domain, &mut self.cuts, total_lp_iterations,
        )
    }

    pub fn record_root_reduced_costs(&mut self) {
        if !self.lp.status.dual_feasible() || !self.lp.solver().get_solution().dual_valid {
            return;
        }
        let columns = self.model_indices.integral_columns();
        self.lp.compute_root_degenerate_duals(columns, self.domain.feasibility_tolerance(), self.epsilon);
        self.reduced_cost_fixing.record(
            columns, &self.domain, &self.lp.solver().get_solution().col_dual, self.lp.objective, self.lower_bound,
        );
    }

    pub fn lurking_bounds(&self) -> Vec<(f64, HighsDomainChange)> {
        self.reduced_cost_fixing.lurking_bounds(self.model_indices.integral_columns(), &self.domain)
    }

    pub fn propagate_root_reduced_costs(&mut self, upper_limit: f64) {
        self.reduced_cost_fixing.propagate(
            self.model_indices.integral_columns(), &mut self.domain, &self.cliques, &self.implications,
            self.lower_bound, upper_limit,
        );
    }

    /// Run the implemented separators in the reference's serial root order.
    pub fn separate_root_round(
        &mut self, queue: &HighsNodeQueue, nonheuristic_pivots: u64,
        remaining_time: impl Fn() -> f64, iteration_limit: HighsInt,
        upper_limit: f64, mut try_incumbent: impl FnMut(&[f64], f64),
    ) -> Result<usize, LpStatus> {
        let inference = self.separate_root_inference(
            nonheuristic_pivots, &remaining_time, iteration_limit, upper_limit, &mut try_incumbent,
        )?;
        self.separate_tableau(queue, nonheuristic_pivots);
        if !self.domain.infeasible() {
            self.separate_network_paths(queue);
        }
        if !self.domain.infeasible() {
            self.separate_modk(queue);
        }
        if !self.domain.infeasible() {
            self.separate_machine_schedule();
        }
        let separated_bounds = self.resolve_separation_domain(
            &remaining_time, iteration_limit, upper_limit, &mut try_incumbent,
        )?;
        let selected = self.resolve_pool_cuts(
            remaining_time, upper_limit, try_incumbent,
        ).map_err(|_| LpStatus::Error)?;
        if selected > 0 && self.lp.status.dual_feasible() {
            self.record_root_reduced_costs();
            if upper_limit.is_finite() {
                self.propagate_root_reduced_costs(upper_limit);
            }
        }
        Ok(inference + separated_bounds + selected)
    }

    /// Snapshot the relaxation and work limits of the main serial root loop.
    pub fn root_separation_state(&self, subproblem: bool, restarts: HighsInt) -> RootSeparationState {
        let (lower, upper) = self.domain.bounds();
        let max_tree_size: f64 = self.model.integrality_.iter().enumerate().filter_map(|(col, &kind)| {
            (kind == HighsVarType::Integer && lower[col] < upper[col]).then(|| {
                (1.0 + self.model.col_upper_[col] - self.model.col_lower_[col]).min(1024.0).log2().ceil()
            })
        }).sum();
        let mut maximum_rounds = if subproblem { 5 } else { K_HIGHS_I_INF };
        if restarts == 0 {
            maximum_rounds = maximum_rounds.min((2.0 * max_tree_size.sqrt()) as HighsInt);
        }
        let first_point = self.lp.solver().get_solution().col_value.clone();
        RootSeparationState {
            average_direction: vec![0.0; first_point.len()],
            first_point,
            first_objective: self.lp.objective,
            last_objective: self.lp.objective,
            progress: 0.0,
            stalled: 0,
            maximum_rounds,
            rounds: 0,
            lp_iterations: 0,
        }
    }

    /// Separate and re-optimize the same root relaxation while it is making
    /// progress. A caller can pause at a round boundary for scheduled tasks.
    pub fn continue_root_separation(
        &mut self, state: &mut RootSeparationState, queue: &HighsNodeQueue,
        remaining_time: impl Fn() -> f64, upper_limit: f64, at_round: HighsInt,
        mut try_incumbent: impl FnMut(&[f64], f64),
    ) -> Result<(), LpStatus> {
        while self.lp.status.has_point() && !self.lp.fractional.is_empty()
            && state.stalled < 3 && state.rounds < state.maximum_rounds && state.rounds < at_round
            && remaining_time() > 0.0
        {
            let changes = self.separate_root_step(state, queue, &remaining_time, upper_limit, &mut try_incumbent)?;
            state.observe(self.lp.objective, &self.lp.solver().get_solution().col_value, self.domain.feasibility_tolerance());
            if changes == 0 {
                // A subsequent call must respect the same terminal round.
                state.maximum_rounds = state.rounds;
                break;
            }
        }
        Ok(())
    }

    fn separate_root_step(
        &mut self, state: &mut RootSeparationState, queue: &HighsNodeQueue,
        remaining_time: impl Fn() -> f64, upper_limit: f64, mut try_incumbent: impl FnMut(&[f64], f64),
    ) -> Result<usize, LpStatus> {
        self.model_indices.remove_fixed_indices(&self.domain);
        let before = self.lp.simplex_iterations;
        let iteration_limit = ((10.0 * self.lp.average_iterations) as HighsInt).max(10000);
        state.rounds += 1;
        let result = self.separate_root_round(
            queue, before, &remaining_time, iteration_limit, upper_limit, &mut try_incumbent,
        );
        state.lp_iterations += self.lp.simplex_iterations - before;
        let changes = result?;
        self.resolve_separation_domain(&remaining_time, iteration_limit, upper_limit, &mut try_incumbent)?;
        if self.lp.status.dual_feasible() {
            self.lower_bound = self.lower_bound.max(self.lp.objective);
        }
        Ok(changes)
    }

    /// Run the serial implication and clique stages before tableau separation.
    /// The count includes bound changes that required reoptimization.
    pub fn separate_root_inference(
        &mut self, total_lp_iterations: u64, remaining_time: impl Fn() -> f64,
        iteration_limit: HighsInt, upper_limit: f64, mut try_incumbent: impl FnMut(&[f64], f64),
    ) -> Result<usize, LpStatus> {
        self.separate_implications();
        let implications = self.resolve_separation_domain(
            &remaining_time, iteration_limit, upper_limit, &mut try_incumbent,
        )?;
        self.separate_cliques(total_lp_iterations);
        let cliques = self.resolve_separation_domain(
            remaining_time, iteration_limit, upper_limit, try_incumbent,
        )?;
        Ok(implications + cliques)
    }

    fn resolve_separation_domain(
        &mut self, remaining_time: impl Fn() -> f64, iteration_limit: HighsInt,
        upper_limit: f64, mut try_incumbent: impl FnMut(&[f64], f64),
    ) -> Result<usize, LpStatus> {
        propagate_inference(
            &mut self.domain, None, &self.cuts, Some(&mut self.cut_propagation),
            &self.cliques, Some(&self.implications),
        );
        if !self.domain.infeasible() {
            self.cliques.cleanup_fixed(&mut self.domain, Some(&self.implications));
        }
        if self.domain.infeasible() {
            self.domain.clear_changed_cols(0);
            self.lp.status = LpStatus::Infeasible;
            return Err(self.lp.status);
        }
        let changed = self.domain.changed_cols().len();
        while !self.domain.changed_cols().is_empty() {
            let status = self.lp.resolve(
                &self.model_indices, &mut self.domain, &self.cliques, Some(&self.implications),
                &remaining_time, iteration_limit, upper_limit, &mut try_incumbent,
            );
            if !status.has_point() {
                return Err(status);
            }
            if status.dual_feasible() {
                self.record_root_reduced_costs();
                if upper_limit.is_finite() {
                    self.propagate_root_reduced_costs(upper_limit);
                }
            }
        }
        Ok(changed)
    }

    /// Apply the serial cut pool's selected rows to the same root relaxation.
    pub fn resolve_pool_cuts(
        &mut self, remaining_time: impl Fn() -> f64, upper_limit: f64,
        try_incumbent: impl FnMut(&[f64], f64),
    ) -> Result<usize, HighsStatus> {
        let tolerance = self.domain.feasibility_tolerance();
        let selected = self.lp.install_pool_cuts(&mut self.cuts, &self.domain)?;
        if selected == 0 {
            return Ok(0);
        }
        let status = self.lp.resolve(
            &self.model_indices, &mut self.domain, &self.cliques, Some(&self.implications),
            remaining_time, K_HIGHS_I_INF, upper_limit, try_incumbent,
        );
        if status.dual_feasible() {
            self.lower_bound = self.lower_bound.max(self.lp.objective);
        }
        if self.lp.age_active_cuts(&mut self.cuts, tolerance, true) == HighsStatus::Error {
            return Err(HighsStatus::Error);
        }
        Ok(selected)
    }
}
