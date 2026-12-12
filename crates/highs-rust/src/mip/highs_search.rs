//! Serial node path transitions from HighsSearch.cpp (MIT).

use super::highs_clique_table::HighsCliqueTable;
use super::highs_conflict_pool::HighsConflictPool;
use super::highs_cut_generation::finalize_cut;
use super::highs_cut_pool::HighsCutPool;
use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use super::highs_implications::HighsImplications;
use super::highs_lp_relaxation::{BranchingIterate, DualProof, HighsLpRelaxation, LpResolveModel, LpStatus};
use super::highs_node_queue::{HighsNodeQueue, OpenNode};
use super::highs_objective_function::HighsObjectiveFunction;
use super::highs_pseudocost::HighsPseudocost;
use super::highs_redcost_fixing::{RootReducedCostFixing, propagate_node_reduced_costs};
use super::highs_tableau_separator::HighsTableauSeparator;
use super::highs_transformed_lp::HighsTransformedLp;
use crate::cxx::math::ldexp;
use crate::lp_data::hconst::{HighsModelStatus, K_HIGHS_I_INF};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsBasis;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum NodeResult {
    BoundExceeding = 0,
    DomainInfeasible = 1,
    LpInfeasible = 2,
    Branched = 3,
    SubOptimal = 4,
    Open = 5,
}

#[derive(Clone, Copy)]
pub struct NodeLimits {
    pub lp: f64,
    pub cutoff: f64,
    pub optimality: f64,
    pub heuristic: bool,
}

#[derive(Clone, Copy)]
pub struct SerialNodePropagation<'a, 'model> {
    pub global: &'a BoundHistory<'model>,
    pub objective: &'a HighsObjectiveFunction,
    pub epsilon: f64,
}

pub(super) struct SerialNodeSeparation<'state, 'model> {
    pub tableau: &'state mut HighsTableauSeparator,
    pub domain: BoundHistory<'model>,
    pub model: &'model HighsLp,
    pub root_objective: f64,
    pub random_seed: HighsInt,
    pub pool_soft_limit: HighsInt,
}

impl SerialNodeSeparation<'_, '_> {
    fn separate(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        implications: &HighsImplications, cuts: &mut HighsCutPool,
        queue: &HighsNodeQueue, epsilon: f64,
    ) {
        let Some(transformed) = HighsTransformedLp::from_variable_bounds(
            lp, &self.domain, cuts, implications, queue, epsilon,
        ) else {
            return;
        };
        self.tableau.separate(
            lp, model, &mut self.domain, cuts, transformed, self.random_seed,
            self.pool_soft_limit, lp.simplex_iterations, epsilon,
            |cut, lp, domain, cuts| {
                let point = &lp.solver().get_solution().col_value;
                if let Some(mut cut) = finalize_cut(cut.columns, cut.values, cut.rhs, point, domain, epsilon, cut.integral) {
                    // Only global bounds and global LP rows enter generation.
                    // The cut therefore remains valid after leaving this node.
                    cuts.add_cut(self.model.num_row_, self.model.num_nz(), &mut cut.columns,
                        &mut cut.values, cut.rhs, cut.integral, true, false);
                }
            },
        );
    }
}

#[derive(Default)]
pub(super) struct CutPropagationWork {
    seen_insertions: u64,
    rows: Vec<HighsInt>,
}

pub(super) fn propagate_inference(
    domain: &mut BoundHistory<'_>, mut conflicts: Option<&mut HighsConflictPool>,
    cuts: &HighsCutPool, mut cut_work: Option<&mut CutPropagationWork>,
    cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
) {
    while !domain.infeasible() {
        let before = domain.changes().len();
        if let Some(pool) = conflicts.as_deref_mut() {
            domain.propagate_serial_conflicts(pool, 1, cliques, implications);
        }
        if domain.infeasible() {
            break;
        }
        domain.propagate_model_rows(cliques, implications);
        if domain.infeasible() {
            break;
        }
        if let Some(work) = cut_work.as_deref_mut() {
            cuts.rows_to_propagate(&mut work.seen_insertions, domain.changed_cols().iter().copied(), &mut work.rows);
            domain.propagate_cut_rows(cuts, &work.rows, cliques, implications);
        }
        if domain.changes().len() == before {
            break;
        }
    }
}

fn learn_linear_conflict(
    domain: &mut BoundHistory<'_>, propagation: SerialNodePropagation<'_, '_>, proof: &DualProof,
    queue: &HighsNodeQueue, pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost,
    num_integral: usize,
) {
    let Some(frontier) = domain.explain_dual_conflict(propagation.global, proof, queue, propagation.epsilon) else {
        return;
    };
    record_conflict(domain, frontier, pool, pseudocost, num_integral);
}

fn record_conflict(
    domain: &mut BoundHistory<'_>, mut frontier: Vec<(HighsInt, HighsDomainChange)>,
    pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost, num_integral: usize,
) {
    domain.resolve_clique_conflict(&mut frontier);
    if frontier.is_empty() {
        return;
    }
    pseudocost.increase_conflict_weight();
    for &(_, literal) in &frontier {
        pseudocost.increase_conflict_score(literal.column as usize, literal.boundtype == HighsBoundType::Lower);
    }
    if 10 * frontier.len() > 1000 + 3 * num_integral {
        return;
    }
    let mut event = None;
    pool.add_conflict_cut(domain, &frontier, |_, added| event = Some(added));
    if let Some(event) = event {
        domain.notify_serial_conflict(pool, event);
    }
}

fn learn_reduced_cost_conflicts(
    domain: &mut BoundHistory<'_>, propagation: SerialNodePropagation<'_, '_>,
    proof: &DualProof, changes: &[HighsDomainChange], queue: &HighsNodeQueue,
    pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost, num_integral: usize,
) {
    let changed = domain.changed_cols().len();
    for &change in changes {
        let opposite = domain.flip(change);
        let column = change.column as usize;
        let (lower, upper) = domain.bounds();
        if lower[column] == upper[column] {
            continue;
        }
        domain.change_bound(opposite, Reason::branching());
        // The proof must justify the bound under the opposite branch.
        // The temporary branch is reverted before processing the next bound.
        learn_linear_conflict(domain, propagation, proof, queue, pool, pseudocost, num_integral);
        domain.backtrack();
        domain.clear_changed_cols(changed);
    }
}

#[cfg(test)]
mod reduced_cost_conflict_tests {
    use super::*;
    use crate::lp_data::hconst::HighsVarType;
    use crate::lp_data::highs_lp::HighsLp;

    #[test]
    fn reduced_cost_conflict_propagates_only_while_its_premise_holds() {
        let mut model = HighsLp::new();
        model.num_col_ = 2;
        model.col_lower_ = vec![0.0; 2];
        model.col_upper_ = vec![1.0; 2];
        model.col_cost_ = vec![4.0, 2.0];
        model.integrality_ = vec![HighsVarType::Integer; 2];
        let global = BoundHistory::new(model.col_lower_.clone(), model.col_upper_.clone(), &model.integrality_, 1e-6);
        let mut domain = BoundHistory::from_global_domain(&global);
        let objective = HighsObjectiveFunction::new(&model);
        let propagation = SerialNodePropagation { global: &global, objective: &objective, epsilon: 1e-9 };
        let proof = DualProof { columns: vec![0, 1], values: vec![4.0, 2.0], rhs: 5.0 };
        let queue = HighsNodeQueue::new(2);
        let mut pool = HighsConflictPool::new(10, 100);
        let mut pseudocost = HighsPseudocost::new(2, 1);
        let cliques = HighsCliqueTable::new(2);

        domain.change_bound(HighsDomainChange { column: 0, boundtype: HighsBoundType::Lower, boundval: 1.0 }, Reason::branching());
        learn_reduced_cost_conflicts(&mut domain, propagation, &proof,
            &[HighsDomainChange { column: 1, boundtype: HighsBoundType::Upper, boundval: 0.0 }],
            &queue, &mut pool, &mut pseudocost, 2);
        assert_eq!(domain.bounds().1, &[1.0, 1.0]);
        assert_eq!(pool.num_conflicts(), 1);
        assert!(domain.propagate_serial_conflicts(&mut pool, 1, &cliques, None));
        assert_eq!(domain.bounds().1, &[1.0, 0.0]);
        domain.backtrack();
        assert!(!domain.propagate_serial_conflicts(&mut pool, 1, &cliques, None));
        assert_eq!(domain.bounds().1, &[1.0, 1.0]);
    }

    #[test]
    fn fallback_split_partitions_each_integer_interval() {
        assert_eq!(fallback_split(0.0, 1.0), Some(0.5));
        assert_eq!(fallback_split(-4.0, -2.0), Some(-2.5));
        assert_eq!(fallback_split(2.0, f64::INFINITY), Some(2.5));
        assert_eq!(fallback_split(f64::NEG_INFINITY, -2.0), Some(-2.5));
        assert_eq!(fallback_split(4.0, 4.0), None);
        assert_eq!(fallback_split(1e20, 2e20), None);
    }
}

pub struct StrongBranchSample {
    pub status: LpStatus,
    pub objective: f64,
    pub point: Vec<f64>,
    pub inferences: HighsInt,
    pub simplex_iterations: u64,
}

#[derive(Clone, Copy)]
struct TrialDirection {
    score: f64,
    bound: f64,
    reliable: bool,
}

impl TrialDirection {
    fn new(bound: f64) -> Self {
        Self { score: f64::INFINITY, bound, reliable: false }
    }
}

struct TrialCandidate {
    column: HighsInt,
    value: f64,
    directions: [TrialDirection; 2],
}

impl TrialCandidate {
    fn change(&self, up: bool) -> HighsDomainChange {
        branch_bound(self.column, self.value, up)
    }
}

fn branch_bound(column: HighsInt, value: f64, up: bool) -> HighsDomainChange {
    if up {
        HighsDomainChange { column, boundtype: HighsBoundType::Lower, boundval: value.ceil() }
    } else {
        HighsDomainChange { column, boundtype: HighsBoundType::Upper, boundval: value.floor() }
    }
}

fn fallback_split(lower: f64, upper: f64) -> Option<f64> {
    let value = match (lower.is_finite(), upper.is_finite()) {
        (true, true) => (0.5 * lower + 0.5 * upper + 0.25).floor() + 0.5,
        (true, false) => lower.ceil() + 0.5,
        (false, true) => upper.floor() - 0.5,
        (false, false) => 0.5,
    };
    let (down, up) = (value.floor(), value.ceil());
    (down >= lower && up <= upper && up - down == 1.0).then_some(value)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SerialSearchStop {
    Exhausted,
    NodeLimit,
    LeafLimit,
    StallLimit,
    TimeLimit,
    NeedsBranching,
}

pub struct SerialSearchReport {
    pub stop: SerialSearchStop,
    pub nodes: i64,
    pub leaves: i64,
    pub lower_bound: f64,
    pub strong_branch_pivots: u64,
}

pub struct NodeData {
    pub lower_bound: f64,
    pub estimate: f64,
    pub lp_objective: f64,
    pub other_child_bound: f64,
    pub basis: Option<Rc<HighsBasis>>,
    pub branching_point: f64,
    pub branching: HighsDomainChange,
    pub change_position: usize,
    pub skipped_depth: u8,
    pub open_subtrees: u8,
}

impl NodeData {
    fn new(lower_bound: f64, estimate: f64, basis: Option<Rc<HighsBasis>>, change_position: usize) -> Self {
        Self {
            lower_bound,
            estimate,
            lp_objective: f64::NEG_INFINITY,
            other_child_bound: lower_bound,
            basis,
            branching_point: 0.0,
            branching: HighsDomainChange {
                column: -1,
                boundtype: HighsBoundType::Lower,
                boundval: 0.0,
            },
            change_position,
            skipped_depth: 0,
            open_subtrees: 2,
        }
    }

    fn flip_branching_decision(&mut self) {
        let fallback = self.branching.boundval == self.branching_point;
        match self.branching.boundtype {
            HighsBoundType::Lower => {
                self.branching.boundtype = HighsBoundType::Upper;
                self.branching.boundval = (self.branching.boundval - 0.5).floor();
            }
            HighsBoundType::Upper => {
                self.branching.boundtype = HighsBoundType::Lower;
                self.branching.boundval = (self.branching.boundval + 0.5).ceil();
            }
        }
        if fallback {
            self.branching_point = self.branching.boundval;
        }
    }
}

/// Mutable path of the serial search, with a reversible local domain and
/// the relaxation's saved basis. Branching policy lives above this state.
pub struct SearchPath<'a> {
    pub domain: BoundHistory<'a>,
    pub nodes: Vec<NodeData>,
    pub tree_weight: HighsCDouble,
    pub depth_offset: HighsInt,
    pub count_tree_weight: bool,
    subroot_point: Vec<f64>,
    reliable_directions: HighsHashTable<HighsInt, u8>,
    conflicts: Option<HighsConflictPool>,
    cut_propagation: CutPropagationWork,
    root_fixing: Option<(RootReducedCostFixing, f64)>,
}

impl<'a> SearchPath<'a> {
    pub fn new(global: &BoundHistory<'a>) -> Self {
        Self {
            domain: BoundHistory::from_global_domain(global),
            nodes: Vec::new(),
            tree_weight: HighsCDouble::default(),
            depth_offset: 0,
            count_tree_weight: true,
            subroot_point: Vec::new(),
            reliable_directions: HighsHashTable::default(),
            conflicts: None,
            cut_propagation: CutPropagationWork::default(),
            root_fixing: None,
        }
    }

    pub(super) fn use_root_fixing(&mut self, fixing: RootReducedCostFixing, cutoff: f64) {
        self.root_fixing = Some((fixing, cutoff));
    }

    pub fn enable_conflict_learning(&mut self, age_limit: HighsInt, soft_limit: HighsInt) {
        self.use_conflict_pool(HighsConflictPool::new(age_limit, soft_limit));
    }

    pub(super) fn use_conflict_pool(&mut self, pool: HighsConflictPool) {
        debug_assert!(self.conflicts.is_none());
        self.conflicts = Some(pool);
    }

    pub fn install(
        &mut self, node: &OpenNode, cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>, symmetry: bool,
    ) {
        self.domain.install_stack(&node.changes, &node.branchings, symmetry, cliques, implications);
        self.nodes.clear();
        self.subroot_point.clear();
        self.reliable_directions.clear();
        self.nodes.push(NodeData::new(node.lower_bound, node.estimate, None, self.domain.changes().len()));
        self.depth_offset = node.depth - 1;
    }

    pub fn depth(&self) -> HighsInt {
        self.depth_offset + self.nodes.len() as HighsInt
    }

    /// Consume the prepared serial frontier using the current basis and
    /// reliable branching observations. Keep all remaining nodes on a stop.
    pub fn run_serial_frontier(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>, cuts: &mut HighsCutPool,
        queue: &mut HighsNodeQueue, pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64, max_nodes: i64, max_leaves: i64, limits: &mut NodeLimits,
        root_point: &[f64], epsilon: f64, propagation: Option<SerialNodePropagation<'_, 'a>>,
        propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
        try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<SerialSearchReport, HighsStatus> {
        self.run_serial_frontier_with_heuristics(lp, model, cliques, implications, cuts, queue, pseudocost,
            remaining_time, max_nodes, max_leaves, None, None, limits, root_point, epsilon, propagation,
            propagate_orbits, |_, _| false, try_incumbent)
    }

    pub(super) fn run_serial_frontier_with_heuristics(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>, cuts: &mut HighsCutPool,
        queue: &mut HighsNodeQueue, pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64, max_nodes: i64, max_leaves: i64, max_stalled: Option<i64>,
        mut node_separation: Option<SerialNodeSeparation<'_, '_>>, limits: &mut NodeLimits,
        root_point: &[f64], epsilon: f64, propagation: Option<SerialNodePropagation<'_, 'a>>,
        mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
        mut run_heuristic: impl FnMut(&HighsLpRelaxation, &mut NodeLimits) -> bool,
        mut try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<SerialSearchReport, HighsStatus> {
        #[cfg(feature = "structure-trace")]
        use crate::study_trace::{mip_event, Event};
        debug_assert!(self.nodes.is_empty());
        let mut nodes = 0;
        #[cfg(feature = "structure-trace")]
        let mut first_branch = true;
        let mut leaves = 0;
        let mut popped = 0;
        let mut last_by_bound = 0;
        let mut root = true;
        let mut deferred = Vec::new();
        let mut stop_search = None;
        let mut strong_branch_pivots = 0_u64;
        let mut stalled = 0;
        let limit = |nodes, leaves| {
            if nodes >= max_nodes {
                Some(SerialSearchStop::NodeLimit)
            } else if leaves >= max_leaves {
                Some(SerialSearchStop::LeafLimit)
            } else if remaining_time() <= 0.0 {
                Some(SerialSearchStop::TimeLimit)
            } else {
                None
            }
        };
        queue.optimality_limit = limits.optimality;
        queue.perform_bounding(limits.cutoff);
        while !queue.is_empty() {
            if let Some(stopped) = limit(nodes, leaves) {
                stop_search = Some(stopped);
                break;
            }
            let node = if root || popped - last_by_bound >= 10 {
                last_by_bound = popped;
                queue.pop_best_bound()
            } else {
                let best_bound = queue.best_lower_bound();
                let best_changes = queue.best_bound_change_count();
                let node = queue.pop_best();
                if node.as_ref().is_some_and(|(_, node)| {
                    node.lower_bound == best_bound && node.changes.len() as HighsInt == best_changes
                }) {
                    last_by_bound = popped;
                }
                node
            };
            let separate_at_subroot = !root && node_separation.is_some();
            popped += i64::from(!root);
            root = false;
            let Some((_, node)) = node else { break };
            stalled = if node.estimate >= limits.cutoff { stalled + 1 } else { 0 };
            self.install(&node, cliques, implications, false);
            let plunge_start = nodes;
            let mut consider_heuristic = true;
            let mut separate = separate_at_subroot;
            let mut previous_separation_objective: Option<f64> = None;
            'plunge: loop {
                nodes += 1;
                #[cfg(feature = "structure-trace")]
                if nodes % 100 == 0 {
                    #[cfg(feature = "structure-trace")]
                    mip_event(|| Event::Progress {
                        name: "node_progress", status: "Active",
                        rows: i64::from(lp.solver().get_lp().num_row_),
                        columns: i64::from(lp.solver().get_lp().num_col_),
                        pivots: lp.simplex_iterations, nodes: Some(nodes - 1),
                        bound: f64::NAN, objective: f64::NAN,
                    });
                }
                let result = loop {
                    let evaluated = self.evaluate_relaxation_with_propagation(
                        lp, model, cliques, implications, cuts, pseudocost, &remaining_time, *limits,
                        propagation, Some(queue),
                        |domain| propagate_orbits(domain, false), |point, objective, local_limits| {
                            try_incumbent(point, objective, local_limits);
                            *limits = *local_limits;
                        },
                    );
                    if remaining_time() <= 0.0 || *lp.solver().get_model_status() == HighsModelStatus::TimeLimit {
                        stop_search = Some(SerialSearchStop::TimeLimit);
                        break 'plunge;
                    }
                    let result = evaluated?;
                    if result != NodeResult::Open {
                        break result;
                    }
                    if let Some(stopped) = limit(nodes, leaves) {
                        stop_search = Some(stopped);
                        break 'plunge;
                    }
                    if separate {
                        separate = false;
                        if let (Some(separation), Some(implications)) = (&mut node_separation, implications) {
                            let tolerance = self.domain.feasibility_tolerance();
                            let gain = lp.objective - separation.root_objective;
                            let improving = previous_separation_objective.is_none_or(|previous| {
                                gain > 1.01 * (previous - separation.root_objective).max(tolerance)
                            });
                            if improving && lp.status == LpStatus::Optimal && !lp.fractional.is_empty()
                                && lp.objective < limits.optimality
                            {
                                separation.separate(lp, model, implications, cuts, queue, epsilon);
                                if lp.install_pool_cuts(cuts, &self.domain)? != 0 {
                                    previous_separation_objective = Some(lp.objective);
                                    separate = true;
                                    continue;
                                }
                            }
                        }
                    }
                    if consider_heuristic {
                        consider_heuristic = false;
                        if run_heuristic(lp, limits) {
                            continue;
                        }
                        if remaining_time() <= 0.0 {
                            stop_search = Some(SerialSearchStop::TimeLimit);
                            break 'plunge;
                        }
                    }
                    let trial_budget = (100_000 + lp.simplex_iterations.saturating_sub(strong_branch_pivots) / 2) / 4;
                    let configured = pseudocost.min_reliable();
                    if strong_branch_pivots > trial_budget {
                        pseudocost.set_min_reliable(0);
                    } else if configured > 0 && strong_branch_pivots > trial_budget / 2 {
                        let halfway = trial_budget / 2;
                        let fraction = (strong_branch_pivots - halfway) as f64 / (trial_budget - halfway) as f64;
                        let adjusted = (configured as f64 - fraction * (configured - 1) as f64) as HighsInt;
                        pseudocost.set_min_reliable(configured.min(adjusted));
                    }
                    let branch = self.branch_reliable(lp, queue, pseudocost, cliques, implications,
                        root_point, epsilon, limits.heuristic);
                    if let Some(branch) = branch {
                        pseudocost.set_min_reliable(configured);
                        break branch;
                    }
                    let result = self.branch_with_local_propagation(
                        lp, model, cliques, implications, cuts, queue, pseudocost, &remaining_time,
                        trial_budget.saturating_sub(strong_branch_pivots), limits, root_point, epsilon, propagation,
                        |domain| propagate_orbits(domain, false), &mut try_incumbent,
                    );
                    pseudocost.set_min_reliable(configured);
                    let result = result?;
                    strong_branch_pivots += result.1;
                    let forced_child = self.nodes.iter().rev().nth(1).is_some_and(|node| node.skipped_depth != 0);
                    if result.0 != NodeResult::Branched || !forced_child {
                        break result.0;
                    }
                };
                match result {
                    NodeResult::Open => {
                        stop_search = Some(SerialSearchStop::NeedsBranching);
                        break;
                    }
                    NodeResult::SubOptimal => break,
                    NodeResult::Branched => {
                        #[cfg(feature = "structure-trace")]
                        if first_branch {
                            first_branch = false;
                            #[cfg(feature = "structure-trace")]
                            mip_event(|| Event::Progress {
                                name: "first_branch", status: "Active",
                                rows: i64::from(lp.solver().get_lp().num_row_),
                                columns: i64::from(lp.solver().get_lp().num_col_),
                                pivots: lp.simplex_iterations, nodes: Some(nodes),
                                bound: f64::NAN, objective: f64::NAN,
                            });
                        }
                    }
                    _ => {
                        leaves += 1;
                        if let Some(stopped) = limit(nodes, leaves) {
                            stop_search = Some(stopped);
                            break;
                        }
                        if nodes - plunge_start >= 100 || !self.backtrack_plunge(
                            lp, model, cliques, implications, *limits, &mut deferred, &mut propagate_orbits,
                        ) {
                            break;
                        }
                        self.reliable_directions.clear();
                    }
                }
            }
            deferred.extend(self.stash_open_nodes(lp, model, cliques, implications, limits.cutoff, &mut propagate_orbits)?);
            queue.optimality_limit = limits.optimality;
            for (node, _) in deferred.drain(..) {
                queue.insert(node);
            }
            if let (Some((fixing, prior_cutoff)), Some(implications)) = (&mut self.root_fixing, implications) {
                if limits.cutoff < *prior_cutoff && self.domain.changes().is_empty() {
                    *prior_cutoff = limits.cutoff;
                    fixing.propagate(model.integral_columns(), &mut self.domain, cliques, implications,
                        queue.best_lower_bound(), limits.cutoff);
                    if self.domain.infeasible() {
                        queue.clear();
                    } else {
                        let tolerance = self.domain.feasibility_tolerance();
                        for &change in self.domain.changes() {
                            self.tree_weight += queue.prune_bound(change, tolerance);
                        }
                        // All open branches share these bounds because the
                        // checked incumbent gives a monotone improving limit.
                        self.domain.rebase_history();
                        if lp.flush_domain(&mut self.domain, true) == HighsStatus::Error {
                            return Err(HighsStatus::Error);
                        }
                    }
                }
            }
            queue.perform_bounding(limits.cutoff);
            if let Some(pool) = &mut self.conflicts {
                pool.perform_aging(false, |pool, event| self.domain.notify_serial_conflict(pool, event));
            }
            if stop_search.is_none() && !queue.is_empty() && max_stalled.is_some_and(|limit| stalled >= limit.max(1)) {
                stop_search = Some(SerialSearchStop::StallLimit);
            }
            if stop_search.is_some() {
                break;
            }
        }
        Ok(SerialSearchReport {
            stop: stop_search.unwrap_or(SerialSearchStop::Exhausted),
            nodes,
            leaves,
            lower_bound: queue.best_lower_bound(),
            strong_branch_pivots,
        })
    }

    pub fn open_child(
        &mut self, branch: HighsDomainChange, point: f64, cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
    ) {
        let parent = self.nodes.last_mut().expect("open node");
        debug_assert_eq!(parent.open_subtrees, 2);
        parent.open_subtrees = 1;
        parent.branching = branch;
        parent.branching_point = point;
        let position = self.domain.changes().len();
        self.domain.change_bound_with_implications(branch, Reason::branching(), cliques, implications);
        let child = NodeData::new(parent.lower_bound, parent.estimate, parent.basis.clone(), position);
        self.nodes.push(child);
    }

    pub fn stash(&self) -> OpenNode {
        let (changes, branchings) = self.domain.reduced_stack();
        let node = self.nodes.last().expect("open node");
        OpenNode {
            changes,
            branchings,
            lower_bound: node.lower_bound,
            estimate: node.estimate,
            depth: self.depth(),
        }
    }

    pub fn cutoff_node(&mut self) {
        self.nodes.last_mut().expect("open node").open_subtrees = 0;
    }

    /// Return unvisited branches in depth-first order and restore the LP to
    /// the global domain, keeping the highest compatible basis on the path.
    pub fn stash_open_nodes(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
        cutoff: f64, mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
    ) -> Result<Vec<(OpenNode, bool)>, HighsStatus> {
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }
        let basis = self.nodes.iter_mut().find_map(|node| node.basis.take());
        let mut open = Vec::new();
        if self.nodes.last().unwrap().open_subtrees == 0 {
            self.backtrack(lp, cliques, implications, cutoff, false, &mut propagate_orbits);
        }
        while let Some(node) = self.nodes.last() {
            let mut prune = node.lower_bound > cutoff;
            if !prune {
                let changed = self.domain.changed_cols().len();
                self.domain.propagate_model_rows(cliques, implications);
                self.domain.clear_changed_cols(changed);
                prune = self.domain.infeasible();
            }
            if prune {
                if self.count_tree_weight {
                    self.tree_weight += ldexp(1.0, 1 - self.depth() as i32);
                }
            } else {
                let mut node = self.stash();
                node.lower_bound = node.lower_bound.max(model.objective_lower_bound(&self.domain));
                open.push((node, self.count_tree_weight));
            }
            self.cutoff_node();
            self.backtrack(lp, cliques, implications, cutoff, false, &mut propagate_orbits);
        }
        if lp.flush_domain(&mut self.domain, false) == HighsStatus::Error {
            return Err(HighsStatus::Error);
        }
        if let Some(basis) = basis.filter(|basis| basis.row_status.len() == lp.rows().len()) {
            if lp.restore_basis(&basis) == HighsStatus::Error {
                return Err(HighsStatus::Error);
            }
        }
        Ok(open)
    }

    /// Continue a serial dive while branching decisions have reliable costs.
    pub fn dive_reliable(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
        cuts: &mut HighsCutPool, queue: &HighsNodeQueue, pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64, max_nodes: i64, limits: &mut NodeLimits,
        root_point: &[f64], epsilon: f64,
        mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>),
        mut try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<(NodeResult, i64), HighsStatus> {
        let mut nodes = 0;
        loop {
            nodes += 1;
            let status = self.evaluate_relaxation(
                lp, model, cliques, implications, cuts, pseudocost, &remaining_time, *limits,
                &mut propagate_orbits, |point, objective, local_limits| {
                    try_incumbent(point, objective, local_limits);
                    *limits = *local_limits;
                },
            )?;
            if status != NodeResult::Open || remaining_time() <= 0.0 {
                return Ok((status, nodes));
            }
            let Some(branch) = self.branch_reliable(lp, queue, pseudocost, cliques, implications,
                root_point, epsilon, limits.heuristic) else {
                return Ok((NodeResult::Open, nodes));
            };
            if nodes >= max_nodes {
                return Ok((branch, nodes));
            }
        }
    }

    /// Finish consecutive dives until the sibling path or the work budget is
    /// exhausted. An unresolved branching decision leaves the path installed.
    pub fn solve_depth_first_reliably(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
        cuts: &mut HighsCutPool, queue: &HighsNodeQueue, pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64, max_nodes: i64, max_backtracks: i64,
        limits: &mut NodeLimits, root_point: &[f64], epsilon: f64,
        mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
        mut try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<i64, HighsStatus> {
        let mut visited = 0;
        for _ in 0..max_backtracks {
            if self.nodes.is_empty() || remaining_time() <= 0.0 {
                break;
            }
            let (status, nodes) = self.dive_reliable(
                lp, model, cliques, implications, cuts, queue, pseudocost, &remaining_time,
                max_nodes - visited, limits, root_point, epsilon,
                |domain| propagate_orbits(domain, false), &mut try_incumbent,
            )?;
            visited += nodes;
            if matches!(status, NodeResult::Open | NodeResult::SubOptimal | NodeResult::Branched)
                || visited >= max_nodes || remaining_time() <= 0.0
            {
                break;
            }
            if !self.backtrack(lp, cliques, implications, limits.cutoff, true, &mut propagate_orbits) {
                break;
            }
        }
        Ok(visited)
    }

    /// Evaluate ordered trial bounds from the same parent simplex iterate.
    /// The caller owns score selection, conflict analysis and the live child.
    pub fn sample_strong_branches(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
        branches: &[HighsDomainChange], remaining_time: impl Fn() -> f64,
        iteration_limit: HighsInt, objective_limit: f64,
    ) -> Result<Vec<StrongBranchSample>, HighsStatus> {
        if !self.domain.changed_cols().is_empty() || self.domain.infeasible() {
            return Err(HighsStatus::Error);
        }
        let mut iterate = BranchingIterate::new();
        let mut samples = Vec::with_capacity(branches.len());
        let mut error = None;
        for &branch in branches {
            let baseline = self.domain.changes().len();
            self.domain.change_bound_with_implications(branch, Reason::branching(), cliques, implications);
            self.domain.propagate_model_rows(cliques, implications);
            let inferences = (self.domain.changes().len() as HighsInt) - baseline as HighsInt - 1;
            if self.domain.infeasible() {
                samples.push(StrongBranchSample { status: LpStatus::Infeasible, objective: f64::INFINITY,
                    point: Vec::new(), inferences, simplex_iterations: 0 });
                self.domain.backtrack();
                self.domain.clear_changed_cols(0);
                continue;
            }
            let before = lp.simplex_iterations;
            let status = iterate.solve(lp, &mut self.domain, remaining_time(), iteration_limit, objective_limit);
            match status {
                Ok(status) => {
                    let point = if status.has_point() { lp.solver().get_solution().col_value.clone() }
                        else { Vec::new() };
                    let objective = if point.is_empty() { f64::INFINITY } else { model.objective(&point) };
                    samples.push(StrongBranchSample { status, objective, point, inferences,
                        simplex_iterations: lp.simplex_iterations - before });
                }
                Err(status) => error = Some(status),
            }
            self.domain.backtrack();
            let status = lp.flush_domain(&mut self.domain, false);
            if status == HighsStatus::Error {
                error = Some(status);
            }
            if error.is_some() {
                break;
            }
        }
        let restore = iterate.restore(lp, &mut self.domain, remaining_time(), iteration_limit, objective_limit);
        if let Some(error) = error {
            return Err(error);
        }
        if restore == HighsStatus::Error {
            return Err(restore);
        }
        Ok(samples)
    }

    /// Select a branch with the current LP's strong-branching trials and the
    /// caller's incumbent policy.
    pub fn branch_with_strong_trials(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>, cuts: &mut HighsCutPool,
        queue: &HighsNodeQueue, pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64, max_trial_pivots: u64, limits: &mut NodeLimits,
        root_point: &[f64], epsilon: f64, propagate_orbits: impl FnMut(&mut BoundHistory<'a>),
        try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<(NodeResult, u64), HighsStatus> {
        self.branch_with_local_propagation(lp, model, cliques, implications, cuts, queue, pseudocost,
            remaining_time, max_trial_pivots, limits, root_point, epsilon, None, propagate_orbits, try_incumbent)
    }

    fn branch_with_local_propagation(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>, cuts: &mut HighsCutPool,
        queue: &HighsNodeQueue, pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64, max_trial_pivots: u64, limits: &mut NodeLimits,
        root_point: &[f64], epsilon: f64, propagation: Option<SerialNodePropagation<'_, 'a>>,
        mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>),
        mut try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<(NodeResult, u64), HighsStatus> {
        if !lp.status.has_point() || !self.domain.changed_cols().is_empty() {
            return Ok((NodeResult::Open, 0));
        }
        if lp.fractional.is_empty() {
            let outcome = self.branch_on_domain(lp, model, cliques, implications, pseudocost, limits.cutoff);
            return Ok((outcome, 0));
        }
        let reliable = pseudocost.min_reliable();
        let degeneracy = lp.degeneracy(&self.domain);
        pseudocost.set_degeneracy_factor(degeneracy);
        if degeneracy >= 10.0 {
            pseudocost.set_min_reliable(0);
        }
        let tolerance = self.domain.feasibility_tolerance();
        let lower_bound = self.nodes.last().expect("open node").lower_bound;
        let mut candidates: Vec<_> = lp.fractional.iter().map(|&(column, value)| {
            let mut directions = [TrialDirection::new(lower_bound); 2];
            let col = column as usize;
            let global = pseudocost.is_reliable(col, false) && pseudocost.is_reliable(col, true);
            let local = self.reliable_directions.find(&column).copied().unwrap_or(0);
            for (i, side) in directions.iter_mut().enumerate() {
                if global || local & (1 << i) != 0 {
                    side.score = pseudocost.pseudocost(col, value, i != 0);
                    side.reliable = true;
                }
            }
            TrialCandidate { column, value, directions }
        }).collect();

        let mut iterate = BranchingIterate::new();
        let mut trial_pivots = 0;
        let mut minimum_score = tolerance;
        let selected = (|| {
            loop {
                let final_choice = trial_pivots >= max_trial_pivots || remaining_time() <= 0.0;
                let old_minimum = minimum_score;
                let mut best = (0, -1.0, (-1.0, 0));
                for (index, candidate) in candidates.iter_mut().enumerate() {
                    let col = candidate.column as usize;
                    let [down, up] = &mut candidate.directions;
                    down.reliable |= down.score <= old_minimum;
                    up.reliable |= up.score <= old_minimum;
                    if down.reliable && up.reliable {
                        minimum_score = minimum_score.max(1e-3 * down.score.min(up.score));
                    }
                    let score = if down.score <= old_minimum || up.score <= old_minimum {
                        pseudocost.score_with_costs(col, up.score.min(old_minimum), down.score.min(old_minimum))
                    } else if up.score.is_infinite() || down.score.is_infinite() {
                        if final_choice { pseudocost.score(col, candidate.value) } else { f64::INFINITY }
                    } else {
                        pseudocost.score_with_costs(col, up.score, down.score)
                    };
                    let up_nodes = queue.num_bound_changes(col, false);
                    let down_nodes = queue.num_bound_changes(col, true);
                    let count = up_nodes + down_nodes;
                    let balance = if count == 0 { 0.0 }
                    else { (down_nodes as f64 / count as f64) * (up_nodes as f64 / count as f64) };
                    let nodes = (balance, count);
                    if score > best.1 || (score > best.1 - tolerance && nodes > best.2) {
                        best = (index, score, nodes);
                    }
                }
                let candidate = &candidates[best.0];
                let column = candidate.column;
                let col = column as usize;
                let [down, up] = candidate.directions;
                if final_choice || (down.reliable && up.reliable) {
                    return Ok((best.0, None));
                }
                let up_trial = down.reliable || (!up.reliable &&
                    (down.score, pseudocost.avg_inferences(col, false)) <
                    (up.score, pseudocost.avg_inferences(col, true)));
                let change = candidate.change(up_trial);
                let parent = self.domain.changes().len();
                self.domain.change_bound_with_implications(change, Reason::branching(), cliques, implications);
                propagate_inference(
                    &mut self.domain, self.conflicts.as_mut(), cuts,
                    propagation.is_some().then_some(&mut self.cut_propagation), cliques, implications,
                );
                if !self.domain.infeasible() {
                    propagate_orbits(&mut self.domain);
                }
                if self.domain.infeasible() {
                    if let (Some(propagation), Some(pool)) = (propagation, &mut self.conflicts) {
                        if let Some(frontier) = self.domain.explain_domain_conflict(
                            propagation.global, queue, propagation.epsilon,
                            Some((propagation.objective, limits.cutoff)), Some(cuts),
                        ) {
                            record_conflict(&mut self.domain, frontier, pool, pseudocost, model.integral_columns().len());
                        }
                    }
                    self.domain.backtrack();
                    self.domain.clear_changed_cols(0);
                    pseudocost.add_cutoff_observation(col, up_trial);
                    return Ok((best.0, Some((!up_trial, 0, f64::INFINITY))));
                }
                pseudocost.add_inference_observation(
                    col, (self.domain.changes().len() - parent - 1) as HighsInt, up_trial,
                );
                let before = lp.simplex_iterations;
                let status = iterate.solve(lp, &mut self.domain, remaining_time(), K_HIGHS_I_INF, limits.lp);
                trial_pivots += lp.simplex_iterations - before;
                let observation = match status {
                    Ok(status) if status.has_point() => {
                        if lp.age_active_cuts(cuts, tolerance, false) == HighsStatus::Error {
                            self.domain.backtrack();
                            return Err(HighsStatus::Error);
                        }
                        let point = lp.solver().get_solution().col_value.clone();
                        let objective = model.objective(&point);
                        let mut delta = (objective - lp.objective).max(0.0);
                        if delta <= epsilon {
                            delta = 0.0;
                        }
                        pseudocost.add_observation(col, change.boundval - candidate.value, delta);
                        let side = &mut candidates[best.0].directions[usize::from(up_trial)];
                        side.score = delta;
                        side.reliable = true;
                        *self.reliable_directions.get_or_insert(&column) |= 1 << usize::from(up_trial);
                        if status.dual_feasible() {
                            side.bound = objective;
                        }
                        self.analyze_strong_trial(&point, objective, delta, best.0, &mut candidates,
                            model, cliques, implications, pseudocost, status, limits, &mut try_incumbent);
                        if status.dual_feasible() && objective > limits.optimality {
                            if let (Some(propagation), Some(pool)) = (propagation, &mut self.conflicts) {
                                if let Some(proof) = lp.objective_dual_proof(propagation.global, limits.cutoff, epsilon) {
                                    learn_linear_conflict(&mut self.domain, propagation, &proof, queue, pool, pseudocost,
                                        model.integral_columns().len());
                                }
                            }
                            Some((!up_trial, u8::from(objective <= limits.cutoff), objective))
                        } else {
                            None
                        }
                    }
                    Ok(LpStatus::Infeasible) => {
                        if let (Some(propagation), Some(pool)) = (propagation, &mut self.conflicts) {
                            let proof = if *lp.solver().get_model_status() == HighsModelStatus::ObjectiveBound {
                                lp.objective_dual_proof(propagation.global, limits.cutoff, epsilon)
                            } else {
                                lp.infeasibility_dual_proof(propagation.global, epsilon)
                            };
                            if let Some(proof) = proof {
                                learn_linear_conflict(&mut self.domain, propagation, &proof, queue, pool, pseudocost,
                                    model.integral_columns().len());
                            }
                        }
                        pseudocost.add_cutoff_observation(col, up_trial);
                        Some((!up_trial, 0, f64::INFINITY))
                    }
                    _ => {
                        *self.reliable_directions.get_or_insert(&column) = 3;
                        for side in &mut candidates[best.0].directions {
                            side.score = 0.0;
                            side.reliable = true;
                        }
                        None
                    }
                };
                self.domain.backtrack();
                if lp.flush_domain(&mut self.domain, false) == HighsStatus::Error {
                    return Err(HighsStatus::Error);
                }
                if let Some(other) = observation {
                    return Ok((best.0, Some(other)));
                }
            }
        })();
        let restore = iterate.restore(lp, &mut self.domain, remaining_time(), K_HIGHS_I_INF, limits.lp);
        let selection = selected.map(|(candidate, force)| {
            let selected = &candidates[candidate];
            let up = force.map_or_else(|| self.prefer_upper_child(
                lp, selected.column as usize, selected.value, pseudocost, root_point, tolerance, epsilon,
                limits.heuristic,
            ), |(up, _, _)| up);
            (candidate, force, up)
        });
        pseudocost.set_min_reliable(reliable);
        pseudocost.set_degeneracy_factor(1.0);
        if restore == HighsStatus::Error {
            return Err(restore);
        }
        let (index, force, up) = selection?;
        let candidate = &candidates[index];
        self.open_child(candidate.change(up), candidate.value, cliques, implications);
        let (child, ancestors) = self.nodes.split_last_mut().expect("open child");
        let parent = ancestors.last_mut().expect("parent node");
        if let Some((_, open, bound)) = force {
            parent.open_subtrees = open;
            parent.other_child_bound = bound;
            parent.skipped_depth = 1;
            self.depth_offset -= 1;
        } else {
            parent.other_child_bound = candidate.directions[usize::from(!up)].bound;
            child.lower_bound = candidate.directions[usize::from(up)].bound;
        }
        Ok((NodeResult::Branched, trial_pivots))
    }

    /// Partition an unfixed integer domain when the LP point offers no split.
    /// Both children inherit the parent bound and neither is cut off here.
    fn branch_on_domain(
        &mut self, lp: &HighsLpRelaxation, model: &LpResolveModel<'_>, cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>, pseudocost: &mut HighsPseudocost, cutoff: f64,
    ) -> NodeResult {
        let (lower, upper) = self.domain.bounds();
        pseudocost.set_degeneracy_factor(1e6);
        let mut best = None;
        for &column in model.integral_columns() {
            let col = column as usize;
            let Some(split) = fallback_split(lower[col], upper[col]) else { continue };
            let score = pseudocost.score(col, split);
            if best.is_none_or(|(_, _, prior)| score > prior) {
                best = Some((column, split, score));
            }
        }
        pseudocost.set_degeneracy_factor(1.0);
        let Some((column, split, _)) = best else { return NodeResult::Open };
        let col = column as usize;
        let tolerance = self.domain.feasibility_tolerance();
        let cost = if lp.status.dual_feasible() && lp.solver().get_solution().dual_valid {
            lp.solver().get_solution().col_dual[col]
        } else {
            lp.solver().get_lp().col_cost_[col]
        };
        let up = if cutoff.is_finite() && cost.abs() > tolerance {
            cost > 0.0
        } else {
            let inference_difference = pseudocost.avg_inferences(col, true) - pseudocost.avg_inferences(col, false);
            if inference_difference.abs() > tolerance {
                inference_difference > 0.0
            } else {
                let position = self.domain.changes().len() as HighsInt;
                let (_, lower_pos) = self.domain.bound_at(HighsBoundType::Lower, column, position);
                let (_, upper_pos) = self.domain.bound_at(HighsBoundType::Upper, column, position);
                lower_pos <= upper_pos
            }
        };
        let branch = branch_bound(column, split, up);
        self.open_child(branch, branch.boundval, cliques, implications);
        NodeResult::Branched
    }

    fn analyze_strong_trial(
        &mut self, point: &[f64], objective: f64, delta: f64, tested: usize,
        candidates: &mut [TrialCandidate], model: &LpResolveModel<'_>, cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>, pseudocost: &mut HighsPseudocost,
        status: LpStatus, limits: &mut NodeLimits, try_incumbent: &mut impl FnMut(&[f64], f64, &mut NodeLimits),
    ) {
        let tolerance = self.domain.feasibility_tolerance();
        let changed = self.domain.changed_cols().len();
        let stack_size = self.domain.changes().len();
        for (pos, candidate) in candidates.iter_mut().enumerate() {
            if pos == tested {
                continue;
            }
            let col = candidate.column as usize;
            let up = if point[col] <= candidate.value.floor() + tolerance {
                false
            } else if point[col] >= candidate.value.ceil() - tolerance {
                true
            } else {
                continue;
            };
            let change = candidate.change(up);
            let (lower, upper) = self.domain.bounds();
            let active = if up { lower[col] >= change.boundval - tolerance }
            else { upper[col] <= change.boundval + tolerance };
            if !active {
                self.domain.change_bound_with_implications(change, Reason::branching(), cliques, implications);
                self.domain.propagate_model_rows(cliques, implications);
                let valid = !self.domain.infeasible() && self.domain.changes().iter().skip(stack_size + 1).all(|change| {
                    let value = point[change.column as usize];
                    match change.boundtype {
                        HighsBoundType::Lower => change.boundval <= value + tolerance,
                        HighsBoundType::Upper => change.boundval >= value - tolerance,
                    }
                });
                self.domain.backtrack();
                self.domain.clear_changed_cols(changed);
                if !valid {
                    continue;
                }
            }
            let side = &mut candidate.directions[usize::from(up)];
            side.score = side.score.min(delta);
            if delta <= tolerance {
                pseudocost.add_observation(col, change.boundval - candidate.value, delta);
                side.reliable = true;
                *self.reliable_directions.get_or_insert(&candidate.column) |= 1 << usize::from(up);
            }
        }
        if status.primal_feasible() && model.integral_columns().iter().all(|&col| {
            let value = point[col as usize];
            (value - value.round()).abs() <= tolerance
        }) {
            try_incumbent(point, objective, limits);
        }
    }

    /// Branch with reliable pseudocosts. The caller handles candidates that
    /// require strong branching or an LP recovery.
    pub fn branch_reliable(
        &mut self,
        lp: &HighsLpRelaxation,
        queue: &HighsNodeQueue,
        pseudocost: &mut HighsPseudocost,
        cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
        root_point: &[f64],
        epsilon: f64,
        heuristic: bool,
    ) -> Option<NodeResult> {
        if !lp.status.has_point() || lp.fractional.is_empty() || !self.domain.changed_cols().is_empty() {
            return None;
        }
        let tolerance = self.domain.feasibility_tolerance();
        let reliable = pseudocost.min_reliable();
        let degeneracy = lp.degeneracy(&self.domain);
        pseudocost.set_degeneracy_factor(degeneracy);
        if degeneracy >= 10.0 {
            pseudocost.set_min_reliable(0);
        }
        let mut best = None;
        let mut best_score = -1.0;
        let mut best_nodes = (-1.0, 0_usize);
        for &(column, value) in &lp.fractional {
            let col = column as usize;
            let local = self.reliable_directions.find(&column).copied().unwrap_or(0);
            if local != 3 && (!pseudocost.is_reliable(col, true) || !pseudocost.is_reliable(col, false)) {
                best = None;
                break;
            }
            let mut up = pseudocost.pseudocost(col, value, true);
            let mut down = pseudocost.pseudocost(col, value, false);
            if up <= tolerance || down <= tolerance {
                up = up.min(tolerance);
                down = down.min(tolerance);
            }
            let score = pseudocost.score_with_costs(col, up, down);
            let up_nodes = queue.num_bound_changes(col, false);
            let down_nodes = queue.num_bound_changes(col, true);
            let count = up_nodes + down_nodes;
            let balance = if count == 0 { 0.0 }
            else { (down_nodes as f64 / count as f64) * (up_nodes as f64 / count as f64) };
            let nodes = (balance, count);
            if score > best_score || (score > best_score - tolerance && nodes > best_nodes) {
                best_score = score;
                best_nodes = nodes;
                best = Some((col, value));
            }
        }
        let selection = best.map(|(col, value)| self.prefer_upper_child(
            lp, col, value, pseudocost, root_point, tolerance, epsilon, heuristic,
        ));
        pseudocost.set_min_reliable(reliable);
        pseudocost.set_degeneracy_factor(1.0);
        let up = selection?;
        let (column, value) = best?;
        let branch = branch_bound(column as HighsInt, value, up);
        self.open_child(branch, value, cliques, implications);
        Some(NodeResult::Branched)
    }

    fn prefer_upper_child(
        &mut self, lp: &HighsLpRelaxation, column: usize, value: f64, pseudocost: &HighsPseudocost,
        root_point: &[f64], tolerance: f64, epsilon: f64, heuristic: bool,
    ) -> bool {
        let (up, down) = (pseudocost.avg_inferences(column, true), pseudocost.avg_inferences(column, false));
        if heuristic {
            let up = (1.0 + up) / pseudocost.pseudocost_with_offset(column, value, tolerance, true);
            let down = (1.0 + down) / pseudocost.pseudocost_with_offset(column, value, tolerance, false);
            return up >= down;
        }
        let reference = self.subroot_point.get(column).or_else(|| root_point.get(column)).copied();
        if self.subroot_point.is_empty() && self.nodes.last().is_some_and(|node| node.lp_objective.is_finite()) {
            self.subroot_point.clone_from(&lp.solver().get_solution().col_value);
        }
        let (mut up, mut down) = (up + epsilon, down + epsilon);
        if let Some(reference) = reference {
            let reference = reference.clamp(value.floor(), value.ceil());
            up *= 1.0 + (value - reference);
            down *= 1.0 + (reference - value);
        }
        up + epsilon >= down
    }

    /// Apply the node LP transition and update the path and its observations.
    /// The caller processes conflicts and reduced-cost fixings before branching.
    pub fn evaluate_relaxation(
        &mut self,
        lp: &mut HighsLpRelaxation,
        model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
        cuts: &mut HighsCutPool,
        pseudocost: &mut HighsPseudocost,
        remaining_time: impl Fn() -> f64,
        limits: NodeLimits,
        propagate_orbits: impl FnMut(&mut BoundHistory<'a>),
        try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<NodeResult, HighsStatus> {
        self.evaluate_relaxation_with_propagation(
            lp, model, cliques, implications, cuts, pseudocost, remaining_time, limits,
            None, None, propagate_orbits, try_incumbent,
        )
    }

    fn evaluate_relaxation_with_propagation(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
        cuts: &mut HighsCutPool, pseudocost: &mut HighsPseudocost, remaining_time: impl Fn() -> f64,
        mut limits: NodeLimits, propagation: Option<SerialNodePropagation<'_, 'a>>,
        queue: Option<&HighsNodeQueue>,
        mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>),
        mut try_incumbent: impl FnMut(&[f64], f64, &mut NodeLimits),
    ) -> Result<NodeResult, HighsStatus> {
        let depth = self.depth();
        let (node, ancestors) = self.nodes.split_last_mut().expect("open node");
        loop {
            if !limits.heuristic && node.lower_bound > limits.optimality {
                return Ok(NodeResult::SubOptimal);
            }
            if let Some(propagation) = propagation {
                self.domain.propagate_objective_cutoff(
                    propagation.objective, limits.cutoff, propagation.epsilon, cliques, implications,
                );
            }
            propagate_inference(
                &mut self.domain, self.conflicts.as_mut(), cuts,
                propagation.is_some().then_some(&mut self.cut_propagation), cliques, implications,
            );
            if !limits.heuristic && !self.domain.infeasible() {
                propagate_orbits(&mut self.domain);
            }
            let mut observation = None;
            if let Some(parent) = ancestors.last() {
                let col = parent.branching.column as usize;
                let up = parent.branching.boundtype == HighsBoundType::Lower;
                let inferences = self.domain.changes().len() as HighsInt
                    - node.change_position as HighsInt - 1;
                pseudocost.add_inference_observation(col, inferences, up);
                let delta = parent.branching.boundval - parent.branching_point;
                if parent.lp_objective != f64::NEG_INFINITY && delta != 0.0 {
                    observation = Some((col, up, delta, parent.lp_objective));
                }
            }
            let mut result = NodeResult::Open;
            if !self.domain.infeasible() {
                let status = lp.resolve(
                    model, &mut self.domain, cliques, implications, &remaining_time, K_HIGHS_I_INF,
                    limits.lp, |point, objective| try_incumbent(point, objective, &mut limits),
                );
                node.lower_bound = node.lower_bound.max(model.objective_lower_bound(&self.domain));
                if self.domain.infeasible() {
                    result = NodeResult::DomainInfeasible;
                } else if status.has_point() {
                    node.basis = Some(Rc::new(lp.solver().get_basis().clone()));
                    let tolerance = self.domain.feasibility_tolerance();
                    if lp.age_active_cuts(cuts, tolerance, false) == HighsStatus::Error {
                        return Err(HighsStatus::Error);
                    }
                    node.estimate = lp.best_estimate(model, pseudocost, tolerance);
                    node.lp_objective = lp.objective;
                    if let Some((col, _, delta, parent_objective)) = observation {
                        pseudocost.add_observation(col, delta, (lp.objective - parent_objective).max(0.0));
                    }
                    if status.primal_feasible() && lp.fractional.is_empty() {
                        try_incumbent(&lp.solver().get_solution().col_value, lp.objective, &mut limits);
                    }
                    if status.dual_feasible() {
                        node.lower_bound = node.lower_bound.max(node.lp_objective);
                        if node.lower_bound > limits.cutoff {
                            result = NodeResult::BoundExceeding;
                            if let (Some(propagation), Some(queue), Some(pool)) = (propagation, queue, &mut self.conflicts) {
                                if let Some(proof) = lp.objective_dual_proof(propagation.global, limits.cutoff, propagation.epsilon) {
                                    learn_linear_conflict(&mut self.domain, propagation, &proof, queue, pool, pseudocost,
                                        model.integral_columns().len());
                                }
                            }
                        } else if let Some(propagation) = propagation {
                            if !limits.heuristic && limits.cutoff.is_finite() {
                                lp.compute_node_degenerate_duals(
                                    model.integral_columns(), limits.cutoff, tolerance, propagation.epsilon,
                                );
                            }
                            let pool = &mut self.conflicts;
                            propagate_node_reduced_costs(
                                model.integral_columns(), &mut self.domain, propagation.global,
                                lp, cliques, implications, limits.cutoff, propagation.epsilon, |proof, changes, domain| {
                                    if let (Some(queue), Some(pool)) = (queue, pool.as_mut()) {
                                        learn_reduced_cost_conflicts(domain, propagation, proof, changes, queue,
                                            pool, pseudocost, model.integral_columns().len());
                                    }
                                },
                            );
                            self.domain.propagate_model_rows(cliques, implications);
                            if !self.domain.infeasible() && !self.domain.changed_cols().is_empty() {
                                continue;
                            }
                        }
                    }
                } else if status == LpStatus::Infeasible {
                    result = if *lp.solver().get_model_status() == HighsModelStatus::ObjectiveBound {
                        NodeResult::BoundExceeding
                    } else {
                        NodeResult::LpInfeasible
                    };
                    if let Some((col, up, _, _)) = observation {
                        pseudocost.add_cutoff_observation(col, up);
                    }
                    if let (Some(propagation), Some(queue), Some(pool)) = (propagation, queue, &mut self.conflicts) {
                        let proof = if result == NodeResult::BoundExceeding {
                            lp.objective_dual_proof(propagation.global, limits.cutoff, propagation.epsilon)
                        } else {
                            lp.infeasibility_dual_proof(propagation.global, propagation.epsilon)
                        };
                        if let Some(proof) = proof {
                            learn_linear_conflict(&mut self.domain, propagation, &proof, queue, pool, pseudocost,
                                model.integral_columns().len());
                        }
                    }
                } else {
                    return Err(HighsStatus::Error);
                }
            }
            if self.domain.infeasible() {
                if let (Some(propagation), Some(queue), Some(pool)) = (propagation, queue, &mut self.conflicts) {
                    if let Some(frontier) = self.domain.explain_domain_conflict(
                        propagation.global, queue, propagation.epsilon,
                        Some((propagation.objective, limits.cutoff)), Some(cuts),
                    ) {
                        record_conflict(&mut self.domain, frontier, pool, pseudocost, model.integral_columns().len());
                    }
                }
                self.domain.clear_changed_cols(0);
                result = NodeResult::DomainInfeasible;
                if let Some((col, up, _, _)) = observation {
                    pseudocost.add_cutoff_observation(col, up);
                }
            }
            if result != NodeResult::Open {
                self.tree_weight += ldexp(1.0, 1 - depth as i32);
                node.open_subtrees = 0;
            } else if !limits.heuristic && node.lower_bound > limits.optimality {
                result = NodeResult::SubOptimal;
            }
            return Ok(result);
        }
    }

    /// Restore the nearest feasible, unvisited sibling and its parent's
    /// basis. Symmetry propagation can supply additional ordered fixings.
    pub fn backtrack(
        &mut self, lp: &mut HighsLpRelaxation, cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>, cutoff: f64, recover_basis: bool,
        propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
    ) -> bool {
        self.backtrack_path(lp, cliques, implications, cutoff, recover_basis, None, propagate_orbits)
    }

    /// Continue a plunge or return siblings whose bounds should keep them in
    /// the global frontier until the next queue decision.
    pub fn backtrack_plunge(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>, limits: NodeLimits,
        deferred: &mut Vec<(OpenNode, bool)>, propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
    ) -> bool {
        self.backtrack_path(lp, cliques, implications, limits.cutoff, true,
            Some((model, limits.optimality, deferred)), propagate_orbits)
    }

    fn backtrack_path(
        &mut self, lp: &mut HighsLpRelaxation, cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>, cutoff: f64, recover_basis: bool,
        mut plunge: Option<(&LpResolveModel<'_>, f64, &mut Vec<(OpenNode, bool)>)>,
        mut propagate_orbits: impl FnMut(&mut BoundHistory<'a>, bool),
    ) -> bool {
        while let Some(node) = self.nodes.last_mut() {
            debug_assert_eq!(node.open_subtrees, 0);
            self.count_tree_weight = true;
            self.depth_offset += HighsInt::from(node.skipped_depth);
            let basis = node.basis.take();
            self.nodes.pop();
            if self.nodes.is_empty() {
                self.domain.backtrack_to_global();
                lp.flush_domain(&mut self.domain, false);
                if recover_basis {
                    if let Some(basis) = basis {
                        lp.restore_basis(&basis);
                    }
                }
                return false;
            }
            self.domain.backtrack();
            let parent = self.nodes.last_mut().expect("parent node");
            if parent.open_subtrees == 0 {
                continue;
            }
            self.count_tree_weight = parent.skipped_depth == 0;
            let changed = self.domain.changed_cols().len();
            let changes = self.domain.changes().len();
            self.domain.propagate_model_rows(cliques, implications);
            if !self.domain.infeasible() && changes != self.domain.changes().len() {
                propagate_orbits(&mut self.domain, false);
            }
            if self.domain.infeasible() {
                parent.open_subtrees = 0;
                self.domain.clear_changed_cols(changed);
                if self.count_tree_weight {
                    self.tree_weight += ldexp(1.0, -(self.depth() as i32));
                }
                continue;
            }
            parent.open_subtrees = 0;
            parent.flip_branching_decision();
            let position = self.domain.changes().len();
            let changed = self.domain.changed_cols().len();
            let mut bound = parent.lower_bound.max(parent.other_child_bound);
            self.domain.change_bound_with_implications(parent.branching, Reason::branching(), cliques, implications);
            if bound <= cutoff && !self.domain.infeasible() {
                self.domain.propagate_model_rows(cliques, implications);
                if !self.domain.infeasible() {
                    propagate_orbits(&mut self.domain, true);
                }
            }
            if bound > cutoff || self.domain.infeasible() {
                self.domain.backtrack();
                self.domain.clear_changed_cols(changed);
                if self.count_tree_weight {
                    self.tree_weight += ldexp(1.0, -(self.depth() as i32));
                }
                continue;
            }
            if let Some((model, optimality, deferred)) = &mut plunge {
                bound = bound.max(model.objective_lower_bound(&self.domain));
                if bound > *optimality {
                    let (changes, branchings) = self.domain.reduced_stack();
                    deferred.push((OpenNode {
                        changes,
                        branchings,
                        lower_bound: bound,
                        estimate: parent.estimate,
                        depth: self.depth() + 1,
                    }, self.count_tree_weight));
                    self.domain.backtrack();
                    self.domain.clear_changed_cols(changed);
                    continue;
                }
            }
            let child = NodeData::new(bound, parent.estimate, parent.basis.clone(), position);
            self.nodes.push(child);
            lp.flush_domain(&mut self.domain, false);
            if recover_basis {
                if let Some(basis) = &self.nodes.last().unwrap().basis {
                    lp.restore_basis(basis);
                }
            }
            return true;
        }
        false
    }
}
