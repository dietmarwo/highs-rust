//! Build a conflict frontier from a linear infeasibility proof.

use super::*;
use crate::lp_data::hconst::{K_HIGHS_I_INF, K_HIGHS_INV_MACHEPS};
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_relaxation::DualProof;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::mip::highs_objective_function::HighsObjectiveFunction;

#[derive(Clone, Copy)]
struct Candidate {
    position: HighsInt,
    bound: f64,
    base: f64,
    coefficient: f64,
    delta: f64,
    priority: f64,
}

impl BoundHistory<'_> {
    /// Resolve a clique-derived literal through its earlier binary trigger.
    /// Keep the ordering by bound-stack position used by the conflict pool.
    pub(in crate::mip) fn resolve_clique_conflict(
        &self, frontier: &mut Vec<(HighsInt, HighsDomainChange)>,
    ) {
        let first_at_depth = self.branch_positions.last().map_or(0, |position| position + 1);
        let mut resolved = false;
        while let Some((index, position, source)) = frontier.iter().enumerate().rev().find_map(|(index, &(position, _))| {
            let reason = self.reasons[u(position)];
            (position >= first_at_depth && reason.kind == Reason::CLIQUE_TABLE)
                .then_some((index, position, reason.index))
        }) {
            if resolved && frontier.iter().filter(|&&(pos, _)| {
                pos >= first_at_depth && self.reasons[u(pos)].kind == Reason::CLIQUE_TABLE
            }).take(2).count() < 2 {
                break;
            }
            let boundtype = if source & 1 != 0 { HighsBoundType::Lower } else { HighsBoundType::Upper };
            let (value, cause) = self.bound_at(boundtype, source >> 1, position - 1);
            if (boundtype == HighsBoundType::Lower && value < 1.0)
                || (boundtype == HighsBoundType::Upper && value > 0.0)
            {
                break;
            }
            frontier.remove(index);
            resolved = true;
            if cause < 0 {
                continue;
            }
            let earlier = self.changes[u(cause)];
            match frontier.binary_search_by_key(&cause, |&(pos, _)| pos) {
                Ok(index) => {
                    let bound = &mut frontier[index].1.boundval;
                    *bound = if boundtype == HighsBoundType::Lower {
                        bound.max(earlier.boundval)
                    } else {
                        bound.min(earlier.boundval)
                    };
                }
                Err(index) => frontier.insert(index, (cause, earlier)),
            }
        }
    }

    pub(in crate::mip) fn explain_domain_conflict(
        &self, global: &BoundHistory<'_>, queue: &HighsNodeQueue, epsilon: f64,
        objective: Option<(&HighsObjectiveFunction, f64)>, cuts: Option<&HighsCutPool>,
    ) -> Option<Vec<(HighsInt, HighsDomainChange)>> {
        let reason = self.infeasibility_reason()?;
        let proof = match reason.kind {
            Reason::MODEL_ROW_LOWER | Reason::MODEL_ROW_UPPER => {
                let rows = self.model_rows.as_ref()?;
                let row = u(reason.index);
                let span = rows.row_range(row);
                let upper = reason.kind == Reason::MODEL_ROW_UPPER;
                let sign = if upper { 1.0 } else { -1.0 };
                let rhs = if upper { rows.model.row_upper_[row] } else { -rows.model.row_lower_[row] };
                DualProof {
                    columns: rows.matrix.index_[span.clone()].to_vec(),
                    values: rows.matrix.value_[span].iter().map(|value| sign * value).collect(),
                    rhs,
                }
            }
            Reason::OBJECTIVE => {
                let (objective, cutoff) = objective?;
                DualProof { columns: objective.columns().to_vec(), values: objective.costs().to_vec(), rhs: cutoff }
            }
            Reason::CUT_ROW_UPPER => {
                let (columns, values, rhs) = cuts?.row(reason.index);
                DualProof { columns: columns.to_vec(), values: values.to_vec(), rhs }
            }
            Reason::CONFLICTING_BOUNDS => {
                let col = u(self.changes.get(u(reason.index))?.column);
                if self.lower[col] - self.upper[col] <= self.feasibility_tolerance {
                    return None;
                }
                let mut frontier: Vec<_> = [self.lower_pos[col], self.upper_pos[col]].into_iter()
                    .filter(|&pos| pos >= 0).map(|pos| (pos, self.changes[u(pos)])).collect();
                frontier.sort_unstable_by_key(|&(position, _)| position);
                return Some(frontier);
            }
            _ => return None,
        };
        self.explain_dual_conflict(global, &proof, queue, epsilon)
    }

    /// Explain a violated `a*x <= rhs` using active bounds on this path.
    pub fn explain_dual_conflict(
        &self, global: &BoundHistory<'_>, proof: &DualProof, queue: &HighsNodeQueue, epsilon: f64,
    ) -> Option<Vec<(HighsInt, HighsDomainChange)>> {
        let activity = global.compute_min_activity(&proof.columns, &proof.values);
        let base = f64::from(activity.finite);
        if activity.num_infinite != 0 || !base.is_finite() || base.abs() > K_HIGHS_INV_MACHEPS {
            return None;
        }
        let tolerance = self.feasibility_tolerance;
        let target = proof.rhs + proof.rhs.abs().max(10.0) * tolerance;
        let latest = self.infeasible_pos.unwrap_or(K_HIGHS_I_INF);
        let mut candidates = Vec::new();
        for (&column, &coefficient) in proof.columns.iter().zip(&proof.values) {
            let col = u(column);
            let lower = coefficient > 0.0;
            let (mut bound, mut position, base) = if lower {
                (self.lower[col], self.lower_pos[col], global.lower[col])
            } else {
                (self.upper[col], self.upper_pos[col], global.upper[col])
            };
            while position >= 0 && (position > latest || self.previous[u(position)].0 == bound) {
                (bound, position) = self.previous[u(position)];
            }
            let delta = coefficient * (bound - base);
            if position < 0 || delta <= 0.0 || !delta.is_finite() {
                continue;
            }
            let priority = (delta * (1 + queue.num_bound_changes(col, !lower)) as f64).abs();
            candidates.push(Candidate { position, bound, base, coefficient, delta, priority });
        }
        crate::ext::pdqsort::pdqsort(&mut candidates, |a, b| {
            a.priority > b.priority || (a.priority == b.priority && a.position < b.position)
        });
        let mut sum = HighsCDouble::from(base);
        let mut frontier = Vec::new();
        for candidate in &candidates {
            if sum >= target {
                break;
            }
            sum += candidate.delta;
            frontier.push((candidate.position, self.changes[u(candidate.position)]));
        }
        if sum < target {
            return None;
        }
        for i in (0..frontier.len()).rev() {
            if sum - target <= tolerance {
                break;
            }
            let candidate = &candidates[i];
            let (position, literal) = &mut frontier[i];
            let increase = literal.boundtype == HighsBoundType::Lower;
            let direction = if increase { 1 } else { -1 };
            let mut relaxed = f64::from(((target - (sum - candidate.delta)) / candidate.coefficient) + candidate.base);
            if self.variable_type(literal.column) != HighsVarType::Continuous {
                relaxed = if increase { relaxed.ceil() } else { relaxed.floor() };
            }
            if direction as f64 * (candidate.bound - relaxed) <= tolerance {
                continue;
            }
            if direction as f64 * (relaxed - candidate.base) <= epsilon
                && sum - candidate.delta - target >= -tolerance
            {
                sum -= candidate.delta;
                frontier.swap_remove(i);
            } else {
                *position = self.walk_bound_chain(*position, relaxed, direction);
                if *position < 0 {
                    return None;
                }
                literal.boundval = relaxed;
                sum += candidate.coefficient * (HighsCDouble::from(relaxed) - candidate.bound);
            }
        }
        frontier.sort_unstable_by_key(|&(position, _)| position);
        if frontier.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return None;
        }
        Some(frontier)
    }
}
