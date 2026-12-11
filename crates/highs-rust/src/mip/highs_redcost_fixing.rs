//! Serial root reduced-cost fixing from HiGHS `HighsRedcostFixing.cpp` (MIT).

use super::highs_clique_table::HighsCliqueTable;
use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use super::highs_implications::HighsImplications;
use super::highs_lp_relaxation::{DualProof, HighsLpRelaxation};
use crate::lp_data::hconst::{K_HIGHS_INV_MACHEPS, K_HIGHS_I_INF};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

#[derive(Default)]
pub struct RootReducedCostFixing {
    by_column: Vec<[Vec<(f64, HighsInt)>; 2]>,
}

/// Apply reduced-cost bounds from the current node. Give the caller the
/// objective proof and each pending binary implication before direct fixing.
pub fn propagate_node_reduced_costs<'a>(
    columns: &[HighsInt],
    domain: &mut BoundHistory<'a>,
    global: &BoundHistory<'_>,
    lp: &HighsLpRelaxation,
    cliques: &HighsCliqueTable,
    implications: Option<&HighsImplications>,
    upper_limit: f64,
    epsilon: f64,
    mut learn: impl FnMut(&DualProof, &[HighsDomainChange], &mut BoundHistory<'a>),
) {
    if domain.infeasible() || !upper_limit.is_finite() || !lp.status.dual_feasible()
        || !lp.solver().get_solution().dual_valid || lp.objective > upper_limit
    {
        return;
    }
    let dual = &lp.solver().get_solution().col_dual;
    let tolerance = domain.feasibility_tolerance();
    let gap = HighsCDouble::from(upper_limit) - lp.objective;
    let minimum_dual = (10.0 * tolerance).max(epsilon * f64::from(gap));
    let mut binary_changes = Vec::new();
    for &column in columns {
        let col = column as usize;
        let (lower, upper) = domain.bounds();
        let (lower, upper) = (lower[col], upper[col]);
        let cost = dual[col];
        if lower == upper || cost.abs() <= minimum_dual {
            continue;
        }
        let increase = HighsCDouble::from(cost * (upper - lower));
        let (boundtype, boundval) = if increase > gap && lower.is_finite() {
            let upper_cut = f64::from((gap / cost + lower + tolerance).floor());
            if upper_cut >= upper {
                continue;
            }
            (HighsBoundType::Upper, upper_cut)
        } else if increase < -gap && upper.is_finite() {
            let lower_cut = f64::from((gap / cost + upper - tolerance).ceil());
            if lower_cut <= lower {
                continue;
            }
            (HighsBoundType::Lower, lower_cut)
        } else {
            continue;
        };
        let change = HighsDomainChange { column, boundtype, boundval };
        if global.is_binary(column) {
            binary_changes.push(change);
        } else {
            domain.change_bound_with_implications(change, Reason::unspecified(), cliques, implications);
            if domain.infeasible() {
                return;
            }
        }
    }
    if binary_changes.is_empty() {
        return;
    }
    if binary_changes.len() <= 100 {
        if let Some(proof) = lp.objective_dual_proof(global, upper_limit, epsilon) {
            learn(&proof, &binary_changes, domain);
        }
    }
    for change in binary_changes {
        if domain.infeasible() {
            return;
        }
        let (lower, upper) = domain.bounds();
        let col = change.column as usize;
        let tighter = match change.boundtype {
            HighsBoundType::Lower => change.boundval > lower[col],
            HighsBoundType::Upper => change.boundval < upper[col],
        };
        if tighter {
            domain.change_bound_with_implications(change, Reason::unspecified(), cliques, implications);
        }
    }
    if !domain.infeasible() {
        domain.propagate_model_rows(cliques, implications);
    }
}

impl RootReducedCostFixing {
    pub(crate) fn record(
        &mut self,
        columns: &[HighsInt],
        domain: &BoundHistory<'_>,
        reduced_cost: &[f64],
        objective: f64,
        lower_bound: f64,
    ) {
        let (lower, upper) = domain.bounds();
        let tolerance = domain.feasibility_tolerance();
        self.by_column.resize_with(lower.len(), Default::default);
        let wide_columns = columns
            .iter()
            .filter(|&&col| {
                let i = col as usize;
                upper[i] - lower[i] >= 512.0 && reduced_cost[i].abs() > tolerance
            })
            .count()
            / 10;
        let exponent = usize::BITS - wide_columns.leading_zeros();
        let step_exponent = 10 - exponent.clamp(5, 10) + 5;
        for &col in columns {
            let i = col as usize;
            let cost = reduced_cost[i];
            let [lower_cuts, upper_cuts] = &mut self.by_column[i];
            if cost > tolerance {
                Self::record_column(
                    upper_cuts,
                    lower_cuts,
                    lower[i],
                    upper[i],
                    cost,
                    1,
                    step_exponent,
                    tolerance,
                    objective,
                    lower_bound,
                );
            } else if cost < -tolerance {
                Self::record_column(
                    lower_cuts,
                    upper_cuts,
                    upper[i],
                    lower[i],
                    cost,
                    -1,
                    step_exponent,
                    tolerance,
                    objective,
                    lower_bound,
                );
            }
        }
    }

    fn record_column(
        cuts: &mut Vec<(f64, HighsInt)>,
        opposite_cuts: &mut Vec<(f64, HighsInt)>,
        bound: f64,
        opposite: f64,
        cost: f64,
        direction: i64,
        step_exponent: u32,
        tolerance: f64,
        objective: f64,
        lower_bound: f64,
    ) {
        let max_bound = K_HIGHS_INV_MACHEPS.min(K_HIGHS_I_INF as f64);
        if bound.abs() >= max_bound {
            return;
        }
        let bound = bound as i64;
        if cost.is_infinite() {
            cuts.clear();
            opposite_cuts.clear();
            cuts.push((f64::NEG_INFINITY, bound as HighsInt));
            return;
        }
        let max_steps = 1 << step_exponent;
        let last = if direction as f64 * opposite >= max_bound {
            direction * (direction * bound + max_steps).min(K_HIGHS_I_INF as i64)
        } else {
            opposite as i64 - direction
        };
        let range = direction * (last - bound);
        let step = if range > max_steps {
            (range + max_steps - 1) >> step_exponent
        } else {
            1
        };
        let step = direction * step;
        let shift = direction as f64 * (1.0 - 10.0 * tolerance);
        let mut candidate = bound;
        while direction * candidate <= direction * last {
            let cutoff = ((candidate - bound) as f64 + shift) * cost + objective;
            if cutoff >= lower_bound + tolerance {
                let index = cuts.partition_point(|&(threshold, _)| threshold < cutoff);
                if cuts[index..].iter().all(|&(_, value)| {
                    direction * i64::from(value) >= direction * (candidate + step)
                }) {
                    cuts.insert(index, (cutoff, candidate as HighsInt));
                    let mut pos = 0;
                    cuts.retain(|&(_, value)| {
                        let keep =
                            pos >= index || direction * i64::from(value) < direction * candidate;
                        pos += 1;
                        keep
                    });
                }
            }
            candidate += step;
        }
    }

    pub fn lurking_bounds(
        &self,
        columns: &[HighsInt],
        domain: &BoundHistory<'_>,
    ) -> Vec<(f64, HighsDomainChange)> {
        let mut result = Vec::new();
        if self.by_column.is_empty() {
            return result;
        }
        let (lower, upper) = domain.bounds();
        for &column in columns {
            let col = column as usize;
            for (side, cuts) in self.by_column[col].iter().enumerate() {
                for &(threshold, value) in cuts {
                    let boundval = value as f64;
                    let boundtype = if side == 0 {
                        if boundval <= lower[col] {
                            continue;
                        }
                        HighsBoundType::Lower
                    } else {
                        if boundval >= upper[col] {
                            continue;
                        }
                        HighsBoundType::Upper
                    };
                    result.push((
                        threshold,
                        HighsDomainChange {
                            column,
                            boundval,
                            boundtype,
                        },
                    ));
                }
            }
        }
        result
    }

    pub(crate) fn propagate(
        &mut self,
        columns: &[HighsInt],
        domain: &mut BoundHistory<'_>,
        cliques: &HighsCliqueTable,
        implications: &HighsImplications,
        lower_bound: f64,
        upper_limit: f64,
    ) {
        if self.by_column.is_empty() {
            return;
        }
        for &column in columns {
            let i = column as usize;
            for (side, cuts) in self.by_column[i].iter_mut().enumerate() {
                let expired = cuts.partition_point(|&(threshold, _)| threshold <= lower_bound);
                cuts.drain(..expired);
                let qualifying = cuts.partition_point(|&(threshold, _)| threshold < upper_limit);
                for &(_, value) in &cuts[qualifying..] {
                    let boundval = value as f64;
                    let (lower, upper) = domain.bounds();
                    let boundtype = if side == 0 {
                        if boundval <= lower[i] {
                            continue;
                        }
                        HighsBoundType::Lower
                    } else {
                        if boundval >= upper[i] {
                            continue;
                        }
                        HighsBoundType::Upper
                    };
                    domain.change_bound_with_implications(
                        HighsDomainChange {
                            column,
                            boundval,
                            boundtype,
                        },
                        Reason::unspecified(),
                        cliques,
                        Some(implications),
                    );
                    if domain.infeasible() {
                        return;
                    }
                }
            }
        }
        domain.propagate_model_rows(cliques, Some(implications));
    }
}
