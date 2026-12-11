//! Fractional tableau row selection from HiGHS `HighsTableauSeparator.cpp` (MIT).

use super::highs_lp_aggregator::HighsLpAggregator;
use super::highs_cut_generation::{Cut, generate_cut};
use super::highs_cut_pool::HighsCutPool;
use super::highs_domain::BoundHistory;
use super::highs_lp_relaxation::{HighsLpRelaxation, LpResolveModel};
use super::highs_transformed_lp::HighsTransformedLp;
use crate::ext::pdqsort::{pdqsort, pdqsort_branchless};
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_utils::fractionality;
use crate::util::hvector::HVector;

#[derive(Default)]
pub(super) struct HighsTableauSeparator {
    calls: u64,
    tries: u64,
}

#[derive(Clone)]
pub(super) struct TableauRow {
    pub weights: Vec<(HighsInt, f64)>,
    pub score: f64,
}

impl HighsTableauSeparator {
    pub(super) fn separate(
        &mut self, lp: &mut HighsLpRelaxation, model: &LpResolveModel<'_>,
        domain: &mut BoundHistory<'_>, cuts: &mut HighsCutPool, mut transformed: HighsTransformedLp,
        random_seed: HighsInt, pool_soft_limit: HighsInt, nonheuristic_pivots: u64, epsilon: f64,
        mut accept_cut: impl FnMut(Cut, &HighsLpRelaxation, &mut BoundHistory<'_>, &mut HighsCutPool),
    ) -> usize {
        let mut aggregator = HighsLpAggregator::new(lp);
        let tolerance = domain.feasibility_tolerance();
        let selected = self.select_rows(
            lp, &aggregator, &transformed, cuts.available(), pool_soft_limit,
            model.integral_columns().len(), nonheuristic_pivots, tolerance,
        );
        let num_col = lp.solver().get_lp().num_col_;
        let initial_cuts = cuts.len();
        let seed = (random_seed as u64).wrapping_add(lp.simplex_iterations).wrapping_add(initial_cuts as u64);
        let mut rng = HighsRandom::new(seed as _);
        let mut best_score = -1.0;
        for row in selected {
            let added = cuts.len() - initial_cuts;
            if added >= 1000 || row.score < if added >= 50 { 0.01 * best_score } else { 0.0025 * best_score } {
                break;
            }
            for &(index, weight) in &row.weights {
                aggregator.add_row(index, weight);
            }
            let (lower, upper) = domain.bounds();
            let (columns, values) = aggregator.aggregation(lower, upper, epsilon, false);
            let support = columns.len().saturating_sub(row.weights.len());
            let ratio = || {
                let mut min = f64::INFINITY;
                let mut max: f64 = 0.0;
                for (&column, &value) in columns.iter().zip(&values) {
                    if column < num_col {
                        min = min.min(value.abs());
                        max = max.max(value.abs());
                    }
                }
                max / min
            };
            if (10 * support <= 10_000 + num_col as usize) && (support == 0 || ratio() <= 1e6) {
                let negative = aggregator.aggregation(lower, upper, epsilon, true);
                for (columns, values) in [(columns, values), negative] {
                    if let Some(cut) = generate_cut(
                        &mut transformed, columns, values, 0.0, num_col, &mut rng, tolerance, epsilon, false,
                    ) {
                        accept_cut(cut, lp, domain, cuts);
                        if domain.infeasible() {
                            return (cuts.len() - initial_cuts) as usize;
                        }
                    }
                }
                if best_score == -1.0 && cuts.len() != initial_cuts {
                    best_score = row.score;
                }
            }
            aggregator.clear();
        }
        (cuts.len() - initial_cuts) as usize
    }

    pub(super) fn select_rows(
        &mut self,
        lp: &mut HighsLpRelaxation,
        aggregator: &HighsLpAggregator,
        transformed: &HighsTransformedLp,
        available_cuts: usize,
        cut_soft_limit: HighsInt,
        integral_columns: usize,
        nonheuristic_pivots: u64,
        tolerance: f64,
    ) -> Vec<TableauRow> {
        self.calls += 1;
        if !lp.solver().has_invert() || available_cuts > cut_soft_limit as usize {
            return Vec::new();
        }
        let solver = lp.solver();
        let num_columns = solver.get_lp().num_col_;
        let num_rows = solver.get_lp().num_row_;
        let solution = solver.get_solution();
        let mut candidates = Vec::new();
        for (basis_index, &variable) in solver.get_basic_variables_array().iter().enumerate() {
            if !transformed.is_integral(variable) {
                continue;
            }
            let value = if variable >= num_columns {
                solution.row_value[(variable - num_columns) as usize]
            } else {
                solution.col_value[variable as usize]
            };
            let fractional = fractionality(value).0;
            if fractional >= 1000.0 * tolerance {
                candidates.push((basis_index, fractional));
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        let maximum =
            (5_000 + self.calls * 50 + nonheuristic_pivots / 10).saturating_sub(self.tries);
        let maximum =
            maximum.min(200 + (num_rows as usize).min(integral_columns) as u64 / 10) as usize;
        if maximum == 0 {
            return Vec::new();
        }
        if candidates.len() > maximum {
            let edge = solver.get_dual_edge_weights();
            let score = |(index, fractional): (usize, f64)| {
                let score = edge.map_or(fractional, |weights| {
                    fractional * (1.0 - fractional) / weights[index]
                });
                (score, HighsHashHelpers::hash(&(self.tries + index as u64)))
            };
            pdqsort(&mut candidates, |&left, &right| score(left) > score(right));
            candidates.truncate(maximum);
        }
        self.tries += candidates.len() as u64;
        let mut inverse = HVector::default();
        inverse.setup(num_rows);
        let mut selected = Vec::new();
        for (basis_index, fractional) in candidates {
            if lp.sparse_basis_inverse_row(basis_index as HighsInt, &mut inverse) != HighsStatus::Ok
                || inverse.count == 1
            {
                continue;
            }
            let mut minimum = f64::INFINITY;
            let mut maximum: f64 = 0.0;
            let mut norm = 0.0;
            let mut weights = Vec::with_capacity(inverse.count as usize);
            for &row in &inverse.index[..inverse.count as usize] {
                let weight = inverse.array[row as usize];
                let scaled = aggregator.row_maximum_coefficient(row) * weight.abs();
                if scaled <= tolerance {
                    continue;
                }
                minimum = minimum.min(scaled);
                maximum = maximum.max(scaled);
                norm += scaled * scaled;
                weights.push((row, weight));
            }
            if weights.len() > 1 && maximum / minimum <= 1e4 {
                let score = fractional * (1.0 - fractional) / norm;
                if score > tolerance {
                    selected.push(TableauRow { weights, score });
                }
            }
        }
        pdqsort_branchless(&mut selected, |left, right| left.score > right.score);
        selected
    }
}
