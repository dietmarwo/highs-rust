//! Network path aggregation and path mixing from HiGHS v1.16.1 (MIT).

use super::highs_cut_generation::Cut;
use super::highs_domain::BoundHistory;
use super::highs_lp_aggregator::HighsLpAggregator;
use super::highs_lp_relaxation::HighsLpRelaxation;
use super::highs_transformed_lp::{HighsTransformedLp, TransformedRow};
use crate::lp_data::hconst::{HighsVarType, K_HIGHS_TINY};
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

type RowTerms = (Vec<HighsInt>, Vec<f64>);
type Arc = (HighsInt, f64);
type Candidate<'a> = (f64, f64, &'a [Arc]);
const MAX_PATH: usize = 6;

#[derive(Clone, Copy, PartialEq)]
enum RowSide {
    Inactive,
    Equality,
    Lower,
    Upper,
}

#[derive(Default)]
struct ColumnArcs {
    substitution: Option<Arc>,
    incoming: Vec<Arc>,
    outgoing: Vec<Arc>,
}

pub(super) struct PathArcs {
    columns: Vec<ColumnArcs>,
    sides: Vec<RowSide>,
    dual: Vec<f64>,
}

impl PathArcs {
    pub(super) fn new(
        relaxation: &HighsLpRelaxation,
        model: &HighsLp,
        transformed: &HighsTransformedLp,
        tolerance: f64,
    ) -> Self {
        let lp = relaxation.solver().get_lp();
        let solution = relaxation.solver().get_solution();
        let mut sides: Vec<_> = (0..lp.num_row_ as usize)
            .map(|row| {
                let lower = lp.row_lower_[row];
                let upper = lp.row_upper_[row];
                let value = solution.row_value[row];
                if lower == upper {
                    RowSide::Equality
                } else if value - lower > tolerance && upper - value > tolerance {
                    RowSide::Inactive
                } else if value - lower < upper - value {
                    RowSide::Lower
                } else {
                    RowSide::Upper
                }
            })
            .collect();
        let mut continuous = vec![0; sides.len()];
        let mut columns: Vec<_> = (0..lp.num_col_).map(|_| ColumnArcs::default()).collect();
        let matrix = &lp.a_matrix_;
        let eligible = |col: HighsInt| {
            model.integrality_[col as usize] == HighsVarType::Continuous
                && transformed.bound_distance(col) > 0.0
        };
        for col in (0..lp.num_col_).filter(|&col| eligible(col)) {
            let col = col as usize;
            for pos in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                continuous[matrix.index_[pos] as usize] += 1;
            }
        }
        for (row, side) in sides.iter_mut().enumerate() {
            if *side != RowSide::Equality || continuous[row] != 1 {
                continue;
            }
            let (indices, values) = transformed.row(row);
            let (&col, &value) = indices
                .iter()
                .zip(values)
                .find(|&(&col, _)| eligible(col))
                .expect("row with one eligible continuous column");
            if columns[col as usize].substitution.is_none() {
                columns[col as usize].substitution = Some((row as HighsInt, value));
                *side = RowSide::Inactive;
            }
        }
        for col in (0..lp.num_col_).filter(|&col| eligible(col)) {
            let index = col as usize;
            let arcs = &mut columns[index];
            if arcs.substitution.is_some() {
                continue;
            }
            for pos in matrix.start_[index] as usize..matrix.start_[index + 1] as usize {
                let row = matrix.index_[pos];
                let value = matrix.value_[pos];
                let side = sides[row as usize];
                if side == RowSide::Equality
                    || (side == RowSide::Lower && value > 0.0)
                    || (side == RowSide::Upper && value < 0.0)
                {
                    arcs.incoming.push((row, value));
                }
                if side == RowSide::Equality
                    || (side == RowSide::Lower && value < 0.0)
                    || (side == RowSide::Upper && value > 0.0)
                {
                    arcs.outgoing.push((row, value));
                }
            }
        }
        Self {
            columns,
            sides,
            dual: solution.row_dual.clone(),
        }
    }

    pub(super) fn start_rows(&self, epsilon: f64) -> impl Iterator<Item = (HighsInt, f64)> + '_ {
        self.sides
            .iter()
            .enumerate()
            .filter_map(move |(row, side)| {
                let sign = match side {
                    RowSide::Inactive => return None,
                    RowSide::Lower => -1.0,
                    RowSide::Equality if self.dual[row] > epsilon => -1.0,
                    _ => 1.0,
                };
                Some((row as HighsInt, sign))
            })
    }

    /// Walk both orientations where possible. `submit` owns the current LP
    /// domain and applies selected cuts using the same transformation.
    pub(super) fn separate<'a>(
        &self,
        aggregator: &mut HighsLpAggregator,
        transformed: &mut HighsTransformedLp,
        rng: &mut HighsRandom,
        domain: &mut BoundHistory<'a>,
        epsilon: f64,
        mut submit: impl FnMut(
            &mut BoundHistory<'a>,
            &mut HighsTransformedLp,
            RowTerms,
            Option<f64>,
        ) -> bool,
    ) {
        let tolerance = domain.feasibility_tolerance();
        let mut history = Vec::with_capacity(MAX_PATH);
        let mut path = Vec::with_capacity(MAX_PATH);
        for (start, orientation) in self.start_rows(epsilon) {
            for sign in [orientation, -orientation] {
                let mut try_other_direction = false;
                aggregator.clear();
                aggregator.add_row(start, sign);
                history.clear();
                path.clear();
                path.push(start);
                while path.len() < MAX_PATH {
                    if domain.infeasible() {
                        return;
                    }
                    let (lower, upper) = domain.bounds();
                    let row = aggregator.aggregation(lower, upper, epsilon, false);
                    let mut made_substitution = false;
                    let mut negative: Option<Candidate<'_>> = None;
                    let mut positive: Option<Candidate<'_>> = None;
                    for (&col, &coefficient) in row.0.iter().zip(&row.1) {
                        if col as usize >= self.columns.len()
                            || transformed.is_integral(col)
                            || transformed.bound_distance(col) == 0.0
                        {
                            continue;
                        }
                        let arcs = &self.columns[col as usize];
                        if let Some((equation, pivot)) = arcs.substitution {
                            aggregator.add_row(equation, -coefficient / pivot);
                            made_substitution = true;
                            continue;
                        }
                        if made_substitution {
                            continue;
                        }
                        let (same, other, best) = if coefficient < 0.0 {
                            (&arcs.outgoing, &arcs.incoming, &mut negative)
                        } else {
                            (&arcs.incoming, &arcs.outgoing, &mut positive)
                        };
                        if path.len() == 1 && same.iter().any(|&(row, _)| row != start) {
                            try_other_direction = true;
                        }
                        if other.iter().all(|&(row, _)| path.contains(&row)) {
                            continue;
                        }
                        let distance = transformed.bound_distance(col);
                        if best
                            .as_ref()
                            .is_none_or(|&(old_distance, ..)| distance > old_distance)
                        {
                            *best = Some((distance, coefficient, other));
                        }
                    }
                    if made_substitution {
                        continue;
                    }
                    let first = submit(domain, transformed, row, None);
                    let (lower, upper) = domain.bounds();
                    let reverse = aggregator.aggregation(lower, upper, epsilon, true);
                    if !history.is_empty() || negative.is_some() || positive.is_some() {
                        history.push(reverse.clone());
                    }
                    let second = submit(domain, transformed, reverse, None);
                    if first || second || (negative.is_none() && positive.is_none()) {
                        break;
                    }
                    let choose = |(_, value, arcs): Candidate<'_>,
                                  rng: &mut HighsRandom| {
                        let start = rng.integer_sup(arcs.len() as HighsInt) as usize;
                        arcs[start..]
                            .iter()
                            .chain(&arcs[..start])
                            .find_map(|&(row, pivot)| {
                                let weight = -value / pivot;
                                (!path.contains(&row)
                                    && (tolerance..=1.0 / tolerance).contains(&weight.abs()))
                                .then_some((row, weight))
                            })
                    };
                    let next = match (negative, positive) {
                        (Some(out), Some(incoming)) if out.0 >= incoming.0 - tolerance => {
                            choose(out, rng).or_else(|| choose(incoming, rng))
                        }
                        (_, Some(incoming)) => choose(incoming, rng),
                        (Some(out), None) => choose(out, rng),
                        _ => None,
                    };
                    let Some((row, weight)) = next else { break };
                    path.push(row);
                    aggregator.add_row(row, weight);
                }
                if history.len() > 1 {
                    if let Some(cut) = mix_path(transformed, &mut history, tolerance, epsilon) {
                        submit(
                            domain,
                            transformed,
                            (cut.columns, cut.values),
                            Some(cut.rhs),
                        );
                    }
                }
                if !try_other_direction {
                    break;
                }
            }
        }
        aggregator.clear();
    }
}

#[derive(Default)]
struct MixingTerm {
    point: f64,
    integral: bool,
    value: f64,
    largest_fraction: f64,
    down_sum: HighsCDouble,
    fraction_sum: HighsCDouble,
}

fn mix_path(
    transformed: &mut HighsTransformedLp,
    history: &mut Vec<RowTerms>,
    tolerance: f64,
    epsilon: f64,
) -> Option<Cut> {
    transformed.reset_bound_choices();
    let mut terms = Vec::new();
    let mut columns = Vec::new();
    let mut positions = crate::util::highs_hash::HighsHashTable::<HighsInt, usize>::new();
    let mut path: Vec<TransformedRow> = Vec::with_capacity(history.len());
    let mut delta = 1.0_f64;
    for (indices, values) in history.drain(..) {
        let Some(mut row) = transformed.transform(indices, values, 0.0, false, true) else {
            break;
        };
        if let Some(previous) = path.last() {
            if row.rhs >= previous.rhs - tolerance {
                break;
            }
        } else if row.rhs > K_HIGHS_TINY {
            break;
        } else if row.rhs >= -tolerance {
            row.rhs = 0.0;
        }
        delta = delta.max(row.rhs.abs());
        for ((&column, &coefficient), &point) in
            row.columns.iter().zip(&row.coefficients).zip(&row.point)
        {
            let integral = transformed.is_integral(column);
            if integral {
                delta = delta.max(coefficient.abs());
            }
            if positions.insert(column, columns.len()) {
                columns.push(column);
                terms.push(MixingTerm {
                    point,
                    integral,
                    ..MixingTerm::default()
                });
            }
        }
        path.push(row);
    }
    if path.len() < 2 {
        return None;
    }

    let delta = (delta + 1.0).log2().ceil().exp2();
    let scale = -1.0 / delta;
    let mut last = 0.0;
    let mut rhs = HighsCDouble::default();
    for (depth, row) in path.into_iter().enumerate() {
        let fraction = row.rhs * scale;
        let difference = HighsCDouble::from(fraction) - last;
        rhs += difference;
        for (column, coefficient) in row.columns.into_iter().zip(row.coefficients) {
            let term = &mut terms[*positions.find(&column).unwrap()];
            let value = coefficient * scale;
            if term.integral {
                let down = value.floor();
                term.largest_fraction = term.largest_fraction.max(value - down);
                term.down_sum += difference * down;
                term.fraction_sum += difference;
                term.value = f64::from(
                    term.down_sum
                        + if term.fraction_sum < term.largest_fraction {
                            term.fraction_sum
                        } else {
                            HighsCDouble::from(term.largest_fraction)
                        },
                );
            } else {
                term.value = term.value.max(value);
            }
        }
        if depth > 0 {
            let mut violation = f64::from(rhs);
            for term in &terms {
                violation -= term.point * term.value;
            }
            if violation * delta > 10.0 * tolerance {
                let mut values: Vec<_> =
                    terms.into_iter().map(|term| -delta * term.value).collect();
                for at in (0..values.len()).rev() {
                    if values[at].abs() <= epsilon {
                        values.swap_remove(at);
                        columns.swap_remove(at);
                    }
                }
                let (columns, values, rhs) =
                    transformed.untransform(&columns, &values, -delta * f64::from(rhs), false)?;
                return Some(Cut {
                    columns,
                    values,
                    rhs,
                    integral: false,
                });
            }
        }
        last = fraction;
    }
    None
}
