//! Lifted knapsack covers from HighsCutGeneration.cpp (MIT).

use super::highs_transformed_lp::TransformedRow;
use crate::cxx::algo::partition;
use crate::ext::pdqsort::{pdqsort, pdqsort_branchless};
use crate::util::highs_cdouble::{max, HighsCDouble};
use crate::util::highs_hash::{CxxPair, HighsHashHelpers};
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

pub(crate) struct LiftedCut {
    pub coefficients: Vec<f64>,
    pub rhs: f64,
    pub efficacy: f64,
}

fn determine_cover(
    row: &TransformedRow,
    integers: &[bool],
    tie_seed: HighsInt,
    tolerance: f64,
) -> Option<(Vec<usize>, HighsCDouble)> {
    if row.rhs <= 10.0 * tolerance {
        return None;
    }
    let mut cover: Vec<_> = (0..row.point.len())
        .filter(|&index| integers[index] && row.point[index] > tolerance)
        .collect();
    let fixed = partition(&mut cover, |&index| {
        row.point[index] >= row.upper[index] - tolerance
    });
    let mut weight = HighsCDouble::default();
    for &index in &cover[..fixed] {
        weight += row.coefficients[index] * row.upper[index];
    }
    let key = |pos: usize| HighsHashHelpers::hash(&CxxPair::new(row.columns[pos], tie_seed));
    pdqsort(&mut cover[fixed..], |&a, &b| {
        let (va, vb) = (row.coefficients[a], row.coefficients[b]);
        if row.upper[a] < 1.5 && row.upper[b] > 1.5 {
            return true;
        }
        if row.upper[a] > 1.5 && row.upper[b] < 1.5 {
            return false;
        }
        let left = row.point[a] * va;
        let right = row.point[b] * vb;
        if left > right + tolerance {
            true
        } else if left < right - tolerance {
            false
        } else if (va - vb).abs() <= tolerance {
            key(a) > key(b)
        } else {
            va > vb
        }
    });
    let threshold = (10.0 * tolerance).max(tolerance * row.rhs.abs());
    let mut size = fixed;
    while size < cover.len() && weight - row.rhs <= threshold {
        let i = cover[size];
        weight += row.coefficients[i] * row.upper[i];
        size += 1;
    }
    weight.renormalize();
    let excess = weight - row.rhs;
    if size == 0 || excess <= threshold {
        return None;
    }
    cover.truncate(size);
    pdqsort_branchless(&mut cover, |&a, &b| {
        row.coefficients[a] > row.coefficients[b]
    });
    Some((cover, excess))
}

pub(crate) fn separate_binary_cover(
    row: &TransformedRow,
    integers: &[bool],
    tie_seed: HighsInt,
    tolerance: f64,
    epsilon: f64,
) -> Option<LiftedCut> {
    let (cover, excess) = determine_cover(row, integers, tie_seed, tolerance)?;
    let size = cover.len();
    let mut anchor = HighsCDouble::from(row.coefficients[cover[0]]);
    let mut remaining = excess;
    for (count, &index) in cover.iter().enumerate().skip(1) {
        let gap = (anchor - row.coefficients[index]) * count as f64;
        if f64::from(gap) < f64::from(remaining) {
            anchor = row.coefficients[index].into();
            remaining -= gap;
        } else {
            anchor -= remaining * (1.0 / count as f64);
            remaining = 0.0.into();
            break;
        }
    }
    if remaining > 0.0 {
        anchor = HighsCDouble::from(row.rhs) / size as f64;
    }
    let anchor = f64::from(anchor);
    let mut low_weight_member = vec![false; row.point.len()];
    let mut large = 0;
    let mut sum = HighsCDouble::default();
    let mut cumulative = Vec::with_capacity(size);
    for &index in &cover {
        let weight = row.coefficients[index];
        sum += weight.min(anchor);
        cumulative.push(f64::from(sum));
        if weight > anchor + tolerance {
            large += 1;
        } else {
            low_weight_member[index] = true;
        }
    }
    let mut half_integral = false;
    let mut rhs = (size - 1) as f64;
    let mut coefficients = Vec::with_capacity(row.point.len());
    for (index, &weight) in row.coefficients.iter().enumerate() {
        if weight == 0.0 || low_weight_member[index] {
            coefficients.push(if weight == 0.0 { 0.0 } else { 1.0 });
            continue;
        }
        let quotient = weight / anchor;
        let rounded = (quotient + 0.5).floor() as usize;
        let half = rounded != 0
            && (quotient - rounded as f64).abs() * anchor.max(1.0) <= epsilon
            && rounded < large;
        half_integral |= half;
        let start = rounded.saturating_sub(1).min(size);
        let contribution =
            start + cumulative[start..].partition_point(|&sum| weight > sum + tolerance);
        coefficients.push(contribution as f64 + if half { 0.5 } else { 0.0 });
    }
    if half_integral {
        rhs *= 2.0;
        coefficients
            .iter_mut()
            .for_each(|coefficient| *coefficient *= 2.0);
    }
    evaluate_cut(row, coefficients, rhs, tolerance)
}

pub(crate) fn separate_mixed_binary_cover(
    row: &TransformedRow,
    integers: &[bool],
    tie_seed: HighsInt,
    tolerance: f64,
    epsilon: f64,
) -> Option<LiftedCut> {
    let (cover, excess) = determine_cover(row, integers, tie_seed, tolerance)?;
    let mut members = vec![false; row.columns.len()];
    for &index in &cover {
        members[index] = true;
    }
    let mut sum = HighsCDouble::default();
    let cumulative: Vec<f64> = cover
        .iter()
        .map(|&index| row.coefficients[index])
        .take_while(|&weight| weight - excess > epsilon)
        .map(|weight| {
            sum += weight;
            f64::from(sum)
        })
        .collect();
    if cumulative.is_empty() {
        return None;
    }
    let mut rhs = -excess;
    let mut coefficients = Vec::with_capacity(row.columns.len());
    for (index, &weight) in row.coefficients.iter().enumerate() {
        let lifted = if !integers[index] {
            weight.min(0.0)
        } else if members[index] {
            let value = weight.min(excess.into());
            rhs += value;
            value
        } else {
            let index = cumulative.partition_point(|&sum| weight > sum);
            if let Some(&sum) = cumulative.get(index) {
                if weight <= sum - excess {
                    f64::from(index as f64 * excess)
                } else {
                    f64::from((index + 1) as f64 * excess + (HighsCDouble::from(weight) - sum))
                }
            } else {
                f64::from(
                    index as f64 * excess + (HighsCDouble::from(weight) - cumulative[index - 1]),
                )
            }
        };
        coefficients.push(lifted);
    }
    evaluate_cut(row, coefficients, rhs.into(), tolerance)
}

pub(crate) fn separate_mixed_integer_cover(
    row: &TransformedRow,
    integers: &[bool],
    tie_seed: HighsInt,
    tolerance: f64,
) -> Option<LiftedCut> {
    let (mut cover, excess) = determine_cover(row, integers, tie_seed, tolerance)?;
    let mut members = vec![false; row.columns.len()];
    let mut weights = Vec::<HighsCDouble>::with_capacity(cover.len());
    let mut bounds = vec![HighsCDouble::default()];
    let mut activity = vec![HighsCDouble::default()];
    for &index in &cover {
        members[index] = true;
        let weight = HighsCDouble::from(row.coefficients[index]);
        let upper = row.upper[index];
        weights.push(weight);
        bounds.push(*bounds.last().expect("initial bound sum") + upper);
        activity.push(*activity.last().expect("initial activity sum") + weight * upper);
    }

    let mut best = None;
    let mut best_score = 0.0;
    let mut best_at_upper = true;
    for (pos, &index) in cover.iter().enumerate() {
        let (weight, upper) = (row.coefficients[index], row.upper[index]);
        let at_upper = row.point[index] >= upper - tolerance;
        let contribution = upper * weight;
        let mu = contribution - excess;
        if (at_upper && !best_at_upper)
            || mu <= 10.0 * tolerance
            || weight.abs() < 1000.0 * tolerance
        {
            continue;
        }
        let scaled = f64::from(mu / weight);
        if HighsIntegers::is_integral(scaled, tolerance) {
            continue;
        }
        let eta = scaled.ceil();
        let threshold = f64::from((HighsCDouble::from(upper) - eta + 1.0) * weight);
        let end = weights.partition_point(|&coefficient| coefficient >= threshold);
        let mut part = activity[end];
        if pos < end {
            part -= contribution;
        }
        let score = f64::from(part + eta * weight);
        if score > best_score || (!at_upper && best_at_upper) {
            best = Some((pos, end));
            best_score = score;
            best_at_upper = at_upper;
        }
    }

    let (pivot, end) = best?;
    let index = cover[pivot];
    let upper = row.upper[index];
    let weight = weights[pivot];
    let contribution = upper * weight;
    let mu = contribution - excess;
    let scaled = f64::from(mu / weight);
    let eta = scaled.ceil();
    let remainder = max(mu - scaled.floor() * weight, HighsCDouble::default());
    let shift = HighsCDouble::from(upper) - eta + 1.0;
    let threshold = shift * weight;
    let lower_step = (eta - upper - 0.5).floor() as i64;
    let upper_step = (upper - eta + 0.5).floor() as i64;
    let lift_scale = weight - remainder;

    weights.truncate(end);
    cover.truncate(end);
    bounds.truncate(end + 1);
    activity.truncate(end + 1);
    if pivot < end {
        weights.remove(pivot);
        cover.remove(pivot);
        bounds.remove(pivot + 1);
        activity.remove(pivot + 1);
        for pos in pivot + 1..end {
            bounds[pos] -= upper;
            activity[pos] -= contribution;
        }
    }
    let negative_lift = |value: f64| {
        let start = ((value / f64::from(weight)) as i64).min(-1);
        for step in (lower_step..=start).rev() {
            let step = step as f64;
            if value >= step * weight + remainder {
                return f64::from(value - (step + 1.0) * remainder);
            }
            if value >= step * weight {
                return f64::from(step * lift_scale);
            }
        }
        f64::from(lower_step as f64 * lift_scale)
    };
    let positive_lift = |value: f64| {
        for (pos, &index) in cover.iter().enumerate() {
            for upper in 0..=row.upper[index] as HighsInt {
                let part = activity[pos] + upper as f64 * weights[pos];
                let count = bounds[pos] + upper as f64;
                let next = part + weights[pos] - threshold;
                if value <= next {
                    return f64::from(count * shift * lift_scale);
                }
                let first = f64::from((value - next) / weight) as i64 - 1;
                for step in first..=upper_step {
                    let step = step as f64;
                    if value <= next + step * weight + remainder {
                        return f64::from((count * shift + step) * lift_scale);
                    }
                    if value <= next + (step + 1.0) * weight {
                        return f64::from(
                            count * shift * lift_scale + value - part - weights[pos] + threshold
                                - (step + 1.0) * remainder,
                        );
                    }
                }
            }
        }
        let part = activity[cover.len()];
        let count = bounds[cover.len()];
        let mut step = f64::from((value - part) / weight) as i64 - 1;
        loop {
            let offset = step as f64;
            if value <= part + offset * weight + remainder {
                return f64::from((count * shift + offset) * lift_scale);
            }
            if value <= part + (offset + 1.0) * weight {
                return f64::from(
                    count * shift * lift_scale + value - part - (offset + 1.0) * remainder,
                );
            }
            step += 1;
        }
    };
    let mut rhs = (HighsCDouble::from(upper) - eta) * remainder - excess;
    let coefficients = row
        .coefficients
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if !integers[index] {
                value.min(0.0)
            } else if members[index] {
                let value = -negative_lift(-value);
                rhs += value * row.upper[index];
                value
            } else {
                positive_lift(value)
            }
        })
        .collect();
    evaluate_cut(row, coefficients, rhs.into(), tolerance)
}

fn evaluate_cut(
    row: &TransformedRow,
    coefficients: Vec<f64>,
    rhs: f64,
    tolerance: f64,
) -> Option<LiftedCut> {
    let mut violation = -rhs;
    let mut squared_norm: f64 = 0.0;
    for (index, &coefficient) in coefficients.iter().enumerate() {
        let value = row.point[index];
        violation += coefficient * value;
        if (coefficient > 0.0 && value <= tolerance)
            || (coefficient < 0.0 && value >= row.upper[index] - tolerance)
        {
            continue;
        }
        squared_norm += coefficient * coefficient;
    }
    let efficacy = violation / squared_norm.sqrt();
    (efficacy > 10.0 * tolerance).then_some(LiftedCut {
        coefficients,
        rhs,
        efficacy,
    })
}
