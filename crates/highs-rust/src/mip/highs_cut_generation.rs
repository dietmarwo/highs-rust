//! Numeric cut postprocessing from HighsCutGeneration.cpp (MIT).

use super::highs_cmir::generate_cmir;
use super::highs_domain::BoundHistory;
use super::highs_lifted_cover::{
    separate_binary_cover, separate_mixed_binary_cover, separate_mixed_integer_cover,
};
use super::highs_transformed_lp::HighsTransformedLp;
use crate::cxx::math::{frexp, ldexp};
use crate::lp_data::hconst::{HighsVarType, K_HIGHS_INV_MACHEPS, K_HIGHS_I_INF};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_random::HighsRandom;

pub(crate) struct Cut {
    pub columns: Vec<HighsInt>,
    pub values: Vec<f64>,
    pub rhs: f64,
    pub integral: bool,
}

/// Choose between the applicable lifted cover and c-MIR for a transformed row.
pub(crate) fn generate_cut(
    transformed: &mut HighsTransformedLp,
    columns: Vec<HighsInt>,
    values: Vec<f64>,
    rhs: f64,
    num_columns: HighsInt,
    rng: &mut HighsRandom,
    tolerance: f64,
    epsilon: f64,
    only_initial_cmir_scale: bool,
) -> Option<Cut> {
    let mut row = transformed.transform(columns, values, rhs, true, false)?;
    if row.columns.is_empty() {
        return None;
    }
    let maximum = row
        .coefficients
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    let exponent = (-frexp(maximum).1).min(10);
    let mut rhs = HighsCDouble::from(row.rhs).ldexp(exponent);
    let threshold = 10.0 * tolerance;
    let mut integers = Vec::with_capacity(row.columns.len());
    let mut complemented = vec![false; row.columns.len()];
    let mut general = false;
    let mut unbounded = false;
    for (pos, value) in row.coefficients.iter_mut().enumerate() {
        *value = ldexp(*value, exponent);
        let upper = row.upper[pos];
        let integer = value.abs() > threshold && transformed.is_integral(row.columns[pos]);
        integers.push(integer);
        if integer {
            if upper.is_finite() && (*value * upper).abs() > K_HIGHS_INV_MACHEPS {
                return None;
            }
            general |= upper != 1.0;
            unbounded |= upper >= K_HIGHS_I_INF as f64;
        } else {
            if upper < 2.0 * row.point[pos] {
                complemented[pos] = true;
                rhs -= *value * upper;
                *value = -*value;
                row.point[pos] = upper - row.point[pos];
            }
            if *value > 0.0 || value.abs() * upper <= threshold {
                if *value < 0.0 {
                    if !upper.is_finite() {
                        return None;
                    }
                    rhs -= *value * upper;
                }
                *value = 0.0;
            }
        }
    }
    let maximum_length = 100 + (0.15 * num_columns as f64) as usize;
    let nonzeros = row.coefficients.iter().filter(|&&value| value != 0.0).count();
    if nonzeros > maximum_length {
        // Relax small coefficients that contribute almost nothing at this LP
        // point. Use a valid bound for the eliminated term in the inequality.
        let remove = nonzeros - maximum_length;
        let mut candidates: Vec<_> = row.coefficients.iter().enumerate().filter_map(|(pos, &value)| {
            let at_bound = if value > 0.0 {
                row.point[pos] <= tolerance
            } else {
                row.upper[pos].is_finite() && row.upper[pos] - row.point[pos] <= tolerance
            };
            (value != 0.0 && at_bound).then_some((value.abs(), pos))
        }).collect();
        if candidates.len() < remove {
            return None;
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, pos) in &candidates[..remove] {
            let value = std::mem::replace(&mut row.coefficients[pos], 0.0);
            if value < 0.0 {
                rhs -= value * row.upper[pos];
            }
        }
    }
    let max_activity = row.coefficients.iter().zip(&row.upper)
        .filter(|(value, _)| **value > 0.0)
        .fold(-tolerance, |activity, (&value, &upper)| activity + value * upper);
    if max_activity <= rhs {
        return None;
    }
    for pos in (0..row.columns.len()).rev() {
        if row.coefficients[pos] == 0.0 {
            row.columns.swap_remove(pos);
            row.coefficients.swap_remove(pos);
            row.upper.swap_remove(pos);
            row.point.swap_remove(pos);
            integers.swap_remove(pos);
            complemented.swap_remove(pos);
        }
    }
    if !unbounded && !row.integers_positive {
        for (pos, value) in row.coefficients.iter_mut().enumerate() {
            if *value < 0.0 && integers[pos] {
                let upper = row.upper[pos];
                complemented[pos] = true;
                rhs -= *value * upper;
                *value = -*value;
                row.point[pos] = upper - row.point[pos];
            }
        }
    }
    row.rhs = rhs.into();
    let scale = ldexp(1.0, exponent);
    let pure = !general && integers.iter().all(|&integer| integer);
    let cover = (!unbounded && row.rhs > threshold)
        .then(|| {
            let tie_seed = rng.integer();
            if pure {
                separate_binary_cover(&row, &integers, tie_seed, tolerance, epsilon)
            } else if general {
                separate_mixed_integer_cover(&row, &integers, tie_seed, tolerance)
            } else {
                separate_mixed_binary_cover(&row, &integers, tie_seed, tolerance, epsilon)
            }
        })
        .flatten();
    let minimum = cover.as_ref().map_or(0.0, |cut| cut.efficacy) + 10.0 * tolerance;
    let (mut values, rhs, integral) =
        if let Some(cut) = generate_cmir(&row, &integers, tolerance, scale, minimum, only_initial_cmir_scale) {
            (cut.coefficients, cut.rhs, false)
        } else {
            let cut = cover?;
            (cut.coefficients, cut.rhs, pure)
        };
    let mut rhs = HighsCDouble::from(rhs);
    for (pos, &flag) in complemented.iter().enumerate() {
        if flag && values[pos] != 0.0 {
            rhs -= row.upper[pos] * values[pos];
            values[pos] = -values[pos];
        }
    }
    let (columns, values, rhs) =
        transformed.untransform(&row.columns, &values, rhs.into(), false)?;
    Some(Cut {
        columns,
        values,
        rhs,
        integral,
    })
}

pub(crate) fn finalize_cut(
    columns: Vec<HighsInt>,
    values: Vec<f64>,
    rhs: f64,
    point: &[f64],
    domain: &BoundHistory<'_>,
    epsilon: f64,
    already_integral: bool,
) -> Option<Cut> {
    assert_eq!(columns.len(), values.len());
    let mut terms: Vec<_> = columns.into_iter().zip(values).collect();
    if terms
        .iter()
        .any(|&(col, value)| col < 0 || col as usize >= point.len() || !value.is_finite())
        || !rhs.is_finite()
    {
        return None;
    }
    let tolerance = domain.feasibility_tolerance();
    if already_integral {
        let mut values: Vec<_> = terms.iter().map(|(_, value)| *value).collect();
        let columns: Vec<_> = terms.iter().map(|(column, _)| *column).collect();
        let mut rhs = if rhs < 0.0 && rhs > -epsilon {
            0.0
        } else {
            rhs
        };
        check_violation(&columns, &values, rhs, point, tolerance)?;
        domain.tighten_coefficients(&columns, &mut values, &mut rhs);
        return Some(Cut {
            columns,
            values,
            rhs,
            integral: true,
        });
    }
    let mut rhs = HighsCDouble::from(if rhs < 0.0 && rhs > -epsilon {
        0.0
    } else {
        rhs
    });
    let maximum = terms
        .iter()
        .map(|(_, value)| value.abs())
        .fold(0.0, f64::max);
    let cutoff = 100.0 * tolerance * maximum.max(1e-3);
    let (lo, hi) = domain.bounds();
    let mut integer_support = true;
    for (col, value) in terms.iter_mut().rev() {
        if *value == 0.0 {
            continue;
        }
        let column = *col as usize;
        if value.abs() <= cutoff {
            let bound = if *value < 0.0 { hi[column] } else { lo[column] };
            if !bound.is_finite() {
                return None;
            }
            rhs -= bound * *value;
            *value = 0.0;
        } else {
            integer_support &= domain.variable_type(*col) != HighsVarType::Continuous;
        }
    }
    for i in (0..terms.len()).rev() {
        if terms[i].1 == 0.0 {
            terms.swap_remove(i);
        }
    }
    if terms.is_empty() {
        return None;
    }

    let (columns, mut values): (Vec<_>, Vec<_>) = terms.into_iter().unzip();
    let mut integral = false;
    let mut scale_anchor = maximum;
    if integer_support {
        let scale = HighsIntegers::integral_scale(&values, tolerance, epsilon);
        if scale != 0.0 && scale * maximum.max(1.0) <= (1_u64 << 52) as f64 {
            rhs.renormalize();
            rhs *= scale;
            let scaled_max = HighsIntegers::nearest_integer(maximum * scale) as f64;
            for (&col, value) in columns.iter().zip(&mut values) {
                let col = col as usize;
                let scaled = scale * HighsCDouble::from(*value);
                let rounded = HighsIntegers::nearest_integer(f64::from(scaled)) as f64;
                let delta = f64::from(scaled - rounded);
                let bound = if delta < 0.0 { hi[col] } else { lo[col] };
                if !bound.is_finite() {
                    return None;
                }
                rhs -= delta * bound;
                *value = rounded;
            }
            rhs = (rhs + tolerance).floor();
            integral = scale * scaled_max * tolerance < 0.5;
        }
        if !integral {
            scale_anchor = values
                .iter()
                .map(|value| value.abs())
                .fold(f64::INFINITY, f64::min);
        }
    }
    if !integral {
        let exponent = (-frexp(scale_anchor - epsilon).1).min(10);
        rhs = rhs.ldexp(exponent);
        for value in &mut values {
            *value = ldexp(*value, exponent);
        }
    }
    let mut rhs = f64::from(rhs);
    check_violation(&columns, &values, rhs, point, tolerance)?;
    domain.tighten_coefficients(&columns, &mut values, &mut rhs);
    Some(Cut {
        columns,
        values,
        rhs,
        integral,
    })
}

fn check_violation(
    columns: &[HighsInt],
    values: &[f64],
    rhs: f64,
    point: &[f64],
    tolerance: f64,
) -> Option<()> {
    let mut violation = HighsCDouble::from(-rhs);
    for (&col, &value) in columns.iter().zip(values) {
        violation += point[col as usize] * value;
    }
    (!columns.is_empty() && violation > 10.0 * tolerance).then_some(())
}
