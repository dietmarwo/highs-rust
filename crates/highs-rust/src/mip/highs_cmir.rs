//! Complemented mixed-integer rounding from HighsCutGeneration.cpp (MIT).

use super::highs_transformed_lp::TransformedRow;
use crate::lp_data::hconst::K_HIGHS_TINY;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_integers::HighsIntegers;

const MIN_FRACTION: f64 = 0.005;
const MAX_FRACTION: f64 = 0.995;

pub struct CmirCut {
    pub coefficients: Vec<f64>,
    pub rhs: f64,
    pub integral_support: bool,
}

struct CmirState<'a> {
    values: Vec<f64>,
    point: Vec<f64>,
    upper: &'a [f64],
    integers: Vec<usize>,
    complement: Vec<bool>,
    rhs: HighsCDouble,
    tolerance: f64,
}

impl CmirState<'_> {
    fn flip(&mut self, pos: usize) {
        self.complement[pos] = !self.complement[pos];
        self.point[pos] = self.upper[pos] - self.point[pos];
        self.rhs -= self.upper[pos] * self.values[pos];
        self.values[pos] = -self.values[pos];
    }

    fn contribution(&self, pos: usize, coefficient: f64, violation: &mut f64, norm: &mut f64) {
        *violation += coefficient * self.point[pos];
        if (coefficient > 0.0 && self.point[pos] <= self.tolerance)
            || (coefficient < 0.0 && self.point[pos] >= self.upper[pos] - self.tolerance)
        {
            return;
        }
        *norm += coefficient * coefficient;
    }

    fn efficacy(&self, delta: f64, continuous_value: f64, continuous_norm: f64) -> Option<f64> {
        let scale = 1.0 / delta;
        let rhs = f64::from(self.rhs) * scale;
        let rounded = rhs.floor();
        let fraction = rhs - rounded;
        if !(MIN_FRACTION..=MAX_FRACTION).contains(&fraction) {
            return None;
        }
        let inverse = 1.0 / (1.0 - fraction);
        let continuous_scale = scale * inverse;
        let mut norm = continuous_scale * continuous_scale * continuous_norm;
        let mut violation = continuous_scale * continuous_value - rounded;
        for &pos in &self.integers {
            let coefficient = self.values[pos] * scale;
            let down = (coefficient + K_HIGHS_TINY).floor();
            let fj = coefficient - down;
            let mir = down + f64::max(0.0, (fj - fraction) * inverse);
            self.contribution(pos, mir, &mut violation, &mut norm);
        }
        Some(violation / norm.sqrt())
    }
}

/// Generate a c-MIR candidate in the caller's transformed coordinates.
/// Its coordinates can then be lifted by the same LP transformation.
pub fn generate_cmir(
    row: &TransformedRow,
    integral: &[bool],
    tolerance: f64,
    initial_scale: f64,
    minimum_efficacy: f64,
    only_initial_scale: bool,
) -> Option<CmirCut> {
    assert_eq!(integral.len(), row.coefficients.len());
    assert_eq!(integral.len(), row.upper.len());
    assert_eq!(integral.len(), row.point.len());
    let mut state = CmirState {
        values: row.coefficients.clone(),
        point: row.point.clone(),
        upper: &row.upper,
        integers: Vec::new(),
        complement: vec![false; integral.len()],
        rhs: HighsCDouble::from(row.rhs),
        tolerance,
    };
    let mut continuous_value = 0.0;
    let mut continuous_norm = 0.0;
    let mut deltas = Vec::new();
    let mut maximum = 0.0_f64;
    for (pos, &integer) in integral.iter().enumerate() {
        if integer {
            state.integers.push(pos);
            if state.upper[pos] < 2.0 * state.point[pos] {
                state.flip(pos);
            }
            if !only_initial_scale && state.point[pos] > tolerance {
                let delta = state.values[pos].abs();
                if delta > 1e-4 && delta != maximum {
                    maximum = maximum.max(delta);
                    deltas.push(delta);
                }
            }
        } else {
            state.contribution(
                pos,
                state.values[pos],
                &mut continuous_value,
                &mut continuous_norm,
            );
        }
    }
    if continuous_norm == 0.0 && deltas.len() > 1 {
        let scale = HighsIntegers::integral_scale(&deltas, tolerance, K_HIGHS_TINY);
        if scale != 0.0 && scale <= 1e4 {
            let rhs = f64::from(state.rhs) * scale;
            if (MIN_FRACTION..=MAX_FRACTION).contains(&(rhs - rhs.floor())) {
                deltas.push(1.0 / scale);
            }
        }
    }

    let default_delta = 1.0_f64.min(initial_scale);
    deltas.push(default_delta);
    if !only_initial_scale {
        deltas.push(maximum + default_delta);
    }
    deltas.sort_unstable_by(f64::total_cmp);

    let mut best = None;
    let mut best_efficacy = minimum_efficacy;
    let mut previous = f64::NEG_INFINITY;
    for delta in deltas {
        if delta - previous <= 10.0 * tolerance || delta == 0.0 {
            continue;
        }
        previous = delta;
        if let Some(efficacy) = state.efficacy(delta, continuous_value, continuous_norm) {
            if efficacy > best_efficacy {
                best = Some(delta);
                best_efficacy = efficacy;
            }
        }
    }
    let mut delta = best?;
    if !only_initial_scale {
        for multiplier in [2.0, 4.0, 8.0] {
            let trial = delta * multiplier;
            if let Some(efficacy) = state.efficacy(trial, continuous_value, continuous_norm) {
                if efficacy > best_efficacy {
                    best_efficacy = efficacy;
                    delta = trial;
                }
            }
        }
    }

    for &pos in &state.integers.clone() {
        if !state.upper[pos].is_finite() || state.point[pos] <= tolerance {
            continue;
        }
        state.flip(pos);
        if let Some(efficacy) = state
            .efficacy(delta, continuous_value, continuous_norm)
            .filter(|&v| v > best_efficacy)
        {
            best_efficacy = efficacy;
        } else {
            state.flip(pos);
        }
    }

    let scale = HighsCDouble::from(1.0) / HighsCDouble::from(delta);
    let scaled_rhs = state.rhs * scale;
    let down_rhs = f64::from(scaled_rhs).floor();
    let fraction = scaled_rhs - down_rhs;
    let inverse = HighsCDouble::from(1.0) / (1.0 - fraction);
    state.rhs = (down_rhs * delta).into();
    let mut integral_support = true;
    for (pos, &integer) in integral.iter().enumerate() {
        let value = state.values[pos];
        if value == 0.0 {
            continue;
        }
        if integer {
            let scaled = scale * value;
            let down = f64::from(scaled + K_HIGHS_TINY).floor();
            let tail = scaled - down;
            let mut coefficient = HighsCDouble::from(down);
            if tail > fraction {
                coefficient += (tail - fraction) * inverse;
            }
            state.values[pos] = f64::from(coefficient * delta);
        } else if value > 0.0 {
            state.values[pos] = 0.0;
        } else {
            state.values[pos] = f64::from(value * inverse);
            integral_support = false;
        }
    }
    for pos in 0..state.complement.len() {
        if state.complement[pos] {
            state.flip(pos);
        }
    }
    Some(CmirCut {
        coefficients: state.values,
        rhs: state.rhs.into(),
        integral_support,
    })
}
