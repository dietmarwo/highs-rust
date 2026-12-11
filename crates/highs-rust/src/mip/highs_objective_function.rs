//! Objective packing and integrality from HiGHS v1.16.1
//! HighsObjectiveFunction.cpp (MIT).

use crate::cxx::algo::partition;
use crate::lp_data::hconst::{HighsVarType, K_HIGHS_TINY};
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

pub struct HighsObjectiveFunction {
    columns: Vec<HighsInt>,
    costs: Vec<f64>,
    integral_columns: usize,
    binary_columns: usize,
    integral_scale: f64,
    offset: f64,
}

impl HighsObjectiveFunction {
    pub fn new(model: &HighsLp) -> Self {
        let mut columns: Vec<_> = (0..model.num_col_)
            .filter(|&j| model.col_cost_[j as usize] != 0.0)
            .collect();
        let integral_columns = partition(&mut columns, |&j| {
            model
                .integrality_
                .get(j as usize)
                .is_some_and(|&kind| kind != HighsVarType::Continuous)
        });
        let binary_columns = partition(&mut columns[..integral_columns], |&j| {
            let j = j as usize;
            model.col_lower_[j] == 0.0 && model.col_upper_[j] == 1.0
        });
        let costs = columns
            .iter()
            .map(|&j| model.col_cost_[j as usize])
            .collect();
        let integral_scale = if columns.is_empty() { 1.0 } else { 0.0 };
        Self {
            columns,
            costs,
            integral_columns,
            binary_columns,
            integral_scale,
            offset: model.offset_,
        }
    }

    pub fn check_integrality(&mut self, epsilon: f64) {
        if self.integral_columns != self.columns.len() || self.columns.is_empty() {
            return;
        }
        let scale = HighsIntegers::integral_scale(&self.costs, epsilon, epsilon);
        self.integral_scale = if scale * K_HIGHS_TINY > epsilon {
            0.0
        } else {
            scale
        };
    }

    pub fn columns(&self) -> &[HighsInt] {
        &self.columns
    }

    pub fn costs(&self) -> &[f64] {
        &self.costs
    }

    pub fn binary_count(&self) -> usize {
        self.binary_columns
    }

    pub fn integral_scale(&self) -> f64 {
        self.integral_scale
    }

    /// Upper limit in minimization coordinates, before the offset is applied.
    pub fn improving_limit(
        &self, incumbent: f64, absolute_gap: f64, relative_gap: f64,
        feasibility_tolerance: f64, epsilon: f64,
    ) -> f64 {
        let relative_decrease = relative_gap * (incumbent + self.offset).abs();
        let scale = self.integral_scale;
        if scale > 0.0 {
            let mut limit = (scale * incumbent - 0.5).floor() / scale;
            if relative_gap != 0.0 {
                limit = limit.min(incumbent - (relative_decrease * scale - epsilon).ceil() / scale);
            }
            if absolute_gap != 0.0 {
                limit = limit.min(incumbent - (absolute_gap * scale - epsilon).ceil() / scale);
            }
            limit + feasibility_tolerance
        } else {
            // IEEE 754 successor toward negative infinity, including zero.
            let previous = if incumbent.is_nan() || incumbent == f64::NEG_INFINITY {
                incumbent
            } else if incumbent == 0.0 {
                -f64::from_bits(1)
            } else if incumbent.is_sign_positive() {
                f64::from_bits(incumbent.to_bits() - 1)
            } else {
                f64::from_bits(incumbent.to_bits() + 1)
            };
            let mut limit = (incumbent - feasibility_tolerance).min(previous);
            if relative_gap != 0.0 {
                limit = limit.min(incumbent - relative_decrease);
            }
            if absolute_gap != 0.0 {
                limit = limit.min(incumbent - absolute_gap);
            }
            limit
        }
    }

    /// HiGHS shifts the cutoff passed to dual simplex to account for the
    /// objective lattice or the current MIP feasibility tolerance.
    pub fn lp_objective_limit(&self, cutoff: f64, mip_tolerance: f64) -> f64 {
        let margin = if self.integral_scale == 0.0 {
            (1000.0 * mip_tolerance).max(cutoff.abs() * K_HIGHS_TINY)
        } else {
            0.5 / self.integral_scale
        };
        cutoff + margin
    }
}
