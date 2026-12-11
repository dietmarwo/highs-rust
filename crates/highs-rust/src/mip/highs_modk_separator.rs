//! Serial modular cuts from HiGHS v1.16.1 HighsModkSeparator.cpp (MIT).

use std::collections::HashSet;

use super::highs_gfk_solve::HighsGfkSolve;
use super::highs_lp_relaxation::HighsLpRelaxation;
use super::highs_transformed_lp::HighsTransformedLp;
use crate::lp_data::hconst::HighsVarType;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

pub(super) struct ModkSystem {
    num_col: HighsInt,
    values: Vec<i64>,
    indices: Vec<HighsInt>,
    starts: Vec<HighsInt>,
    rows: Vec<(HighsInt, f64)>,
}

impl ModkSystem {
    pub(super) fn from_relaxation(
        relaxation: &HighsLpRelaxation,
        model: &HighsLp,
        transformed: &mut HighsTransformedLp,
        tolerance: f64,
        epsilon: f64,
    ) -> Option<Self> {
        let lp = relaxation.solver().get_lp();
        let solution = relaxation.solver().get_solution();
        let mut skip_row = vec![false; lp.num_row_ as usize];
        let matrix = &lp.a_matrix_;
        for (column, &kind) in model.integrality_.iter().enumerate() {
            if kind == HighsVarType::Continuous && transformed.bound_distance(column as _) != 0.0 {
                let entries = matrix.start_[column] as usize..matrix.start_[column + 1] as usize;
                for &row in &matrix.index_[entries] {
                    skip_row[row as usize] = true;
                }
            }
        }

        let mut system = Self {
            num_col: lp.num_col_,
            values: Vec::with_capacity(matrix.value_.len() + skip_row.len()),
            indices: Vec::with_capacity(matrix.value_.len() + skip_row.len()),
            starts: vec![0],
            rows: Vec::new(),
        };
        let maximum_length = (1000.0 + 0.1 * lp.num_col_ as f64) as usize;
        let mut has_nonzero_rhs = false;
        let mut scale_values = Vec::new();
        for (row, skip) in skip_row.into_iter().enumerate() {
            if skip {
                continue;
            }
            let activity = solution.row_value[row];
            let (sign, rhs) = if lp.row_upper_[row] - activity <= tolerance {
                (1.0, lp.row_upper_[row])
            } else if activity - lp.row_lower_[row] <= tolerance {
                (-1.0, -lp.row_lower_[row])
            } else {
                continue;
            };
            let (columns, coefficients) = transformed.row(row);
            let Some(base) = transformed.transform(
                columns.to_vec(),
                coefficients.iter().map(|&a| sign * a).collect(),
                rhs,
                false,
                true,
            ) else {
                continue;
            };
            let support = base.columns.iter().zip(&base.coefficients).zip(&base.point);
            let integral_support = support
                .clone()
                .filter(|&((&col, _), &point)| point > tolerance && transformed.is_integral(col));
            if base.columns.len() > maximum_length {
                let integer_length = integral_support.clone().count();
                if integer_length > maximum_length
                    || (integer_length == 0 && base.rhs.abs() <= epsilon)
                {
                    continue;
                }
            }
            let integral_row = transformed.is_integral(lp.num_col_ + row as HighsInt);
            let scale = if integral_row {
                1.0
            } else {
                scale_values.clear();
                scale_values.extend(integral_support.map(|((_, &value), _)| value));
                if base.rhs.abs() > epsilon {
                    scale_values.push(-base.rhs);
                }
                if scale_values.is_empty() {
                    continue;
                }
                let scale = HighsIntegers::integral_scale(&scale_values, tolerance, epsilon);
                if scale == 0.0 || scale > 1e6 {
                    continue;
                }
                scale
            };
            for ((&column, &value), &point) in support {
                if point > tolerance && (integral_row || transformed.is_integral(column)) {
                    system.indices.push(column);
                    system
                        .values
                        .push(HighsIntegers::nearest_integer(scale * value));
                }
            }
            let rhs = HighsIntegers::nearest_integer(scale * base.rhs);
            has_nonzero_rhs |= rhs != 0;
            system.indices.push(lp.num_col_);
            system.values.push(rhs);
            system.starts.push(system.values.len() as HighsInt);
            system.rows.push((row as HighsInt, scale));
        }
        has_nonzero_rhs.then_some(system)
    }

    pub(super) fn separate(&self, mut generate: impl FnMut(&[(HighsInt, f64)], bool) -> bool) {
        if !self.separate_prime::<2>(&mut generate)
            && !self.separate_prime::<3>(&mut generate)
            && !self.separate_prime::<5>(&mut generate)
        {
            self.separate_prime::<7>(&mut generate);
        }
    }

    fn separate_prime<const K: u32>(
        &self,
        generate: &mut impl FnMut(&[(HighsInt, f64)], bool) -> bool,
    ) -> bool {
        let mut system = HighsGfkSolve::default();
        system.from_csc::<K, 1>(&self.values, &self.indices, &self.starts, self.num_col + 1);
        system.set_rhs::<K, 1>(self.num_col, 1, 0);
        let mut seen = HashSet::new();
        let mut terms = Vec::new();
        let mut added_cut = false;
        system.solve::<K, 1>(|weights, _| {
            if weights.is_empty() {
                return;
            }
            weights.sort_unstable_by_key(|entry| entry.index);
            if !seen.insert(
                weights
                    .iter()
                    .map(|entry| (entry.index, entry.weight))
                    .collect::<Vec<_>>(),
            ) {
                return;
            }
            for negate in [false, true] {
                terms.clear();
                terms.extend(weights.iter().map(|entry| {
                    let (row, scale) = self.rows[entry.index as usize];
                    let weight = entry.weight as u32;
                    let weight = if negate { weight } else { weight * (K - 1) % K };
                    (row, scale * (f64::from(weight) / f64::from(K)))
                }));
                added_cut |= generate(&terms, negate);
            }
        });
        added_cut
    }
}
