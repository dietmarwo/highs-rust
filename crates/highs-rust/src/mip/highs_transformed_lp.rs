//! Simple-bound transformations from HighsTransformedLp.cpp (MIT).

use super::highs_cut_pool::HighsCutPool;
use super::highs_domain::BoundHistory;
use super::highs_implications::{HighsImplications, VarBound};
use super::highs_lp_relaxation::{HighsLpRelaxation, LpRow};
use super::highs_node_queue::HighsNodeQueue;
use crate::lp_data::hconst::HighsVarType;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::{fractionality, term_is_zero};

#[derive(Clone, Copy)]
struct Coordinate {
    lower: f64,
    upper: f64,
    lower_distance: f64,
    upper_distance: f64,
    simple_lower_distance: f64,
    simple_upper_distance: f64,
    integral: bool,
    variable_lower: Option<(HighsInt, VarBound)>,
    variable_upper: Option<(HighsInt, VarBound)>,
}

impl Coordinate {
    fn new((lower, upper): (f64, f64), point: f64, integral: bool, tolerance: f64) -> Self {
        let distance = |d| if d <= tolerance { 0.0 } else { d };
        Self {
            lower,
            upper,
            lower_distance: distance(point - lower),
            upper_distance: distance(upper - point),
            simple_lower_distance: distance(point - lower),
            simple_upper_distance: distance(upper - point),
            integral,
            variable_lower: None,
            variable_upper: None,
        }
    }

    fn nearest_upper(self, coefficient: f64, tolerance: f64) -> bool {
        if self.lower_distance < self.upper_distance - tolerance {
            false
        } else if self.upper_distance < self.lower_distance - tolerance {
            true
        } else {
            coefficient <= 0.0
        }
    }

    fn flexible_integral(self) -> bool {
        self.integral && self.upper - self.lower > 1.5
            && self.lower_distance.min(self.upper_distance) == 0.0
            && self.simple_lower_distance > 0.0 && self.simple_upper_distance > 0.0
            && (self.variable_lower.is_some() || self.variable_upper.is_some())
    }

    fn bound_choice(self, coefficient: f64, tolerance: f64) -> BoundChoice {
        if self.integral {
            if !self.flexible_integral() {
                return BoundChoice::Simple(self.nearest_upper(coefficient, tolerance));
            }
            let upper = self.variable_lower.is_none()
                || (self.variable_upper.is_some() && (self.upper_distance < self.lower_distance - tolerance
                    || (self.lower_distance >= self.upper_distance - tolerance && coefficient > 0.0)));
            return BoundChoice::Variable(upper);
        }
        let upper = self.nearest_upper(coefficient, tolerance);
        let variable = if upper {
            self.variable_upper.is_some() && (coefficient < 0.0
                || self.simple_upper_distance > self.upper_distance + tolerance)
        } else {
            self.variable_lower.is_some() && (coefficient > 0.0
                || self.simple_lower_distance > self.lower_distance + tolerance)
        };
        if variable { BoundChoice::Variable(upper) } else { BoundChoice::Simple(upper) }
    }
}

#[derive(Clone, Copy)]
enum BoundChoice {
    Simple(bool),
    Variable(bool),
}

pub struct TransformedRow {
    pub columns: Vec<HighsInt>,
    pub coefficients: Vec<f64>,
    pub upper: Vec<f64>,
    pub point: Vec<f64>,
    pub rhs: f64,
    pub integers_positive: bool,
}

/// Transforms a frozen relaxation with simple and implied variable bounds.
pub struct HighsTransformedLp {
    matrix: HighsSparseMatrix,
    coordinates: Vec<Coordinate>,
    bound_choices: Vec<Option<BoundChoice>>,
    sum: HighsSparseVectorSum,
    epsilon: f64,
    tolerance: f64,
}

impl HighsTransformedLp {
    pub fn from_simple_bounds(
        lp: &HighsLpRelaxation,
        domain: &BoundHistory<'_>,
        cuts: &HighsCutPool,
        implications: &HighsImplications,
        epsilon: f64,
    ) -> Option<Self> {
        if implications.num_var_bounds() != 0 {
            return None;
        }
        Self::new(lp, domain, cuts, epsilon)
    }

    pub fn from_variable_bounds(
        lp: &HighsLpRelaxation,
        domain: &BoundHistory<'_>,
        cuts: &HighsCutPool,
        implications: &HighsImplications,
        queue: &HighsNodeQueue,
        epsilon: f64,
    ) -> Option<Self> {
        let mut result = Self::new(lp, domain, cuts, epsilon)?;
        let solution = lp.solver().get_solution();
        let tolerance = result.tolerance;
        for col in 0..result.matrix.num_col_ {
            let coordinate = &mut result.coordinates[col as usize];
            if coordinate.lower == coordinate.upper {
                continue;
            }
            let value = solution.col_value[col as usize];
            let simple_distance = coordinate.simple_lower_distance.min(coordinate.simple_upper_distance);
            if coordinate.integral && (simple_distance == 0.0 || fractionality(value).0 >= tolerance) {
                continue;
            }
            let (mut lower, mut upper) = (coordinate.lower, coordinate.upper);
            let vlb = implications.best_variable_bound(col, false, solution, &mut lower, domain, queue)
                .filter(|&(_, bound)| bound.min_value() >= coordinate.lower - tolerance);
            let vub = implications.best_variable_bound(col, true, solution, &mut upper, domain, queue)
                .filter(|&(_, bound)| bound.max_value() <= coordinate.upper + tolerance);
            let lower_distance = if vlb.is_none() { coordinate.simple_lower_distance }
                else if value - lower <= tolerance { 0.0 } else { value - lower };
            let upper_distance = if vub.is_none() { coordinate.simple_upper_distance }
                else if upper - value <= tolerance { 0.0 } else { upper - value };
            if !coordinate.integral || lower_distance.min(upper_distance) <= simple_distance + tolerance {
                coordinate.variable_lower = vlb;
                coordinate.variable_upper = vub;
                coordinate.lower_distance = lower_distance;
                coordinate.upper_distance = upper_distance;
            }
        }
        Some(result)
    }

    fn new(
        lp: &HighsLpRelaxation, domain: &BoundHistory<'_>, cuts: &HighsCutPool, epsilon: f64,
    ) -> Option<Self> {
        let solver = lp.solver();
        let solution = solver.get_solution();
        if !solution.value_valid {
            return None;
        }
        let tolerance = domain.feasibility_tolerance();
        let (lo, hi) = domain.bounds();
        let ncol = solver.get_lp().num_col_;
        let mut matrix = HighsSparseMatrix::default();
        matrix.create_rowwise(&solver.get_lp().a_matrix_);
        let mut coordinates = Vec::with_capacity(ncol as usize + lp.rows().len());
        for col in 0..ncol {
            let i = col as usize;
            coordinates.push(Coordinate::new(
                (lo[i], hi[i]),
                solution.col_value[i],
                domain.variable_type(col) != HighsVarType::Continuous,
                tolerance,
            ));
        }
        for (row, &origin) in lp.rows().iter().enumerate() {
            let start = matrix.start_[row] as usize;
            let end = matrix.start_[row + 1] as usize;
            let integral = match origin {
                LpRow::Model(_) => (start..end).all(|entry| {
                    coordinates[matrix.index_[entry] as usize].integral
                        && fractionality(matrix.value_[entry]).0 <= epsilon
                }),
                LpRow::Cut { pool: 0, index } => cuts.row_is_integral(index),
                LpRow::Cut { .. } => return None,
            };
            coordinates.push(Coordinate::new(
                lp.slack_bounds(row as HighsInt, domain, cuts)?,
                solution.row_value[row],
                integral,
                tolerance,
            ));
        }
        Some(Self {
            matrix,
            bound_choices: vec![None; coordinates.len()],
            sum: HighsSparseVectorSum::new(coordinates.len() as HighsInt),
            coordinates,
            epsilon,
            tolerance,
        })
    }

    pub fn reset_bound_choices(&mut self) {
        self.bound_choices.fill(None);
    }

    pub(crate) fn is_integral(&self, column: HighsInt) -> bool {
        self.coordinates[column as usize].integral
    }

    pub(crate) fn bound_distance(&self, column: HighsInt) -> f64 {
        let coordinate = self.coordinates[column as usize];
        coordinate.lower_distance.min(coordinate.upper_distance)
    }

    pub(crate) fn row(&self, row: usize) -> (&[HighsInt], &[f64]) {
        let entries = self.matrix.start_[row] as usize..self.matrix.start_[row + 1] as usize;
        (&self.matrix.index_[entries.clone()], &self.matrix.value_[entries])
    }

    pub fn transform(
        &mut self,
        mut columns: Vec<HighsInt>,
        mut coefficients: Vec<f64>,
        rhs: f64,
        mut integers_positive: bool,
        same_bounds: bool,
    ) -> Option<TransformedRow> {
        assert_eq!(columns.len(), coefficients.len());
        let mut rhs = HighsCDouble::from(rhs);
        let mut position = 0;
        while position < columns.len() {
            let col = columns[position] as usize;
            let c = self.coordinates[col];
            let coefficient = coefficients[position];
            if c.upper - c.lower < self.epsilon {
                rhs -= c.lower.min(c.upper) * coefficient;
            } else {
                if c.lower == f64::NEG_INFINITY && c.upper == f64::INFINITY {
                    self.sum.clear();
                    return None;
                }
                let old = self.bound_choices[col];
                let choice = if let Some(old) = old.filter(|_| same_bounds) {
                    if c.integral && !c.flexible_integral() {
                        position += 1;
                        continue;
                    }
                    match old {
                        BoundChoice::Simple(_) if c.lower_distance < c.upper_distance && coefficient > 0.0 => BoundChoice::Simple(false),
                        BoundChoice::Simple(_) if c.upper_distance < c.lower_distance && coefficient < 0.0 => BoundChoice::Simple(true),
                        _ => old,
                    }
                } else {
                    c.bound_choice(coefficient, self.tolerance)
                };
                self.bound_choices[col] = Some(choice);
                let (upper, relax) = match choice {
                    BoundChoice::Simple(upper) => {
                        if c.integral && !c.flexible_integral() {
                            position += 1;
                            continue;
                        }
                        (upper, if upper { coefficient < 0.0 } else { coefficient > 0.0 })
                    }
                    BoundChoice::Variable(upper) => {
                        let (binary, bound) = if upper { c.variable_upper } else { c.variable_lower }.unwrap();
                        rhs -= bound.constant * coefficient;
                        self.sum.add(binary, coefficient * bound.coef);
                        if upper {
                            coefficients[position] = -coefficient;
                        }
                        (upper, coefficients[position] > 0.0)
                    }
                };
                if !relax {
                    position += 1;
                    continue;
                }
                if matches!(choice, BoundChoice::Simple(_)) {
                    rhs -= if upper { c.upper } else { c.lower } * coefficient;
                }
                self.bound_choices[col] = old;
            }
            columns.swap_remove(position);
            coefficients.swap_remove(position);
        }

        if !self.sum.get_nonzeros().is_empty() {
            for (&col, &value) in columns.iter().zip(&coefficients) {
                if value != 0.0 {
                    self.sum.add(col, value);
                }
            }
            self.sum.cleanup(|col, value| {
                let c = self.coordinates[col as usize];
                term_is_zero(value, c.lower, c.upper, self.epsilon)
            });
            columns = self.sum.get_nonzeros().to_vec();
            coefficients = columns.iter().map(|&col| self.sum.get_value(col)).collect();
            self.sum.clear();
        }

        for (&col, &coefficient) in columns.iter().zip(&coefficients) {
            let col = col as usize;
            let c = self.coordinates[col];
            let choice = self.bound_choices[col];
            if ((same_bounds || !c.integral) && choice.is_some())
                || matches!(choice, Some(BoundChoice::Variable(_)))
            {
                continue;
            }
            let upper = if integers_positive {
                !((c.lower.is_finite() && coefficient > 0.0) || c.upper == f64::INFINITY)
            } else {
                c.upper_distance <= c.lower_distance
            };
            self.bound_choices[col] = Some(BoundChoice::Simple(upper));
        }
        let mut upper = Vec::with_capacity(columns.len());
        let mut point = Vec::with_capacity(columns.len());
        for (&col, coefficient) in columns.iter().zip(&mut coefficients) {
            let c = self.coordinates[col as usize];
            match self.bound_choices[col as usize]? {
                BoundChoice::Simple(true) => {
                    rhs -= c.upper * *coefficient;
                    *coefficient = -*coefficient;
                    point.push(c.upper_distance);
                }
                BoundChoice::Simple(false) => {
                    rhs -= c.lower * *coefficient;
                    point.push(c.lower_distance);
                }
                BoundChoice::Variable(upper) => {
                    point.push(if upper { c.upper_distance } else { c.lower_distance });
                }
            }
            upper.push(c.upper - c.lower);
            if c.integral {
                integers_positive &= *coefficient > 0.0;
            }
        }
        let rhs = f64::from(rhs);
        if columns.is_empty() && rhs >= -self.tolerance {
            return None;
        }
        Some(TransformedRow {
            columns,
            coefficients,
            rhs,
            upper,
            point,
            integers_positive,
        })
    }

    pub fn untransform(
        &mut self,
        columns: &[HighsInt],
        coefficients: &[f64],
        rhs: f64,
        integral: bool,
    ) -> Option<(Vec<HighsInt>, Vec<f64>, f64)> {
        assert_eq!(columns.len(), coefficients.len());
        let mut rhs = HighsCDouble::from(rhs);
        let ncol = self.matrix.num_col_;
        for (&col, &coefficient) in columns.iter().zip(coefficients) {
            if coefficient == 0.0 {
                continue;
            }
            let c = self.coordinates[col as usize];
            let (value, bound) = match self.bound_choices[col as usize] {
                Some(BoundChoice::Simple(true)) => (-coefficient, c.upper),
                Some(BoundChoice::Simple(false)) => (coefficient, c.lower),
                Some(BoundChoice::Variable(upper)) => {
                    let (binary, bound) = if upper { c.variable_upper } else { c.variable_lower }.unwrap();
                    let value = if upper { -coefficient } else { coefficient };
                    rhs += value * bound.constant;
                    self.sum.add(binary, -value * bound.coef);
                    self.sum.add(col, value);
                    continue;
                }
                None => {
                    self.sum.clear();
                    return None;
                }
            };
            rhs += value * bound;
            if col < ncol {
                self.sum.add(col, value);
            } else {
                let row = (col - ncol) as usize;
                for entry in self.matrix.start_[row] as usize..self.matrix.start_[row + 1] as usize
                {
                    self.sum
                        .add(self.matrix.index_[entry], value * self.matrix.value_[entry]);
                }
            }
        }
        let mut abort = false;
        self.sum.cleanup(|col, value| {
            if integral {
                return value.abs() < 0.5;
            }
            let c = self.coordinates[col as usize];
            if term_is_zero(value, c.lower, c.upper, self.epsilon) {
                return true;
            }
            if value.abs() <= self.tolerance {
                let bound = if value > 0.0 { c.lower } else { c.upper };
                if bound.is_finite() {
                    rhs -= value * bound;
                } else {
                    abort = true;
                }
                return true;
            }
            false
        });
        if abort {
            self.sum.clear();
            return None;
        }
        let columns = self.sum.get_nonzeros().to_vec();
        let values = columns
            .iter()
            .map(|&col| {
                let value = self.sum.get_value(col);
                if integral {
                    value.round()
                } else {
                    value
                }
            })
            .collect();
        self.sum.clear();
        let rhs = f64::from(rhs);
        Some((columns, values, if integral { rhs.round() } else { rhs }))
    }
}
