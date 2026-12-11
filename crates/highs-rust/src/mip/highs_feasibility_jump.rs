//! Feasibility Jump from HiGHS `feasibilityjump.hh` (MIT).

use crate::lp_data::hconst::HighsVarType;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

const ABSENT: usize = usize::MAX;

pub enum FeasibilityJumpResult {
    Feasible { point: Vec<f64>, effort: usize },
    NoPoint,
    InconsistentBounds,
}

struct OrderedSet {
    items: Vec<usize>,
    positions: Vec<usize>,
}

impl OrderedSet {
    fn new(size: usize) -> Self {
        Self {
            items: Vec::new(),
            positions: vec![ABSENT; size],
        }
    }

    fn update(&mut self, index: usize, present: bool) {
        let position = self.positions[index];
        if present && position == ABSENT {
            self.positions[index] = self.items.len();
            self.items.push(index);
        } else if !present && position != ABSENT {
            self.items.swap_remove(position);
            if let Some(&moved) = self.items.get(position) {
                self.positions[moved] = position;
            }
            self.positions[index] = ABSENT;
        }
    }
}

struct Constraint {
    row: usize,
    rhs: f64,
    upper: bool,
    lhs: f64,
    weight: f64,
}

impl Constraint {
    fn score(&self, lhs: f64) -> f64 {
        -if self.upper {
            (lhs - self.rhs).max(0.0)
        } else {
            (self.rhs - lhs).max(0.0)
        }
    }
}

struct Variable {
    lower: f64,
    upper: f64,
    integer: bool,
    cost: f64,
    constraints: Vec<(usize, f64)>,
}

#[derive(Clone, Copy, Default)]
struct Jump {
    value: f64,
    score: f64,
}

struct FeasibilityJump {
    matrix: HighsSparseMatrix,
    variables: Vec<Variable>,
    constraints: Vec<Constraint>,
    point: Vec<f64>,
    jumps: Vec<Jump>,
    good: OrderedSet,
    violated: OrderedSet,
    rng: MersenneTwister,
    thresholds: Vec<(f64, f64)>,
    epsilon: f64,
    tolerance: f64,
    effort: usize,
    objective: f64,
    objective_weight: f64,
    weight_increment: f64,
}

impl FeasibilityJump {
    fn new(model: &HighsLp, options: &HighsOptions, start: Option<&[f64]>) -> Option<Self> {
        let mut matrix = HighsSparseMatrix::default();
        matrix.create_rowwise(&model.a_matrix_);
        let mut variables = Vec::with_capacity(model.num_col_ as usize);
        let mut point = Vec::with_capacity(model.num_col_ as usize);
        let tolerance = options.mip_feasibility_tolerance;
        let sense = model.sense_ as i32 as f64;
        let mut objective = 0.0;
        for col in 0..model.num_col_ as usize {
            let integer = model.integrality_[col] != HighsVarType::Continuous;
            let (mut lower, mut upper) = (model.col_lower_[col], model.col_upper_[col]);
            if integer {
                lower = (lower - tolerance).ceil();
                upper = (upper + tolerance).floor();
            }
            if !(lower <= upper && lower < f64::INFINITY && upper > f64::NEG_INFINITY) {
                return None;
            }
            let initial = if let Some(value) = start
                .and_then(|point| point.get(col))
                .filter(|x| x.is_finite())
            {
                lower.max(upper.min(*value))
            } else if lower.is_finite() {
                lower
            } else if upper.is_finite() {
                upper
            } else {
                0.0
            };
            let cost = sense * model.col_cost_[col];
            objective += cost * initial;
            point.push(initial);
            variables.push(Variable {
                lower,
                upper,
                integer,
                cost,
                constraints: Vec::new(),
            });
        }
        let mut constraints = Vec::new();
        let mut effort = 0;
        for row in 0..model.num_row_ as usize {
            let range = matrix.start_[row] as usize..matrix.start_[row + 1] as usize;
            if range.is_empty() {
                continue;
            }
            let mut lhs = 0.0;
            for pos in range.clone() {
                lhs += matrix.value_[pos] * point[matrix.index_[pos] as usize];
            }
            for (upper, rhs) in [
                (false, model.row_lower_[row]),
                (true, model.row_upper_[row]),
            ] {
                if rhs.is_finite() {
                    let index = constraints.len();
                    for pos in range.clone() {
                        variables[matrix.index_[pos] as usize]
                            .constraints
                            .push((index, matrix.value_[pos]));
                    }
                    effort += range.len();
                    constraints.push(Constraint {
                        row,
                        rhs,
                        upper,
                        lhs,
                        weight: 1.0,
                    });
                }
            }
        }
        let mut violated = OrderedSet::new(constraints.len());
        for (index, constraint) in constraints.iter().enumerate() {
            violated.update(index, constraint.score(constraint.lhs) < -tolerance);
        }
        let size = variables.len();
        let mut result = Self {
            matrix,
            variables,
            constraints,
            point,
            jumps: vec![Jump::default(); size],
            good: OrderedSet::new(size),
            violated,
            rng: MersenneTwister::new(options.random_seed as u32),
            thresholds: Vec::new(),
            epsilon: options.small_matrix_value,
            tolerance,
            effort,
            objective,
            objective_weight: 0.0,
            weight_increment: 1.0,
        };
        for index in 0..size {
            result.reset_jump(index);
        }
        Some(result)
    }

    fn reset_jump(&mut self, index: usize) {
        let var = &self.variables[index];
        let current = self.point[index];
        let epsilon = self.epsilon;
        let different = |value: f64| (value - current).abs() >= epsilon;
        self.thresholds.clear();
        let mut slope = 0.0;
        for &(id, coefficient) in &var.constraints {
            let row = &self.constraints[id];
            let residual = row.lhs - coefficient * current;
            let value = (1.0 / coefficient) * (row.rhs - residual);
            if row.upper == (coefficient < 0.0) {
                let lower = if var.integer {
                    (value - epsilon).ceil()
                } else {
                    value
                };
                if lower > var.lower {
                    slope -= row.weight;
                    if lower < var.upper {
                        self.thresholds.push((lower, row.weight));
                    }
                }
            } else {
                let upper = if var.integer {
                    (value + epsilon).floor()
                } else {
                    value
                };
                if upper <= var.lower {
                    slope += row.weight;
                } else if upper < var.upper {
                    self.thresholds.push((upper, row.weight));
                }
            }
        }
        for bound in [var.lower, var.upper] {
            if bound.is_finite() {
                self.thresholds.push((bound, 0.0));
            }
        }
        self.thresholds
            .sort_unstable_by(|&(a, wa), &(b, wb)| a.total_cmp(&b).then_with(|| wa.total_cmp(&wb)));
        let mut base = self.thresholds.first().map_or(current, |&(value, _)| value);
        let mut best = base;
        let mut best_score = 0.0;
        let mut score = 0.0;
        for &(value, weight) in &self.thresholds {
            score += (value - base) * slope;
            slope += weight;
            base = value;
            if !different(best) || (different(value) && score < best_score) {
                best = value;
                best_score = score;
            }
            if different(best) && slope >= 0.0 {
                break;
            }
        }
        let mut score = 0.0;
        score -= self.objective_weight * var.cost * (best - current);
        for &(id, coefficient) in &var.constraints {
            let constraint = &self.constraints[id];
            let candidate = constraint.lhs + coefficient * (best - current);
            score += constraint.weight
                * (constraint.score(candidate) - constraint.score(constraint.lhs));
        }
        self.effort += var.constraints.len();
        self.jumps[index] = Jump { value: best, score };
        self.good.update(index, score > 0.0);
    }

    fn change_value(&mut self, index: usize) {
        let value = self.jumps[index].value;
        let delta = value - self.point[index];
        self.point[index] = value;
        self.objective += self.variables[index].cost * delta;
        for &(id, coefficient) in &self.variables[index].constraints {
            let row = &mut self.constraints[id];
            let old_lhs = row.lhs;
            let new_lhs = old_lhs + coefficient * delta;
            row.lhs = new_lhs;
            let old_score = row.score(old_lhs);
            let new_score = row.score(new_lhs);
            self.violated.update(id, new_score < -self.tolerance);
            let range =
                self.matrix.start_[row.row] as usize..self.matrix.start_[row.row + 1] as usize;
            self.effort += range.len();
            for position in range {
                let col = self.matrix.index_[position] as usize;
                if col == index {
                    continue;
                }
                let jump = &mut self.jumps[col];
                let shift = self.matrix.value_[position] * (jump.value - self.point[col]);
                let previous = row.weight * (row.score(old_lhs + shift) - old_score);
                let candidate = row.weight * (row.score(new_lhs + shift) - new_score);
                jump.score += candidate - previous;
                self.good.update(col, jump.score > 0.0);
            }
        }
        self.reset_jump(index);
    }

    fn choose(&mut self) -> Option<usize> {
        if !self.good.items.is_empty() {
            let size = self.good.items.len();
            if self.rng.real() < 0.001 {
                return Some(self.good.items[self.rng.next() as usize % size]);
            }
            let samples = size.min(25);
            self.effort += samples;
            let mut best = None;
            let mut score = f64::NEG_INFINITY;
            for _ in 0..samples {
                let col = self.good.items[self.rng.next() as usize % size];
                if self.jumps[col].score > score {
                    score = self.jumps[col].score;
                    best = Some(col);
                }
            }
            return best;
        }

        self.update_weights();
        if self.violated.items.is_empty() {
            return (!self.variables.is_empty())
                .then(|| self.rng.next() as usize % self.variables.len());
        }
        let row = self.constraints
            [self.violated.items[self.rng.next() as usize % self.violated.items.len()]]
        .row;
        let range = self.matrix.start_[row] as usize..self.matrix.start_[row + 1] as usize;
        if self.rng.real() < 0.01 {
            let position = range.start + self.rng.next() as usize % range.len();
            return Some(self.matrix.index_[position] as usize);
        }
        let mut best = None;
        let mut score = f64::NEG_INFINITY;
        for position in range {
            let col = self.matrix.index_[position] as usize;
            if self.jumps[col].score > score {
                score = self.jumps[col].score;
                best = Some(col);
            }
        }
        best
    }

    fn update_weights(&mut self) {
        let increment = self.weight_increment;
        let mut rescale = false;
        if self.violated.items.is_empty() {
            self.objective_weight += increment;
            rescale = self.objective_weight > 1.0e20;
            self.effort += self.variables.len();
            for (col, jump) in self.jumps.iter_mut().enumerate() {
                jump.score -= increment * self.variables[col].cost * (jump.value - self.point[col]);
            }
        } else {
            for &id in &self.violated.items {
                let row = &mut self.constraints[id];
                row.weight += increment;
                rescale |= row.weight > 1.0e20;
                let range =
                    self.matrix.start_[row.row] as usize..self.matrix.start_[row.row + 1] as usize;
                self.effort += range.len();
                for position in range {
                    let col = self.matrix.index_[position] as usize;
                    let jump = &mut self.jumps[col];
                    let shifted =
                        row.lhs + self.matrix.value_[position] * (jump.value - self.point[col]);
                    jump.score += increment * (row.score(shifted) - row.score(row.lhs));
                    self.good.update(col, jump.score > 0.0);
                }
            }
        }
        if rescale {
            self.objective_weight *= 1.0e-20;
            self.weight_increment *= 1.0e-20;
            self.effort += self.constraints.len();
            for row in &mut self.constraints {
                row.weight *= 1.0e-20;
            }
            for col in 0..self.variables.len() {
                self.reset_jump(col);
            }
        }
    }
}

/// Runs the pinned effort-bounded feasibility search and returns its best point.
pub fn feasibility_jump(
    model: &HighsLp,
    options: &HighsOptions,
    start: Option<&[f64]>,
    expired: impl Fn() -> bool,
) -> FeasibilityJumpResult {
    if expired() {
        return FeasibilityJumpResult::NoPoint;
    }
    let Some(mut state) = FeasibilityJump::new(model, options, start) else {
        return FeasibilityJumpResult::InconsistentBounds;
    };
    let constant_objective = model.col_cost_.iter().all(|&cost| cost == 0.0);
    let size = model.num_nz() as usize;
    let mut best_violations = usize::MAX;
    let mut best_objective = f64::INFINITY;
    let mut best = FeasibilityJumpResult::NoPoint;
    let mut last_improvement = 0;
    let mut last_callback = 0;
    for _ in 0..i32::MAX {
        if state.effort - last_callback > 500_000 {
            last_callback = state.effort;
            if expired()
                || state.effort > size.saturating_mul(1024)
                || state.effort - last_improvement > size.saturating_mul(256)
            {
                break;
            }
        }
        let violations = state.violated.items.len();
        if violations < best_violations {
            last_improvement = state.effort;
            best_violations = violations;
        }
        if violations == 0
            && state.objective < best_objective
            && (best_objective - state.objective) / state.objective.abs().max(1.0) > 1.0e-4
        {
            best_objective = state.objective;
            last_improvement = state.effort;
            last_callback = state.effort;
            best = FeasibilityJumpResult::Feasible {
                point: state.point.clone(),
                effort: state.effort,
            };
            if constant_objective || expired() || state.effort > size.saturating_mul(1024) {
                break;
            }
        }
        let Some(variable) = state.choose() else {
            break;
        };
        state.change_value(variable);
    }
    best
}

// The reference uses std::mt19937 and libstdc++'s two-word canonical double.
struct MersenneTwister {
    state: [u32; 624],
    position: usize,
}

impl MersenneTwister {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..state.len() {
            let previous = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            position: 624,
        }
    }

    fn next(&mut self) -> u32 {
        if self.position == self.state.len() {
            for i in 0..624 {
                let bits =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let mask = if bits & 1 != 0 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % 624] ^ (bits >> 1) ^ mask;
            }
            self.position = 0;
        }
        let mut value = self.state[self.position];
        self.position += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }

    fn real(&mut self) -> f64 {
        const N: f64 = 4_294_967_296.0;
        let lower = f64::from(self.next());
        let upper = f64::from(self.next());
        ((lower + N * upper) / (N * N)).min(1.0 - f64::EPSILON / 2.0)
    }
}
