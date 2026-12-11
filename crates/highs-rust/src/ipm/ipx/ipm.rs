//! Initial iterate from HiGHS v1.16.1 ipm/ipx/ipm.cc (MIT).

use super::basis::{Basis, BasisError};
use super::conjugate_residuals::{dot, CrStatus};
use super::iterate::{Evaluation, Iterate, Residuals, VariableState};
use super::kkt_solver_basis::BasisKkt;
use super::kkt_solver_diag::{DiagonalKkt, KktSolution};
use super::model::{inf_norm, Model};

struct Step {
    x: Vec<f64>,
    xl: Vec<f64>,
    xu: Vec<f64>,
    y: Vec<f64>,
    zl: Vec<f64>,
    zu: Vec<f64>,
}

pub struct IpmOptions {
    pub feasibility_tolerance: f64,
    pub optimality_tolerance: f64,
    pub kkt_tolerance: f64,
    pub iteration_limit: usize,
    pub kkt_iteration_limit: Option<usize>,
    pub run_centring: bool,
    pub max_centring_steps: usize,
    pub centring_ratio_tolerance: f64,
    pub centring_ratio_reduction: f64,
    pub centring_alpha_scaling: f64,
}

impl Default for IpmOptions {
    fn default() -> Self {
        Self {
            feasibility_tolerance: 1e-6,
            optimality_tolerance: 1e-8,
            kkt_tolerance: 0.3,
            iteration_limit: 300,
            kkt_iteration_limit: None,
            run_centring: false,
            max_centring_steps: 5,
            centring_ratio_tolerance: 100.0,
            centring_ratio_reduction: 1.5,
            centring_alpha_scaling: 0.5,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum IpmStatus {
    Optimal = 1,
    PrimalInfeasible = 3,
    DualInfeasible = 4,
    Interrupted = 5,
    TimeLimit = 6,
    IterationLimit = 7,
    NoProgress = 8,
    Failed = 9,
}

pub struct IpmResult {
    pub status: IpmStatus,
    pub error: CrStatus,
    pub iterations: usize,
    pub kkt_iterations: usize,
    pub centred: Option<bool>,
}

/// Project the clipped zero vector to the equality constraints and build
/// positive primal and dual slacks. Both projections use the same KKT
/// factorization and charge the same interrupt check.
pub fn starting_point(
    model: &Model,
    time_limit: impl Fn() -> bool,
) -> Result<(Iterate, usize), (CrStatus, usize)> {
    let mut point = Iterate::new(model);
    let kkt = DiagonalKkt::factorize(model, None);
    let mut rb = model.b.clone();
    for (j, out) in point.x.iter_mut().enumerate() {
        let mut x = 0.0;
        if x < model.lower[j] {
            x = model.lower[j];
        }
        if x > model.upper[j] {
            x = model.upper[j];
        }
        *out = x;
        if x != 0.0 {
            model.ai.scatter_column(j, -x, &mut rb);
        }
    }
    point.zl.fill(0.0);
    let primal = kkt.solve(&point.zl, &rb, 0.1 * inf_norm(&rb), None, &time_limit);
    let mut iterations = primal.iterations;
    if primal.status != CrStatus::Converged {
        return Err((primal.status, iterations));
    }
    point.y = primal.y;
    let mut x_infeasibility = 0.0_f64;
    for (j, &dx) in primal.x.iter().enumerate() {
        point.x[j] += dx;
        point.xl[j] = point.x[j] - model.lower[j];
        x_infeasibility = x_infeasibility.max(-point.xl[j]);
        point.xu[j] = model.upper[j] - point.x[j];
        x_infeasibility = x_infeasibility.max(-point.xu[j]);
    }
    let x_shift = 1.0 + 1.5 * x_infeasibility;
    for slack in point.xl.iter_mut().chain(&mut point.xu) {
        *slack += x_shift;
    }
    let c_norm = dot(&model.c, &model.c).sqrt();
    if c_norm == 0.0 {
        for (j, state) in point.state.iter().enumerate() {
            point.zl[j] = if state.lower_barrier() { 1.0 } else { 0.0 };
            point.zu[j] = if state.upper_barrier() { 1.0 } else { 0.0 };
        }
    } else {
        rb.fill(0.0);
        let dual = kkt.solve(&model.c, &rb, 0.1 * inf_norm(&model.c), None, &time_limit);
        iterations += dual.iterations;
        if dual.status != CrStatus::Converged {
            return Err((dual.status, iterations));
        }
        point.y = dual.y;
        point.zl.copy_from_slice(&model.c);
        model.ai.multiply_add(&point.y, -1.0, &mut point.zl, true);
        let rho = 0.05;
        if dot(&point.zl, &point.zl).sqrt() < rho * c_norm {
            for (z, &cost) in point.zl.iter_mut().zip(&model.c) {
                *z += rho * cost;
            }
            for y in &mut point.y {
                *y *= 1.0 - rho;
            }
        }
        let mut z_infeasibility = 0.0_f64;
        for (j, state) in point.state.iter().enumerate() {
            let z = point.zl[j];
            (point.zl[j], point.zu[j]) = match (state.lower_barrier(), state.upper_barrier()) {
                (true, true) => (0.5 * z, -0.5 * z),
                (true, false) => (z, 0.0),
                (false, true) => (0.0, -z),
                (false, false) => (0.0, 0.0),
            };
            z_infeasibility = z_infeasibility.max(-point.zl[j]).max(-point.zu[j]);
        }
        let z_shift = 1.0 + 1.5 * z_infeasibility;
        for (j, state) in point.state.iter().enumerate() {
            if state.lower_barrier() {
                point.zl[j] += z_shift;
            }
            if state.upper_barrier() {
                point.zu[j] += z_shift;
            }
        }
    }
    let mut x_sum = 1.0;
    let mut z_sum = 1.0;
    let mut mu = 1.0;
    for (j, state) in point.state.iter().enumerate() {
        if state.lower_barrier() {
            x_sum += point.xl[j];
            z_sum += point.zl[j];
            mu += point.xl[j] * point.zl[j];
        }
        if state.upper_barrier() {
            x_sum += point.xu[j];
            z_sum += point.zu[j];
            mu += point.xu[j] * point.zu[j];
        }
    }
    let x_shift = 0.5 * mu / z_sum;
    let z_shift = 0.5 * mu / x_sum;
    for (j, state) in point.state.iter().enumerate() {
        point.xl[j] += x_shift;
        point.xu[j] += x_shift;
        if state.lower_barrier() {
            point.zl[j] += z_shift;
        }
        if state.upper_barrier() {
            point.zu[j] += z_shift;
        }
    }
    Ok((point, iterations))
}

/// Run the diagonal-preconditioned IPX phase with crossover disabled.
/// The caller owns the subsequent starting-basis and main-IPM transitions.
pub fn run_diagonal(
    model: &Model,
    point: &mut Iterate,
    options: &IpmOptions,
    time_limit: impl Fn() -> bool,
    user_interrupt: impl Fn(Option<usize>) -> bool,
) -> IpmResult {
    run_phase(model, point, options, time_limit, user_interrupt, PhaseKkt::Diagonal(None))
}

pub fn run_on_basis<'a>(
    model: &'a Model, basis: Basis<'a>, point: &mut Iterate, options: &IpmOptions,
    time_limit: impl Fn() -> bool, user_interrupt: impl Fn(Option<usize>) -> bool,
) -> IpmResult {
    run_phase(model, point, options, time_limit, user_interrupt, PhaseKkt::Basis(BasisKkt::new(model, basis)))
}

enum PhaseKkt<'a> {
    Diagonal(Option<DiagonalKkt<'a>>),
    Basis(BasisKkt<'a>),
}

fn run_phase<'a>(
    model: &'a Model, point: &mut Iterate, options: &IpmOptions,
    time_limit: impl Fn() -> bool, user_interrupt: impl Fn(Option<usize>) -> bool,
    mut kkt: PhaseKkt<'a>,
) -> IpmResult {
    let mut result = IpmResult {
        status: IpmStatus::IterationLimit,
        error: CrStatus::Converged,
        iterations: 0,
        kkt_iterations: 0,
        centred: None,
    };
    let mut evaluation = point.evaluate(model);
    let mut best_complementarity = evaluation.complementarity;
    let mut bad_iterations = 0;
    let mut factorized = false;
    let stop_kernel = || time_limit() || user_interrupt(None);
    let primal_tolerance = options.feasibility_tolerance * (1.0 + model.norm_bounds);
    let dual_tolerance = options.feasibility_tolerance * (1.0 + model.norm_c);
    loop {
        let primal = evaluation.primal_objective + evaluation.offset;
        let dual = evaluation.dual_objective + evaluation.offset;
        let average = 0.5 * (primal + dual - 2.0 * evaluation.offset);
        let gap_tolerance = options.optimality_tolerance * (1.0 + average.abs());
        if evaluation.primal_residual <= primal_tolerance
            && evaluation.dual_residual <= dual_tolerance
            && (primal - dual).abs() <= gap_tolerance
        {
            result.status = IpmStatus::Optimal;
            break;
        }
        if bad_iterations >= 5
            || (best_complementarity > 0.0
                && evaluation.complementarity > 1e6 * best_complementarity)
        {
            result.status = if evaluation.primal_residual > primal_tolerance
                && dual > (10.0 * primal.abs()).max(1.0)
            {
                if model.dualized {
                    IpmStatus::DualInfeasible
                } else {
                    IpmStatus::PrimalInfeasible
                }
            } else if evaluation.dual_residual > dual_tolerance
                && primal < -(10.0 * dual.abs()).max(1.0)
            {
                if model.dualized {
                    IpmStatus::PrimalInfeasible
                } else {
                    IpmStatus::DualInfeasible
                }
            } else {
                IpmStatus::NoProgress
            };
            break;
        }
        if result.iterations >= options.iteration_limit {
            break;
        }
        if time_limit() {
            result.status = IpmStatus::TimeLimit;
            break;
        }
        if user_interrupt(Some(result.iterations)) {
            result.status = IpmStatus::Interrupted;
            break;
        }

        match &mut kkt {
            PhaseKkt::Diagonal(kkt) => *kkt = Some(DiagonalKkt::factorize(model, Some((point.view(), evaluation.mu)))),
            PhaseKkt::Basis(kkt) => {
                if let Err(error) = kkt.factorize(point, &stop_kernel) {
                    result.error = basis_error(error);
                    result.status = if result.error == CrStatus::TimeLimit { IpmStatus::TimeLimit } else { IpmStatus::Failed };
                    break;
                }
                evaluation = point.evaluate(model);
            }
        }
        factorized = true;
        let mut newton = Newton {
            model,
            point,
            evaluation: &evaluation,
            kkt: &mut kkt,
            options,
            time_limit: &stop_kernel,
            iterations: &mut result.kkt_iterations,
        };
        let step = newton.solve(0.0, None).and_then(|predictor| {
            let (primal, dual) = boundary_steps(point, &predictor);
            let affine = complementarity_step(point, &predictor, primal.0, dual.0);
            let ratio = affine / evaluation.mu;
            let sigma = ratio * ratio * ratio;
            newton.solve(sigma * evaluation.mu, Some(&predictor))
        });
        let step = match step {
            Ok(step) => step,
            Err(error) => {
                if error == CrStatus::TimeLimit {
                    result.status = IpmStatus::TimeLimit;
                } else {
                    result.status = IpmStatus::Failed;
                    result.error = error;
                }
                break;
            }
        };
        let (primal_step, dual_step) = step_sizes(point, &step);
        let primal_step = primal_step.min(1.0 - 1e-6);
        let dual_step = dual_step.min(1.0 - 1e-6);
        update(point, &step, primal_step, dual_step);
        let next = point.evaluate(model);
        let primal_stalled = primal_step >= 0.9
            && next.primal_residual > 0.9 * evaluation.primal_residual
            && next.primal_residual > primal_tolerance;
        let dual_stalled = dual_step >= 0.9
            && next.dual_residual > 0.9 * evaluation.dual_residual
            && next.dual_residual > dual_tolerance;
        let min_step = primal_step.min(dual_step);
        let complementarity_stalled =
            min_step >= 0.9 && next.complementarity > 0.9 * evaluation.complementarity;
        bad_iterations =
            if min_step < 0.05 || primal_stalled || dual_stalled || complementarity_stalled {
                bad_iterations + 1
            } else {
                0
            };
        best_complementarity = best_complementarity.min(next.complementarity);
        result.iterations += 1;
        evaluation = next;
    }
    if options.run_centring && result.status == IpmStatus::Optimal {
        result.centred = Some(centring(
            model,
            point,
            evaluation,
            factorized.then_some(&mut kkt),
            options,
            &stop_kernel,
            &mut result,
        ));
    }
    result
}

struct Newton<'a, 'm> {
    model: &'m Model,
    point: &'a Iterate,
    evaluation: &'a Evaluation,
    kkt: &'a mut PhaseKkt<'m>,
    options: &'a IpmOptions,
    time_limit: &'a dyn Fn() -> bool,
    iterations: &'a mut usize,
}

fn basis_error(error: BasisError) -> CrStatus {
    if error == BasisError::TimeLimit { CrStatus::TimeLimit } else { CrStatus::NonFiniteStep }
}

impl PhaseKkt<'_> {
    fn solve(&mut self, a: &[f64], b: &[f64], tol: f64, cap: Option<usize>,
        time_limit: &dyn Fn() -> bool) -> Result<KktSolution, CrStatus> {
        match self {
            Self::Diagonal(kkt) => Ok(kkt.as_ref().unwrap().solve(a, b, tol, cap, time_limit)),
            Self::Basis(kkt) => kkt.solve(a, b, tol, cap, time_limit).map_err(basis_error),
        }
    }
}

impl Newton<'_, '_> {
    fn solve(&mut self, mu: f64, predictor: Option<&Step>) -> Result<Step, CrStatus> {
        let point = self.point;
        let Residuals {
            equality,
            lower,
            upper,
            dual,
        } = &self.evaluation.residuals;
        let n = point.x.len();
        let mut sl = vec![0.0; n];
        let mut su = vec![0.0; n];
        let mut rhs: Vec<_> = dual.iter().map(|&rc| -rc).collect();
        for (j, &state) in point.state.iter().enumerate() {
            if state.lower_barrier() {
                sl[j] = -point.xl[j] * point.zl[j] + mu;
                if let Some(step) = predictor {
                    sl[j] -= step.xl[j] * step.zl[j];
                }
                rhs[j] += (sl[j] + point.zl[j] * lower[j]) / point.xl[j];
            }
            if state.upper_barrier() {
                su[j] = -point.xu[j] * point.zu[j] + mu;
                if let Some(step) = predictor {
                    su[j] -= step.xu[j] * step.zu[j];
                }
                rhs[j] -= (su[j] - point.zu[j] * upper[j]) / point.xu[j];
            }
            if state == VariableState::Fixed {
                rhs[j] = 0.0;
            }
        }
        let tolerance = self.options.kkt_tolerance * self.evaluation.mu.sqrt();
        let result = self.kkt.solve(
            &rhs,
            equality,
            tolerance,
            self.options.kkt_iteration_limit,
            self.time_limit,
        )?;
        *self.iterations += result.iterations;
        if result.status != CrStatus::Converged {
            return Err(result.status);
        }
        let mut step = Step {
            x: result.x,
            y: result.y,
            xl: vec![0.0; n],
            xu: vec![0.0; n],
            zl: vec![0.0; n],
            zu: vec![0.0; n],
        };
        for dy in &mut step.y {
            *dy *= -1.0;
        }
        for (j, &state) in point.state.iter().enumerate() {
            let lb = state.lower_barrier();
            let ub = state.upper_barrier();
            if !lb && !ub {
                continue;
            }
            step.xl[j] = step.x[j] - lower[j];
            step.zl[j] = (sl[j] - point.zl[j] * step.xl[j]) / point.xl[j];
            step.xu[j] = upper[j] - step.x[j];
            step.zu[j] = (su[j] - point.zu[j] * step.xu[j]) / point.xu[j];
            let atdy = self.model.ai.dot_column(j, &step.y);
            if lb && (!ub || point.zl[j] * point.xu[j] >= point.zu[j] * point.xl[j]) {
                step.zl[j] = dual[j] + step.zu[j] - atdy;
            } else {
                step.zu[j] = -dual[j] + step.zl[j] + atdy;
            }
        }
        Ok(step)
    }
}

type BlockingStep = (f64, Option<(usize, bool)>);

fn step_to_boundary(x: &[f64], dx: &[f64]) -> (f64, Option<usize>) {
    let mut alpha = 1.0;
    let mut block = None;
    for (j, (&x, &dx)) in x.iter().zip(dx).enumerate() {
        if x + alpha * dx < 0.0 {
            alpha = -(x * (1.0 - f64::EPSILON)) / dx;
            block = Some(j);
        }
    }
    (alpha, block)
}

fn boundary_steps(point: &Iterate, step: &Step) -> (BlockingStep, BlockingStep) {
    let most_restrictive = |lower: &[f64], dl: &[f64], upper: &[f64], du: &[f64]| {
        let (lo, lo_index) = step_to_boundary(lower, dl);
        let (hi, hi_index) = step_to_boundary(upper, du);
        if lo <= hi {
            (lo, lo_index.map(|j| (j, true)))
        } else {
            (hi, hi_index.map(|j| (j, false)))
        }
    };
    (
        most_restrictive(&point.xl, &step.xl, &point.xu, &step.xu),
        most_restrictive(&point.zl, &step.zl, &point.zu, &step.zu),
    )
}

fn complementarity_step(point: &Iterate, step: &Step, primal: f64, dual: f64) -> f64 {
    let mut sum = 0.0;
    let mut count = 0;
    for (j, &state) in point.state.iter().enumerate() {
        if state.lower_barrier() {
            sum += (point.xl[j] + primal * step.xl[j]) * (point.zl[j] + dual * step.zl[j]);
            count += 1;
        }
        if state.upper_barrier() {
            sum += (point.xu[j] + primal * step.xu[j]) * (point.zu[j] + dual * step.zu[j]);
            count += 1;
        }
    }
    sum / f64::from(count)
}

fn step_sizes(point: &Iterate, step: &Step) -> (f64, f64) {
    let ((max_primal, primal_block), (max_dual, dual_block)) = boundary_steps(point, step);
    let full_mu = complementarity_step(point, step, max_primal, max_dual) / (1.0 / (1.0 - 0.9));
    let primal = if let Some((j, lower)) = primal_block {
        let (x, dx, z, dz) = if lower {
            (point.xl[j], step.xl[j], point.zl[j], step.zl[j])
        } else {
            (point.xu[j], step.xu[j], point.zu[j], step.zu[j])
        };
        let buffer = full_mu / (z + max_dual * dz);
        ((x - buffer) / -dx).max(0.9 * max_primal).min(1.0)
    } else {
        1.0
    };
    let dual = if let Some((j, lower)) = dual_block {
        let (x, dx, z, dz) = if lower {
            (point.xl[j], step.xl[j], point.zl[j], step.zl[j])
        } else {
            (point.xu[j], step.xu[j], point.zu[j], step.zu[j])
        };
        let buffer = full_mu / (x + max_primal * dx);
        ((z - buffer) / -dz).max(0.9 * max_dual).min(1.0)
    } else {
        1.0
    };
    (primal, dual)
}

fn update(point: &mut Iterate, step: &Step, primal: f64, dual: f64) {
    for (j, &state) in point.state.iter().enumerate() {
        if state != VariableState::Fixed {
            point.x[j] += primal * step.x[j];
        }
        if state.lower_barrier() {
            point.xl[j] = (point.xl[j] + primal * step.xl[j]).max(1e-30);
            point.zl[j] = (point.zl[j] + dual * step.zl[j]).max(1e-30);
        }
        if state.upper_barrier() {
            point.xu[j] = (point.xu[j] + primal * step.xu[j]).max(1e-30);
            point.zu[j] = (point.zu[j] + dual * step.zu[j]).max(1e-30);
        }
    }
    for (y, &dy) in point.y.iter_mut().zip(&step.y) {
        *y += dual * dy;
    }
}

fn centrality(point: &Iterate, mu: f64, step: Option<(&Step, f64, f64)>) -> (f64, usize) {
    let mut min_product = f64::INFINITY;
    let mut max_product = 0.0_f64;
    let mut outliers = 0;
    for is_lower in [true, false] {
        for (j, &state) in point.state.iter().enumerate() {
            let product = if is_lower && state.lower_barrier() {
                if let Some((step, primal, dual)) = step {
                    (point.xl[j] + primal * step.xl[j]) * (point.zl[j] + dual * step.zl[j])
                } else {
                    point.xl[j] * point.zl[j]
                }
            } else if !is_lower && state.upper_barrier() {
                if let Some((step, primal, dual)) = step {
                    (point.xu[j] + primal * step.xu[j]) * (point.zu[j] + dual * step.zu[j])
                } else {
                    point.xu[j] * point.zu[j]
                }
            } else {
                continue;
            };
            if product < 0.1 * mu || product > mu / 0.1 {
                outliers += 1;
            }
            min_product = min_product.min(product);
            max_product = max_product.max(product);
        }
    }
    (max_product.max(mu) / min_product.min(mu), outliers)
}

fn centring<'a>(
    model: &'a Model,
    point: &mut Iterate,
    mut evaluation: Evaluation,
    kkt: Option<&mut PhaseKkt<'a>>,
    options: &IpmOptions,
    time_limit: &dyn Fn() -> bool,
    result: &mut IpmResult,
) -> bool {
    let frozen_mu = evaluation.mu;
    let (mut ratio, mut outliers) = centrality(point, frozen_mu, None);
    if ratio < options.centring_ratio_tolerance {
        return true;
    }
    let Some(kkt) = kkt else {
        return false;
    };
    for _ in 0..options.max_centring_steps {
        let mut newton = Newton {
            model,
            point,
            evaluation: &evaluation,
            kkt: &mut *kkt,
            options,
            time_limit,
            iterations: &mut result.kkt_iterations,
        };
        let step = match newton.solve(frozen_mu, None) {
            Ok(step) => step,
            Err(error) => {
                result.error = error;
                return false;
            }
        };
        let (primal, dual) = step_sizes(point, &step);
        let primal = primal * options.centring_alpha_scaling;
        let dual = dual * options.centring_alpha_scaling;
        let mu = complementarity_step(point, &step, primal, dual);
        let (next_ratio, next_outliers) = centrality(point, mu, Some((&step, primal, dual)));
        if !(next_ratio < options.centring_ratio_reduction * ratio || next_outliers < outliers) {
            break;
        }
        update(point, &step, primal, dual);
        result.iterations += 1;
        evaluation = point.evaluate(model);
        (ratio, outliers) = centrality(point, evaluation.mu, None);
        if ratio < options.centring_ratio_tolerance {
            return true;
        }
    }
    false
}
