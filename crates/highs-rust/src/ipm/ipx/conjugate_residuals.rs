//! Preconditioned conjugate residuals from HiGHS v1.16.1
//! ipm/ipx/conjugate_residuals.cc (MIT).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CrStatus {
    Converged = 0,
    TimeLimit = 999,
    IterationLimit = 201,
    MatrixNotPositiveDefinite = 202,
    PreconditionerNotPositiveDefinite = 203,
    NoProgress = 204,
    NonFiniteStep = 205,
}

pub(super) fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs).fold(0.0, |sum, (&x, &y)| sum + x * y)
}

pub(super) fn solve(
    normal: impl Fn(&[f64], &mut [f64]) -> f64, rhs: &[f64], tol: f64,
    max_iterations: usize, lhs: &mut [f64], time_limit: impl Fn() -> bool,
) -> (CrStatus, usize) {
    let m = rhs.len();
    let mut residual = rhs.to_vec();
    let mut normal_residual = vec![0.0; m];
    let mut cdot = normal(&residual, &mut normal_residual);
    let mut step = residual.clone();
    let mut normal_step = normal_residual.clone();
    let mut iterations = 0;
    loop {
        if super::model::inf_norm(&residual) <= tol {
            return (CrStatus::Converged, iterations);
        }
        if iterations == max_iterations {
            return (CrStatus::IterationLimit, iterations);
        }
        if cdot <= 0.0 {
            return (CrStatus::MatrixNotPositiveDefinite, iterations);
        }
        let alpha = cdot / dot(&normal_step, &normal_step);
        if !alpha.is_finite() {
            return (CrStatus::NonFiniteStep, iterations);
        }
        for i in 0..m {
            lhs[i] += alpha * step[i];
            residual[i] -= alpha * normal_step[i];
        }
        let next = normal(&residual, &mut normal_residual);
        let beta = next / cdot;
        for i in 0..m {
            step[i] = residual[i] + beta * step[i];
            normal_step[i] = normal_residual[i] + beta * normal_step[i];
        }
        cdot = next;
        iterations += 1;
        if time_limit() {
            return (CrStatus::TimeLimit, iterations);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_preconditioned(
    normal: impl Fn(&[f64], &mut [f64]) -> f64,
    precondition: impl Fn(&[f64], &mut [f64]) -> f64,
    rhs: &[f64],
    tol: f64,
    residual_scale: &[f64],
    max_iterations: usize,
    lhs: &mut [f64],
    time_limit: impl Fn() -> bool,
) -> (CrStatus, usize) {
    // The diagonal KKT solver always starts CR from zero.
    let m = rhs.len();
    let mut residual = rhs.to_vec();
    let mut scaled = vec![0.0; m];
    let mut normal_scaled = vec![0.0; m];
    let mut preconditioned_norm = precondition(&residual, &mut scaled);
    let mut cdot = normal(&scaled, &mut normal_scaled);
    let mut step = scaled.clone();
    let mut normal_step = normal_scaled.clone();
    let mut iterations = 0;
    loop {
        let norm = residual
            .iter()
            .zip(residual_scale)
            .fold(0.0_f64, |norm, (&r, &scale)| norm.max((scale * r).abs()));
        if norm <= tol {
            return (CrStatus::Converged, iterations);
        }
        if iterations == max_iterations {
            return (CrStatus::IterationLimit, iterations);
        }
        if cdot <= 0.0 {
            return (CrStatus::MatrixNotPositiveDefinite, iterations);
        }
        let pdot = precondition(&normal_step, &mut normal_scaled);
        if pdot <= 0.0 {
            return (CrStatus::PreconditionerNotPositiveDefinite, iterations);
        }
        let alpha = cdot / pdot;
        if !alpha.is_finite() {
            return (CrStatus::NonFiniteStep, iterations);
        }
        for i in 0..m {
            lhs[i] += alpha * step[i];
            residual[i] -= alpha * normal_step[i];
            scaled[i] -= alpha * normal_scaled[i];
        }
        let next_cdot = normal(&scaled, &mut normal_scaled);
        let beta = next_cdot / cdot;
        for i in 0..m {
            step[i] = scaled[i] + beta * step[i];
            normal_step[i] = normal_scaled[i] + beta * normal_step[i];
        }
        cdot = next_cdot;
        iterations += 1;
        if iterations % 5 == 0 {
            let next_norm = precondition(&residual, &mut scaled);
            if next_norm >= preconditioned_norm {
                return (CrStatus::NoProgress, iterations);
            }
            preconditioned_norm = next_norm;
        }
        if time_limit() {
            return (CrStatus::TimeLimit, iterations);
        }
    }
}
