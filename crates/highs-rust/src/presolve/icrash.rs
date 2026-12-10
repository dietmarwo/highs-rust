//! Iterative crash from HiGHS v1.16.1 presolve/ICrash.cpp (MIT).
//! The IPX crossover in ICrashX.cpp is a separate step.

use super::icrash_util::{initial_solution, minimize_component, residual, vector_product};
use crate::cxx::{printf::Arg, ub};
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HighsLogType, ObjSense};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_utils::calculate_row_values_quad_solution;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsSolution;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::get_norm2;
use crate::util::stringutil::{trim, K_DEFAULT_NON_CHARS};
use std::time::Instant;

const EXIT_TOLERANCE: f64 = 1e-8;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ICrashStrategy {
    Penalty,
    Admm,
    Ica,
    UpdatePenalty,
    UpdateAdmm,
}

impl ICrashStrategy {
    /// Translate the option string using the HiGHS whitespace and case rules.
    pub fn parse(strategy: &str) -> Option<Self> {
        let mut lower = strategy.as_bytes().to_vec();
        trim(&mut lower, K_DEFAULT_NON_CHARS);
        lower.make_ascii_lowercase();
        match lower.as_slice() {
            b"penalty" => Some(Self::Penalty),
            b"admm" => Some(Self::Admm),
            b"ica" => Some(Self::Ica),
            b"update_penalty" => Some(Self::UpdatePenalty),
            b"update_admm" => Some(Self::UpdateAdmm),
            _ => None,
        }
    }

    fn name(self) -> &'static [u8] {
        match self {
            Self::Penalty => b"Penalty",
            Self::Admm => b"ADMM",
            Self::Ica => b"ICA",
            Self::UpdatePenalty => b"UpdatePenalty",
            Self::UpdateAdmm => b"UpdateAdmm",
        }
    }
}

/// Settings used by the numerical crash, before crossover.
pub struct ICrashOptions<'a> {
    pub dualize: bool,
    pub strategy: ICrashStrategy,
    pub starting_weight: f64,
    pub iterations: HighsInt,
    pub approximate_minimization_iterations: HighsInt,
    pub exact: bool,
    pub breakpoints: bool,
    pub log_options: &'a HighsLogOptions,
}

#[derive(Clone, Debug, Default)]
pub struct ICrashIterationDetails {
    pub num: i32,
    pub weight: f64,
    pub lambda_norm_2: f64,
    pub lp_objective: f64,
    pub quadratic_objective: f64,
    pub residual_norm_2: f64,
    pub time: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ICrashInfo {
    pub num_iterations: i32,
    pub final_lp_objective: f64,
    pub final_quadratic_objective: f64,
    pub final_residual_norm_2: f64,
    pub starting_weight: f64,
    pub final_weight: f64,
    pub details: Vec<ICrashIterationDetails>,
    pub x_values: Vec<f64>,
    pub total_time: f64,
}

struct Quadratic {
    lp: HighsLp,
    solution: HighsSolution,
    residual: Vec<f64>,
    lambda: Vec<f64>,
    mu: f64,
    lp_objective: f64,
    quadratic_objective: f64,
    residual_norm_2: f64,
}

impl Quadratic {
    fn new(mut lp: HighsLp, starting_weight: f64) -> Option<Self> {
        // The reference negates costs only; its proposed transformations
        // into equality problems and dualization are commented out.
        if lp.sense_ == ObjSense::Maximize {
            lp.col_cost_.iter_mut().for_each(|cost| *cost = -*cost);
        }
        let solution = initial_solution(&lp)?;
        let lambda = vec![0.0; lp.num_row_ as usize];
        Some(Self {
            lp,
            solution,
            residual: Vec::new(),
            lambda,
            mu: starting_weight,
            lp_objective: 0.0,
            quadratic_objective: 0.0,
            residual_norm_2: 0.0,
        })
    }

    fn update(&mut self) {
        self.lp_objective = vector_product(&self.lp.col_cost_, &self.solution.col_value);
        calculate_row_values_quad_solution(&self.lp, &mut self.solution, -1);
        self.residual = residual(&self.lp, &self.solution, false);
        self.residual_norm_2 = get_norm2(&self.residual);
        self.quadratic_objective = self.lp_objective;
        self.quadratic_objective += vector_product(&self.lambda, &self.residual);
        self.quadratic_objective +=
            vector_product(&self.residual, &self.residual) / (2.0 * self.mu);
    }

    fn update_parameters(&mut self, options: &ICrashOptions<'_>, iteration: i32) {
        if iteration == 1 {
            return;
        }
        match options.strategy {
            ICrashStrategy::Penalty => self.mu = 0.1 * self.mu,
            ICrashStrategy::Admm => highs_log_user(
                options.log_options,
                HighsLogType::Info,
                "ICrashError: ADMM parameter update not implemented yet.",
                &[],
            ),
            _ if iteration % 3 == 0 => self.mu = 0.1 * self.mu,
            ICrashStrategy::Ica => {
                let r = residual(&self.lp, &self.solution, true);
                for (lambda, r) in self.lambda.iter_mut().zip(r) {
                    *lambda = self.mu * r;
                }
            }
            ICrashStrategy::UpdateAdmm => {
                calculate_row_values_quad_solution(&self.lp, &mut self.solution, -1);
                let r = residual(&self.lp, &self.solution, false);
                for (lambda, r) in self.lambda.iter_mut().zip(r) {
                    *lambda += self.mu * r;
                }
            }
            ICrashStrategy::UpdatePenalty => {}
        }
    }

    fn solve_subproblem(&mut self, options: &ICrashOptions<'_>) -> bool {
        if options.strategy == ICrashStrategy::Admm {
            highs_log_user(
                options.log_options,
                HighsLogType::Info,
                "ICrashError: not implemented yet.\n",
                &[],
            );
            return false;
        }
        let use_lambda = options.strategy != ICrashStrategy::Penalty;
        if !use_lambda {
            calculate_row_values_quad_solution(&self.lp, &mut self.solution, -1);
        }
        let mut r = residual(&self.lp, &self.solution, use_lambda);
        let lambda = use_lambda.then_some(self.lambda.as_slice());
        let starts = &self.lp.a_matrix_.start_;
        for _ in 0..options.approximate_minimization_iterations {
            for col in 0..self.lp.num_col_ as usize {
                if starts[col] != starts[col + 1] {
                    minimize_component(col, self.mu, lambda, &self.lp, &mut r, &mut self.solution);
                }
            }
        }
        true
    }

    fn detail(&self, num: i32, time: f64) -> ICrashIterationDetails {
        ICrashIterationDetails {
            num,
            weight: self.mu,
            lambda_norm_2: get_norm2(&self.lambda),
            lp_objective: self.lp_objective,
            quadratic_objective: self.quadratic_objective,
            residual_norm_2: self.residual_norm_2,
            time,
        }
    }

    fn report_subproblem(&self, log: &HighsLogOptions, iteration: i32) {
        if iteration == 0 {
            highs_log_user(
                log,
                HighsLogType::Info,
                "Iteration %3d: objective %3.2f residual %5.2e\n",
                &[
                    Arg::I(0),
                    Arg::F(self.lp_objective),
                    Arg::F(self.residual_norm_2),
                ],
            );
        } else {
            highs_log_user(
                log,
                HighsLogType::Info,
                "Iter %3d, mu %g, c'x %.5e, res %.5e, quad_obj %.5e\n",
                &[
                    Arg::I(i64::from(iteration)),
                    Arg::F(self.mu),
                    Arg::F(self.lp_objective),
                    Arg::F(self.residual_norm_2),
                    Arg::F(self.quadratic_objective),
                ],
            );
        }
    }
}

/// Return the ICrash trace and primal point for a columnwise equality LP.
/// The reference rejects exact minimization and both breakpoint options.
/// It hands a successful point to IPX for crossover separately.
pub fn call_icrash(
    lp: &HighsLp,
    options: &ICrashOptions<'_>,
    result: &mut ICrashInfo,
) -> HighsStatus {
    let log = options.log_options;
    let check_error = if options.exact {
        Some("ICrashError: exact subproblem solution not available at the moment.\n")
    } else if options.breakpoints && options.dualize {
        Some("ICrashError: breakpoints does not support dualize option.\n")
    } else if options.breakpoints {
        Some("ICrashError: breakpoints not implemented yet.\n")
    } else {
        None
    };
    if let Some(error) = check_error {
        highs_log_user(log, HighsLogType::Info, error, &[]);
        return HighsStatus::Error;
    }
    if !lp.a_matrix_.is_colwise() || lp.row_lower_ != lp.row_upper_ {
        ub::note("ICrash requires a columnwise equality LP");
        return HighsStatus::Error;
    }
    if options.iterations >= HighsInt::from(i32::MAX)
        || options.iterations < 0
        || options.approximate_minimization_iterations > HighsInt::from(i32::MAX)
    {
        ub::note("ICrash iteration count is outside its int counter domain");
        return HighsStatus::Error;
    }
    let iterations = options.iterations as i32;
    highs_log_user(
        log, HighsLogType::Info,
        "ICrashOptions \ndualize: %s\nstrategy: %s\nstarting_weight: %.6e\niterations: %d\napproximate_minimization_iterations: %d\nbreakpoints: false\n\n",
        &[Arg::S(if options.dualize { b"true" } else { b"false" }), Arg::S(options.strategy.name()),
          Arg::F(options.starting_weight), Arg::I(i64::from(iterations)),
          Arg::I(options.approximate_minimization_iterations as i64)],
    );
    let Some(mut data) = Quadratic::new(lp.clone(), options.starting_weight) else {
        ub::note("ICrash ignores its failed initial solution in C++");
        return HighsStatus::Error;
    };
    data.update();
    data.report_subproblem(log, 0);
    let mut details = vec![data.detail(0, 0.0)];
    let initial_residual = data.residual_norm_2;
    let start = Instant::now();
    for iteration in 1..=iterations {
        data.update_parameters(options, iteration);
        let start_iteration = Instant::now();
        if !data.solve_subproblem(options) {
            return HighsStatus::Error;
        }
        let elapsed = start_iteration.elapsed().as_secs_f64();
        data.update();
        data.report_subproblem(log, iteration);
        details.push(data.detail(iteration, elapsed));
        if data.residual_norm_2 < EXIT_TOLERANCE {
            highs_log_user(
                log,
                HighsLogType::Info,
                "Solution feasible within exit tolerance: %g\n",
                &[Arg::F(EXIT_TOLERANCE)],
            );
            break;
        }
        if data.residual_norm_2 > 5.0 * initial_residual {
            highs_log_user(
                log,
                HighsLogType::Info,
                "Residual growing too large: exit iCrash\n",
                &[],
            );
            return HighsStatus::Error;
        }
    }
    let last = details.last().expect("initial crash state");
    *result = ICrashInfo {
        num_iterations: last.num,
        final_lp_objective: last.lp_objective,
        final_quadratic_objective: last.quadratic_objective,
        final_residual_norm_2: last.residual_norm_2,
        starting_weight: details[0].weight,
        final_weight: last.weight,
        details,
        x_values: data.solution.col_value,
        total_time: start.elapsed().as_secs_f64(),
    };
    highs_log_user(
        log,
        HighsLogType::Info,
        "\nICrash finished successfully after: %.3g sec.\n",
        &[Arg::F(result.total_time)],
    );
    HighsStatus::Ok
}
