//! Model and nonvertex-solution conversion from HiGHS v1.16.1
//! IpxWrapper.cpp and HighsSolution.cpp (MIT).

use super::basiclu::basiclu_get_factors::TriangularCsc;
use super::ipx::basis::{Basis, BasisError};
use super::ipx::conjugate_residuals::CrStatus;
use super::ipx::ipm::{run_diagonal, run_on_basis, starting_point, IpmOptions, IpmStatus};
use super::ipx::iterate::Iterate;
use super::ipx::model::{Dualize, InteriorPoint, Model};
use crate::cxx::ub;
use crate::lp_data::hconst::ObjSense;
use crate::lp_data::hconst::{
    HighsModelStatus, K_CALLBACK_IPM_INTERRUPT, K_CENTRING_STATUS_FAILED, K_CENTRING_STATUS_NONE,
    K_CENTRING_STATUS_SUCCESS, K_DEFAULT_KKT_TOLERANCE, K_HIGHS_OFF_STRING,
    K_IPX_DUALIZE_STRATEGY_FILIPPO, K_IPX_DUALIZE_STRATEGY_LUKAS, K_IPX_DUALIZE_STRATEGY_OFF,
    K_IPX_DUALIZE_STRATEGY_ON,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_solution::reset_model_status_and_highs_info_object;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsSolution;
use crate::util::highs_int::HighsInt;
use std::cell::Cell;

/// Quiet, zero-objective centring with IPX's diagonal and basis phases.
pub(crate) fn solve_lp_ipx(solver: &mut HighsLpSolverObject<'_>) -> HighsStatus {
    let options = solver.options_.clone();
    let options = options.borrow();
    if !options.run_centring
        || options.presolve != K_HIGHS_OFF_STRING
        || options.log_options.output_flag()
        || options.highs_analysis_level != 0
        || solver.lp_.col_cost_.iter().any(|&value| value != 0.0)
    {
        ub::not_ported("solveLpIpx (Phase 10)");
        return HighsStatus::Error;
    }
    let dualize = match options.ipx_dualize_strategy as i32 {
        K_IPX_DUALIZE_STRATEGY_OFF => Dualize::Never,
        K_IPX_DUALIZE_STRATEGY_ON => Dualize::Always,
        K_IPX_DUALIZE_STRATEGY_LUKAS => Dualize::Lukas,
        K_IPX_DUALIZE_STRATEGY_FILIPPO => Dualize::Filippo,
        _ => {
            ub::not_ported("solveLpIpx (Phase 10): dualization strategy");
            return HighsStatus::Error;
        }
    };
    let data = IpxData::from_lp(solver.lp_);
    let model = match Model::load(&data, true, dualize) {
        Ok(model) => model,
        Err(_) => {
            solver.model_status_ = HighsModelStatus::SolveError;
            return HighsStatus::Error;
        }
    };
    if data.rhs.is_empty() {
        ub::not_ported("solveLpIpx (Phase 10): starting-basis dependencies");
        return HighsStatus::Error;
    }

    reset_model_status_and_highs_info_object(solver);
    solver.basis_.valid = false;
    let (feasibility_tolerance, optimality_tolerance) =
        if options.kkt_tolerance != K_DEFAULT_KKT_TOLERANCE {
            (options.kkt_tolerance, 0.1 * options.kkt_tolerance)
        } else {
            (
                options
                    .primal_feasibility_tolerance
                    .min(options.dual_feasibility_tolerance),
                options.ipm_optimality_tolerance,
            )
        };
    let controls = IpmOptions {
        run_centring: true,
        max_centring_steps: options.max_centring_steps as usize,
        centring_ratio_tolerance: options.centring_ratio_tolerance,
        feasibility_tolerance,
        optimality_tolerance,
        kkt_iteration_limit: Some(500.min(10 + model.num_rows / 20)),
        iteration_limit: options
            .ipm_iteration_limit
            .saturating_sub(solver.highs_info_.ipm_iteration_count)
            .max(0) as usize,
        ..IpmOptions::default()
    };
    let timer = solver.timer_.clone();
    let callback = solver.callback_.clone();
    let interrupted = Cell::new(false);
    let user_interrupt = |iteration| {
        if interrupted.get() {
            return true;
        }
        let mut callback = callback.borrow_mut();
        if !callback.callback_active(K_CALLBACK_IPM_INTERRUPT) {
            return false;
        }
        callback.clear_highs_callback_output();
        callback.data_out.ipm_iteration_count = iteration;
        let stop = callback.callback_action(K_CALLBACK_IPM_INTERRUPT, b"IPM interrupt");
        interrupted.set(stop);
        stop
    };
    let expired = || options.time_limit.is_finite() && timer.borrow().read(0) >= options.time_limit;
    let stop_kernel = || expired() || user_interrupt(-1);
    let (mut point, status, centred, iterations) = match starting_point(&model, stop_kernel) {
        Ok((mut point, _)) => {
            let result = run_diagonal(&model, &mut point, &controls, expired, |iteration| {
                user_interrupt(iteration.map_or(-1, |i| i as HighsInt))
            });
            let mut status = result.status;
            let mut centred = result.centred;
            let mut iterations = result.iterations;
            // The reference still constructs the basis after diagonal
            // convergence, even when centring has already been attempted.
            if matches!(status, IpmStatus::Optimal | IpmStatus::NoProgress | IpmStatus::Failed) {
                match Basis::starting(&model, &mut point, stop_kernel) {
                    Ok((basis, info)) => {
                        let (rows, cols) = if model.dualized {
                            (info.cols_inconsistent, info.rows_inconsistent)
                        } else {
                            (info.rows_inconsistent, info.cols_inconsistent)
                        };
                        if rows {
                            status = IpmStatus::PrimalInfeasible;
                        } else if cols {
                            status = IpmStatus::DualInfeasible;
                        } else if centred.is_none() {
                            let controls = IpmOptions {
                                iteration_limit: controls.iteration_limit.saturating_sub(iterations),
                                kkt_iteration_limit: None,
                                ..controls
                            };
                            let result = run_on_basis(&model, basis, &mut point, &controls, expired, |iteration| {
                                user_interrupt(iteration.map_or(-1, |i| (iterations + i) as HighsInt))
                            });
                            status = result.status;
                            centred = result.centred;
                            iterations += result.iterations;
                        }
                    }
                    Err(BasisError::TimeLimit) => status = IpmStatus::TimeLimit,
                    Err(_) => status = IpmStatus::Failed,
                }
            }
            if centred.is_some() {
                status = IpmStatus::Optimal;
            }
            (point, status, centred, iterations)
        }
        Err((CrStatus::TimeLimit, _)) => (Iterate::new(&model), IpmStatus::TimeLimit, None, 0),
        Err(_) => {
            solver.model_status_ = HighsModelStatus::SolveError;
            return HighsStatus::Error;
        }
    };
    // Recovered coordinates are the computational values saved by IPX.
    // Retain a stopped iterate as a nonvertex solution, as in solveLpIpx.
    point.postprocess(&model);
    *solver.solution_ = data.recover(solver.lp_, &model.recover_interior(point.view()));
    solver.highs_info_.ipm_iteration_count += iterations as HighsInt;
    solver.highs_info_.centring_status = HighsInt::from(match centred {
        Some(true) if !interrupted.get() => K_CENTRING_STATUS_SUCCESS,
        Some(_) => K_CENTRING_STATUS_FAILED,
        None => K_CENTRING_STATUS_NONE,
    });
    let status = if interrupted.get() { IpmStatus::Interrupted } else { status };
    let (model_status, call) = match status {
        IpmStatus::Optimal if centred == Some(true) => (HighsModelStatus::Optimal, HighsStatus::Ok),
        IpmStatus::Optimal => (HighsModelStatus::Unknown, HighsStatus::Warning),
        IpmStatus::TimeLimit => (HighsModelStatus::TimeLimit, HighsStatus::Warning),
        IpmStatus::Interrupted => (HighsModelStatus::Interrupt, HighsStatus::Warning),
        IpmStatus::IterationLimit => (HighsModelStatus::IterationLimit, HighsStatus::Warning),
        IpmStatus::NoProgress => (HighsModelStatus::Unknown, HighsStatus::Warning),
        IpmStatus::PrimalInfeasible => (HighsModelStatus::Infeasible, HighsStatus::Ok),
        IpmStatus::DualInfeasible => (HighsModelStatus::UnboundedOrInfeasible, HighsStatus::Ok),
        _ => (HighsModelStatus::SolveError, HighsStatus::Error),
    };
    solver.model_status_ = model_status;
    call
}

pub struct IpxData {
    pub matrix: TriangularCsc,
    pub rhs: Vec<f64>,
    pub row_type: Vec<u8>,
    pub cost: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub offset: f64,
}

impl IpxData {
    /// `fillInIpxData`. The incumbent LP has passed model assessment, and
    /// the matrix is column-wise. Ranged rows acquire explicit slack columns.
    pub fn from_lp(lp: &HighsLp) -> Self {
        let n = lp.num_col_ as usize;
        let m = lp.num_row_ as usize;
        let sense = lp.sense_ as i32 as f64;
        let mut data = Self {
            matrix: TriangularCsc {
                start: vec![0],
                index: Vec::with_capacity(lp.num_nz() as usize),
                value: Vec::with_capacity(lp.num_nz() as usize),
            },
            rhs: Vec::with_capacity(m),
            row_type: Vec::with_capacity(m),
            cost: lp.col_cost_.iter().map(|&c| sense * c).collect(),
            lower: lp.col_lower_.clone(),
            upper: lp.col_upper_.clone(),
            offset: sense * lp.offset_,
        };
        let mut rows = vec![None; m];
        let mut ranged = Vec::new();
        for (row, (&lower, &upper)) in lp.row_lower_.iter().zip(&lp.row_upper_).enumerate() {
            let (rhs, kind) = match (lower.is_finite(), upper.is_finite()) {
                (true, false) => (lower, b'>'),
                (false, true) => (upper, b'<'),
                (true, true) if lower == upper => (upper, b'='),
                (true, true) => {
                    ranged.push((data.rhs.len() as HighsInt, lower, upper));
                    (0.0, b'=')
                }
                (false, false) => continue,
            };
            rows[row] = Some(data.rhs.len() as HighsInt);
            data.rhs.push(rhs);
            data.row_type.push(kind);
        }
        let matrix = &lp.a_matrix_;
        for col in 0..n {
            for k in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                if let Some(row) = rows[matrix.index_[k] as usize] {
                    data.matrix.index.push(row);
                    data.matrix.value.push(matrix.value_[k]);
                }
            }
            data.matrix.start.push(data.matrix.index.len() as HighsInt);
        }
        for (row, lower, upper) in ranged {
            data.matrix.index.push(row);
            data.matrix.value.push(-1.0);
            data.matrix.start.push(data.matrix.index.len() as HighsInt);
            data.cost.push(0.0);
            data.lower.push(lower);
            data.upper.push(upper);
        }
        data
    }

    /// `ipxSolutionToHighsSolution`. IPX supplies the row values of bounded
    /// rows. Only rows omitted from the IPX model require a matrix product.
    pub fn recover(&self, lp: &HighsLp, point: &InteriorPoint) -> HighsSolution {
        let n = lp.num_col_ as usize;
        let m = lp.num_row_ as usize;
        let mut solution = HighsSolution {
            value_valid: true,
            dual_valid: true,
            col_value: point.x[..n].to_vec(),
            col_dual: point.lower_dual[..n]
                .iter()
                .zip(&point.upper_dual)
                .map(|(&lower, &upper)| lower - upper)
                .collect(),
            row_value: vec![0.0; m],
            row_dual: vec![0.0; m],
        };
        if self.rhs.len() < m {
            let matrix = &lp.a_matrix_;
            for (col, &value) in solution.col_value.iter().enumerate() {
                for k in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                    solution.row_value[matrix.index_[k] as usize] += value * matrix.value_[k];
                }
            }
        }
        let mut ipx_row = 0;
        let mut slack = n;
        for (row, (&lower, &upper)) in lp.row_lower_.iter().zip(&lp.row_upper_).enumerate() {
            if !lower.is_finite() && !upper.is_finite() {
                continue;
            }
            if lower.is_finite() && upper.is_finite() && lower < upper {
                solution.row_value[row] = point.x[slack];
                solution.row_dual[row] = point.lower_dual[slack] - point.upper_dual[slack];
                slack += 1;
            } else {
                solution.row_value[row] = self.rhs[ipx_row] - point.slack[ipx_row];
                solution.row_dual[row] = point.y[ipx_row];
            }
            ipx_row += 1;
        }
        if lp.sense_ == ObjSense::Maximize {
            for dual in solution.col_dual.iter_mut().chain(&mut solution.row_dual) {
                *dual *= -1.0;
            }
        }
        solution
    }
}
