//! Port of the solver-independent part of `highs/lp_data/HighsSolution.{h,cpp}`:
//! KKT failures and their measures, the Glpsol and basis errors,
//! complementarity, the dual objective, `lpKktCheck`, basis refinement,
//! size checks, the KKT report and user column values.
//!
//! The functions that take a solver object (`formSimplexLpBasisAndFactor`,
//! `accommodateAlienBasis`, `resetModelStatusAndHighsInfo(HighsLpSolverObject&)`)
//! came with the simplex solver (stage 7f). Those that convert IPX solutions
//! (`ipxSolutionToHighsSolution`, `ipxBasicSolutionToHighsBasicSolution`)
//! come with IPX (Phase 10).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx::printf::{printf, Arg};
use crate::cxx::{max, min};
use crate::io::highs_io::{highs_log_dev, highs_log_user, K_HIGHS_LOG_DEV_LEVEL_INFO};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_utils::{assess_col_primal_solution, highs_var_type_to_string};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::model::highs_model::HighsModel;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::K_DEBUG_REPORT_OFF;
use crate::util::highs_utils::{highs_is_infinity, infeasibility};
use crate::cxx::ub;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_lp_utils::consider_scaling;
use crate::lp_data::highs_status::interpret_call_status;
use crate::util::hfactor::{FactorMatrix, HFactor};
use crate::util::hfactor_const::{K_DEFAULT_PIVOT_THRESHOLD, K_DEFAULT_PIVOT_TOLERANCE};

/// `kHighsSolutionLo`: `const uint8_t kHighsSolutionLo = -1`, so 255.
pub const K_HIGHS_SOLUTION_LO: u8 = 255;
/// `kHighsSolutionNo`.
pub const K_HIGHS_SOLUTION_NO: u8 = 0;
/// `kHighsSolutionUp`.
pub const K_HIGHS_SOLUTION_UP: u8 = 1;

/// `HighsError`. The fields have no initialisers in the original; every
/// path of the port sets them before they are read.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsError {
    pub absolute_value: f64,
    pub absolute_index: HighsInt,
    pub relative_value: f64,
    pub relative_index: HighsInt,
}

impl HighsError {
    /// `print(message)`.
    pub fn print(&self, message: &[u8]) {
        printf(
            "\n%s\nAbsolute value = %11.4g; index = %9d\nRelative value = %11.4g; index = %9d\n",
            &[
                Arg::S(message),
                Arg::F(self.absolute_value),
                Arg::I(self.absolute_index as i32 as i64),
                Arg::F(self.relative_value),
                Arg::I(self.relative_index as i32 as i64),
            ],
        );
    }

    /// `reset()`.
    pub fn reset(&mut self) {
        self.absolute_value = 0.0;
        self.absolute_index = 0;
        self.relative_value = 0.0;
        self.relative_index = 0;
    }

    /// `invalidate()`.
    pub fn invalidate(&mut self) {
        self.absolute_value = K_HIGHS_ILLEGAL_ERROR_VALUE;
        self.absolute_index = K_HIGHS_ILLEGAL_ERROR_INDEX;
        self.relative_value = K_HIGHS_ILLEGAL_ERROR_VALUE;
        self.relative_index = K_HIGHS_ILLEGAL_ERROR_INDEX;
    }
}

/// `HighsPrimalDualErrors` (no initialisers in the original either).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsPrimalDualErrors {
    pub num_nonzero_basic_duals: HighsInt,
    pub max_nonzero_basic_dual: f64,
    pub sum_nonzero_basic_duals: f64,
    pub num_off_bound_nonbasic: HighsInt,
    pub max_off_bound_nonbasic: f64,
    pub sum_off_bound_nonbasic: f64,
    pub glpsol_num_primal_residual_errors: HighsInt,
    pub glpsol_num_dual_residual_errors: HighsInt,
    pub glpsol_max_primal_residual: HighsError,
    pub glpsol_max_primal_infeasibility: HighsError,
    pub glpsol_max_dual_residual: HighsError,
    pub glpsol_max_dual_infeasibility: HighsError,
}

/// `getKktFailures(options, model, solution, basis, highs_info,
/// primal_dual_errors, get_residuals)`.
pub fn get_kkt_failures_model(
    options: &HighsOptions,
    model: &HighsModel,
    solution: &HighsSolution,
    basis: &HighsBasis,
    highs_info: &mut HighsInfo,
    primal_dual_errors: Option<&mut HighsPrimalDualErrors>,
    get_residuals: bool,
) {
    if model.is_qp() {
        get_qp_kkt_failures(options, model, solution, highs_info);
    } else {
        get_lp_kkt_failures(options, &model.lp_, solution, basis, highs_info, primal_dual_errors, get_residuals);
    }
}

/// `getQpKktFailures(options, model, solution, highs_info)`.
pub fn get_qp_kkt_failures(options: &HighsOptions, model: &HighsModel, solution: &HighsSolution, highs_info: &mut HighsInfo) {
    let mut gradient = Vec::new();
    model.objective_gradient(&solution.col_value, &mut gradient);
    get_kkt_failures(options, model.is_qp(), &model.lp_, &gradient, solution, highs_info, false);
}

/// `getLpKktFailures(options, lp, solution, basis, highs_info,
/// primal_dual_errors, get_residuals)`.
pub fn get_lp_kkt_failures(
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    highs_info: &mut HighsInfo,
    primal_dual_errors: Option<&mut HighsPrimalDualErrors>,
    get_residuals: bool,
) {
    get_kkt_failures(options, false, lp, &lp.col_cost_, solution, highs_info, get_residuals);
    if let Some(errors) = primal_dual_errors {
        get_primal_dual_basis_errors(options, lp, solution, basis, errors);
        get_primal_dual_glpsol_errors(options, lp, &lp.col_cost_, solution, errors);
    }
}

/// The tolerances of the KKT checks: an option `kkt_tolerance` other than
/// its default replaces the five of them.
struct KktTolerances {
    primal_feasibility: f64,
    dual_feasibility: f64,
    primal_residual: f64,
    dual_residual: f64,
    optimality: f64,
}

fn kkt_tolerances(options: &HighsOptions) -> KktTolerances {
    let mut t = KktTolerances {
        primal_feasibility: options.primal_feasibility_tolerance,
        dual_feasibility: options.dual_feasibility_tolerance,
        primal_residual: options.primal_residual_tolerance,
        dual_residual: options.dual_residual_tolerance,
        optimality: options.optimality_tolerance,
    };
    if options.kkt_tolerance != K_DEFAULT_KKT_TOLERANCE {
        let k = options.kkt_tolerance;
        t = KktTolerances { primal_feasibility: k, dual_feasibility: k, primal_residual: k, dual_residual: k, optimality: k };
    }
    t
}

/// `getKktFailures(options, is_qp, lp, gradient, solution, highs_info,
/// get_residuals)`: the infeasibilities, residuals and complementarity of
/// a solution, absolute and relative to the active cost and bound norms,
/// into the KKT records of `highs_info`, and the solution statuses.
pub fn get_kkt_failures(
    options: &HighsOptions,
    is_qp: bool,
    lp: &HighsLp,
    gradient: &[f64],
    solution: &HighsSolution,
    info: &mut HighsInfo,
    get_residuals: bool,
) {
    let tol = kkt_tolerances(options);
    let mip_feasibility_tolerance = options.mip_feasibility_tolerance;
    let have_primal_solution = solution.value_valid;
    let have_dual_solution = solution.dual_valid;
    let have_integrality = !lp.integrality_.is_empty();
    info.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    info.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    info.invalidate_kkt();
    let effective_costs;
    let m = &lp.a_matrix_;
    let has_free_singleton = lp.col_lower_.iter().zip(&lp.col_upper_).enumerate()
        .any(|(c, (&lo, &hi))| lo == -K_HIGHS_INF && hi == K_HIGHS_INF
            && lp.col_cost_[c] != 0.0 && m.start_[c + 1] - m.start_[c] == 1);
    let effective_costs = if has_free_singleton {
        effective_costs = get_effective_costs(lp, options);
        &effective_costs
    } else {
        &lp.col_cost_
    };
    if have_primal_solution {
        info.num_primal_infeasibilities = 0;
        info.max_primal_infeasibility = 0.0;
        info.sum_primal_infeasibilities = 0.0;
        info.num_semi_infeasibilities = 0;
        info.max_semi_infeasibility = 0.0;
        info.sum_semi_infeasibilities = 0.0;
        info.num_relative_primal_infeasibilities = 0;
        info.max_relative_primal_infeasibility = 0.0;
        if get_residuals {
            info.num_primal_residual_errors = 0;
            info.max_primal_residual_error = 0.0;
            info.num_relative_primal_residual_errors = 0;
            info.max_relative_primal_residual_error = 0.0;
        }
    }
    if have_dual_solution {
        info.num_dual_infeasibilities = 0;
        info.max_dual_infeasibility = 0.0;
        info.sum_dual_infeasibilities = 0.0;
        info.num_relative_dual_infeasibilities = 0;
        info.max_relative_dual_infeasibility = 0.0;
        if get_residuals {
            info.num_dual_residual_errors = 0;
            info.max_dual_residual_error = 0.0;
            info.num_relative_dual_residual_errors = 0;
            info.max_relative_dual_residual_error = 0.0;
        }
    }
    if !have_primal_solution {
        return;
    }
    let mut primal_activity: Vec<f64> = Vec::new();
    let mut dual_activity: Vec<f64> = Vec::new();
    if get_residuals {
        lp.a_matrix_.product_quad(&mut primal_activity, &solution.col_value, K_DEBUG_REPORT_OFF);
    }
    if get_residuals && have_dual_solution {
        lp.a_matrix_.product_transpose_quad(&mut dual_activity, &solution.row_dual, K_DEBUG_REPORT_OFF);
    }
    let mut max_col_primal_infeasibility = 0.0;
    let mut max_col_dual_infeasibility = 0.0;
    let mut max_relative_col_primal_infeasibility = 0.0;
    let mut max_relative_col_dual_infeasibility = 0.0;
    let mut cost = 0.0;
    let mut effective_cost = 0.0;
    let mut dual = 0.0;
    let mut integrality = HighsVarType::Continuous;
    let sense = lp.sense_ as i32 as f64;
    let nc = lp.num_col_;
    info.active_bound_norm = 0.0;
    info.active_cost_norm = 0.0;
    for pass in 0..2 {
        for i_var in 0..nc + lp.num_row_ {
            let is_col = i_var < nc;
            let (lower, upper, value);
            if is_col {
                let c = i_var as usize;
                cost = gradient[c];
                effective_cost = effective_costs[c];
                lower = lp.col_lower_[c];
                upper = lp.col_upper_[c];
                value = solution.col_value[c];
                if have_dual_solution {
                    dual = solution.col_dual[c];
                }
                if have_integrality {
                    integrality = lp.integrality_[c];
                }
                if pass == 0 {
                    if dual * dual < tol.dual_feasibility {
                        info.active_cost_norm = max(effective_cost.abs(), info.active_cost_norm);
                    }
                    if get_residuals && have_dual_solution {
                        let mut q = HighsCDouble::from(dual_activity[c]);
                        q -= gradient[c];
                        dual_activity[c] = f64::from(q);
                    }
                }
            } else {
                let r = (i_var - nc) as usize;
                lower = lp.row_lower_[r];
                upper = lp.row_upper_[r];
                value = solution.row_value[r];
                if have_dual_solution {
                    dual = solution.row_dual[r];
                }
                integrality = HighsVarType::Continuous;
            }
            dual *= sense;
            if pass == 0 {
                let active = kkt_active_bound(lower, upper, value, tol.primal_feasibility);
                if active == K_HIGHS_SOLUTION_LO {
                    info.active_bound_norm = max(lower.abs(), info.active_bound_norm);
                } else if active == K_HIGHS_SOLUTION_UP {
                    info.active_bound_norm = max(upper.abs(), info.active_bound_norm);
                }
            } else {
                // With a feasible continuous variable, these entries are
                // all zero. The active-bound norms were collected in pass 0.
                let at_feasible_bound = value >= lower && value <= upper
                    && (dual == 0.0 || lower == upper
                        || (!(lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF)
                            && if value < (lower + upper) * 0.5 { dual > 0.0 } else { dual < 0.0 }));
                let f = if !have_integrality && at_feasible_bound {
                    VariableKktFailures::default()
                } else {
                    get_variable_kkt_failures(
                        tol.primal_feasibility,
                        tol.dual_feasibility,
                        mip_feasibility_tolerance,
                        lower,
                        upper,
                        value,
                        dual,
                        integrality,
                    )
                };
                let primal_infeasibility = f.primal_infeasibility;
                if primal_infeasibility > 0.0 {
                    if primal_infeasibility > tol.primal_feasibility {
                        info.num_primal_infeasibilities += 1;
                    }
                    if info.max_primal_infeasibility < primal_infeasibility {
                        info.max_primal_infeasibility = primal_infeasibility;
                    }
                    info.sum_primal_infeasibilities += primal_infeasibility;
                    let mut relative_bound_measure = info.active_bound_norm;
                    if f.at_status == K_HIGHS_SOLUTION_NO {
                        if f.mid_status == K_HIGHS_SOLUTION_NO || f.mid_status == K_HIGHS_SOLUTION_LO {
                            relative_bound_measure = max(lower.abs(), relative_bound_measure);
                        } else {
                            relative_bound_measure = max(upper.abs(), relative_bound_measure);
                        }
                    }
                    let relative_primal_infeasibility = primal_infeasibility / (1.0 + relative_bound_measure);
                    if relative_primal_infeasibility > tol.primal_feasibility {
                        info.num_relative_primal_infeasibilities += 1;
                    }
                    if info.max_relative_primal_infeasibility < relative_primal_infeasibility {
                        info.max_relative_primal_infeasibility = relative_primal_infeasibility;
                    }
                }
                if f.semi_infeasibility > 0.0 {
                    info.num_semi_infeasibilities += 1;
                    if info.max_semi_infeasibility < f.semi_infeasibility {
                        info.max_semi_infeasibility = f.semi_infeasibility;
                    }
                    info.sum_semi_infeasibilities += f.semi_infeasibility;
                }
                if have_dual_solution && f.dual_infeasibility > 0.0 {
                    let dual_infeasibility = f.dual_infeasibility;
                    if dual_infeasibility > tol.dual_feasibility {
                        info.num_dual_infeasibilities += 1;
                    }
                    if info.max_dual_infeasibility < dual_infeasibility {
                        info.max_dual_infeasibility = dual_infeasibility;
                    }
                    info.sum_dual_infeasibilities += dual_infeasibility;
                    let mut relative_cost_measure = info.active_cost_norm;
                    if is_col && cost != 0.0 && dual * dual >= tol.dual_feasibility {
                        relative_cost_measure = max(effective_cost.abs(), relative_cost_measure);
                    }
                    let relative_dual_infeasibility = dual_infeasibility / (1.0 + relative_cost_measure);
                    if relative_dual_infeasibility > tol.dual_feasibility {
                        info.num_relative_dual_infeasibilities += 1;
                    }
                    if info.max_relative_dual_infeasibility < relative_dual_infeasibility {
                        info.max_relative_dual_infeasibility = relative_dual_infeasibility;
                    }
                }
                if !is_col && get_residuals {
                    let r = (i_var - nc) as usize;
                    let primal_residual_error = (primal_activity[r] - solution.row_value[r]).abs();
                    let relative_primal_residual_error = primal_residual_error / (1.0 + info.active_bound_norm);
                    if primal_residual_error > tol.primal_residual {
                        info.num_primal_residual_errors += 1;
                    }
                    if info.max_primal_residual_error < primal_residual_error {
                        info.max_primal_residual_error = primal_residual_error;
                    }
                    if relative_primal_residual_error > tol.primal_residual {
                        info.num_relative_primal_residual_errors += 1;
                    }
                    if info.max_relative_primal_residual_error < relative_primal_residual_error {
                        info.max_relative_primal_residual_error = relative_primal_residual_error;
                    }
                }
                if is_col && get_residuals && have_dual_solution {
                    let c = i_var as usize;
                    let dual_residual_error = (dual_activity[c] + solution.col_dual[c]).abs();
                    let relative_dual_residual_error = dual_residual_error / (1.0 + info.active_cost_norm);
                    if dual_residual_error > tol.dual_residual {
                        info.num_dual_residual_errors += 1;
                    }
                    if info.max_dual_residual_error < dual_residual_error {
                        info.max_dual_residual_error = dual_residual_error;
                    }
                    if relative_dual_residual_error > tol.dual_residual {
                        info.num_relative_dual_residual_errors += 1;
                    }
                    if info.max_relative_dual_residual_error < relative_dual_residual_error {
                        info.max_relative_dual_residual_error = relative_dual_residual_error;
                    }
                }
            }
            if pass == 1 && i_var == nc - 1 {
                max_col_primal_infeasibility = info.max_primal_infeasibility;
                max_col_dual_infeasibility = info.max_dual_infeasibility;
                max_relative_col_primal_infeasibility = info.max_relative_primal_infeasibility;
                max_relative_col_dual_infeasibility = info.max_relative_dual_infeasibility;
                info.max_primal_infeasibility = 0.0;
                info.max_dual_infeasibility = 0.0;
                info.max_relative_primal_infeasibility = 0.0;
                info.max_relative_dual_infeasibility = 0.0;
            }
        }
    }
    let max_row_primal_infeasibility = info.max_primal_infeasibility;
    let max_row_dual_infeasibility = info.max_dual_infeasibility;
    let max_relative_row_primal_infeasibility = info.max_relative_primal_infeasibility;
    let max_relative_row_dual_infeasibility = info.max_relative_dual_infeasibility;
    info.max_primal_infeasibility = max(max_col_primal_infeasibility, max_row_primal_infeasibility);
    info.max_dual_infeasibility = max(max_col_dual_infeasibility, max_row_dual_infeasibility);
    info.max_relative_primal_infeasibility = max(max_relative_col_primal_infeasibility, max_relative_row_primal_infeasibility);
    info.max_relative_dual_infeasibility = max(max_relative_col_dual_infeasibility, max_relative_row_dual_infeasibility);
    if have_dual_solution {
        let (mut n, mut m) = (0, 0.0);
        get_complementarity_violations(lp, solution, tol.optimality, &mut n, &mut m);
        info.num_complementarity_violations = n;
        info.max_complementarity_violation = m;
    }
    if have_dual_solution {
        let gradient_p = if is_qp { Some(gradient) } else { None };
        let primal_objective_value = info.objective_function_value;
        let mut dual_objective_value = 0.0;
        compute_dual_objective_value(gradient_p, lp, solution, &mut dual_objective_value);
        let abs_objective_difference = (primal_objective_value - dual_objective_value).abs();
        let primal_less_offset = primal_objective_value - lp.offset_;
        let dual_less_offset = dual_objective_value - lp.offset_;
        let denominator = 1.0 + primal_less_offset.abs() + dual_less_offset.abs();
        info.primal_dual_objective_error = abs_objective_difference / denominator;
    }
    if options.log_dev_level.get() > 0 {
        let lo = &options.log_options;
        let i = HighsLogType::Info;
        highs_log_dev(
            lo,
            i,
            "getKktFailures:: cost norm = %8.3g; bound norm = %8.3g\n",
            &[Arg::F(info.active_cost_norm), Arg::F(info.active_bound_norm)],
        );
        highs_log_dev(
            lo,
            i,
            "getKktFailures:                      LP  (abs / rel)         Col (abs / rel)         Row (abs / rel)\n",
            &[],
        );
        highs_log_dev(
            lo,
            i,
            "getKktFailures: primal infeasibility %8.3g / %8.3g     %8.3g / %8.3g     %8.3g / %8.3g\n",
            &[
                Arg::F(info.max_primal_infeasibility),
                Arg::F(info.max_relative_primal_infeasibility),
                Arg::F(max_col_primal_infeasibility),
                Arg::F(max_relative_col_primal_infeasibility),
                Arg::F(max_row_primal_infeasibility),
                Arg::F(max_relative_row_primal_infeasibility),
            ],
        );
        if have_dual_solution {
            highs_log_dev(
                lo,
                i,
                "getKktFailures:   dual infeasibility %8.3g / %8.3g     %8.3g / %8.3g     %8.3g / %8.3g\n",
                &[
                    Arg::F(info.max_dual_infeasibility),
                    Arg::F(info.max_relative_dual_infeasibility),
                    Arg::F(max_col_dual_infeasibility),
                    Arg::F(max_relative_col_dual_infeasibility),
                    Arg::F(max_row_dual_infeasibility),
                    Arg::F(max_relative_row_dual_infeasibility),
                ],
            );
        }
        if get_residuals {
            highs_log_dev(
                lo,
                i,
                "getKktFailures: primal residual      %8.3g / %8.3g\n",
                &[Arg::F(info.max_primal_residual_error), Arg::F(info.max_relative_primal_residual_error)],
            );
            if have_dual_solution {
                highs_log_dev(
                    lo,
                    i,
                    "getKktFailures:   dual residual      %8.3g / %8.3g\n",
                    &[Arg::F(info.max_dual_residual_error), Arg::F(info.max_relative_dual_residual_error)],
                );
            }
        }
        if !is_qp && have_dual_solution {
            highs_log_dev(lo, i, "getKktFailures: objective gap        %8.3g\n", &[Arg::F(info.primal_dual_objective_error)]);
        }
    }
    info.primal_solution_status = if info.num_primal_infeasibilities + info.num_semi_infeasibilities != 0 {
        K_SOLUTION_STATUS_INFEASIBLE as HighsInt
    } else {
        K_SOLUTION_STATUS_FEASIBLE as HighsInt
    };
    if have_dual_solution {
        info.dual_solution_status = if info.num_dual_infeasibilities != 0 {
            K_SOLUTION_STATUS_INFEASIBLE as HighsInt
        } else {
            K_SOLUTION_STATUS_FEASIBLE as HighsInt
        };
    }
}

/// The outputs of `getVariableKktFailures`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VariableKktFailures {
    pub primal_infeasibility: f64,
    pub dual_infeasibility: f64,
    pub semi_infeasibility: f64,
    pub at_status: u8,
    pub mid_status: u8,
}

fn kkt_active_bound(lower: f64, upper: f64, value: f64, primal_tolerance: f64) -> u8 {
    let lower_residual = (lower - value).abs();
    if lower_residual * lower_residual <= primal_tolerance {
        return K_HIGHS_SOLUTION_LO;
    }
    let upper_residual = (value - upper).abs();
    if upper_residual * upper_residual <= primal_tolerance {
        K_HIGHS_SOLUTION_UP
    } else {
        K_HIGHS_SOLUTION_NO
    }
}

/// `getVariableKktFailures(primal_feasibility_tolerance,
/// dual_feasibility_tolerance, mip_feasibility_tolerance, lower, upper,
/// value, dual, integrality, ...)`: whether the value is at a bound or on
/// which side of the middle it lies, and its infeasibilities.
#[allow(clippy::too_many_arguments)]
pub fn get_variable_kkt_failures(
    primal_feasibility_tolerance: f64,
    _dual_feasibility_tolerance: f64,
    mip_feasibility_tolerance: f64,
    lower: f64,
    upper: f64,
    value: f64,
    dual: f64,
    integrality: HighsVarType,
) -> VariableKktFailures {
    let mut f = VariableKktFailures {
        primal_infeasibility: infeasibility(lower, value, upper, primal_feasibility_tolerance).1,
        ..Default::default()
    };
    f.at_status = kkt_active_bound(lower, upper, value, primal_feasibility_tolerance);
    f.mid_status = K_HIGHS_SOLUTION_NO;
    if lower < upper {
        let length = upper - lower;
        if lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF {
            f.dual_infeasibility = dual.abs();
        } else if length * length > primal_feasibility_tolerance {
            let middle = (lower + upper) * 0.5;
            if value < middle {
                f.mid_status = K_HIGHS_SOLUTION_LO;
                f.dual_infeasibility = max(-dual, 0.0);
            } else {
                f.mid_status = K_HIGHS_SOLUTION_UP;
                f.dual_infeasibility = max(dual, 0.0);
            }
        } else {
            f.dual_infeasibility = 0.0;
        }
    } else {
        f.dual_infeasibility = 0.0;
    }
    let semi_variable = integrality == HighsVarType::SemiContinuous || integrality == HighsVarType::SemiInteger;
    let mid = max(primal_feasibility_tolerance, lower * 0.5);
    if semi_variable {
        f.primal_infeasibility = 0.0;
        f.semi_infeasibility = 0.0;
        if value < mid {
            f.semi_infeasibility = value.abs();
            if f.semi_infeasibility < mip_feasibility_tolerance {
                f.semi_infeasibility = 0.0;
            }
        } else {
            if value < lower {
                f.semi_infeasibility = lower - value;
            } else if value > upper {
                f.semi_infeasibility = value - upper;
            }
            if f.semi_infeasibility < primal_feasibility_tolerance {
                f.semi_infeasibility = 0.0;
            }
        }
    }
    f
}

/// `getEffectiveCosts(lp, options)`: costs after free column singletons in
/// equality rows have passed their cost to the row's other columns, until
/// no such singleton is left. Domain: a column-wise matrix.
pub fn get_effective_costs(lp: &HighsLp, _options: &HighsOptions) -> Vec<f64> {
    const K_USED: HighsInt = -2;
    const K_FREE: HighsInt = -1;
    let m = &lp.a_matrix_;
    let nc = lp.num_col_ as usize;
    let mut effective_costs = lp.col_cost_.clone();
    let mut col_count: Vec<HighsInt> = (0..nc).map(|c| m.start_[c + 1] - m.start_[c]).collect();
    let mut row_id: Vec<HighsInt> = vec![K_FREE; lp.num_row_ as usize];
    let mut row_of_id: Vec<HighsInt> = Vec::new();
    let mut col_of_id: Vec<HighsInt> = Vec::new();
    let mut row_mu_of_id: Vec<f64> = Vec::new();
    loop {
        col_of_id.clear();
        row_of_id.clear();
        row_mu_of_id.clear();
        let mut num_id: HighsInt = 0;
        for c in 0..nc {
            let free_column_singleton = col_count[c] == 1
                && lp.col_lower_[c] == -K_HIGHS_INF
                && lp.col_upper_[c] == K_HIGHS_INF
                && effective_costs[c] != 0.0;
            if !free_column_singleton {
                continue;
            }
            let mut i_el = m.start_[c];
            let mut i_row: HighsInt = -1;
            while i_el < m.start_[c + 1] {
                let this_row = m.index_[i_el as usize];
                if row_id[this_row as usize] == K_FREE {
                    i_row = this_row;
                    break;
                }
                i_el += 1;
            }
            if i_row < 0 {
                continue;
            }
            let r = i_row as usize;
            if lp.row_lower_[r] != lp.row_upper_[r] {
                continue;
            }
            col_count[c] = 0;
            col_of_id.push(c as HighsInt);
            row_of_id.push(i_row);
            row_mu_of_id.push(effective_costs[c] / m.value_[i_el as usize]);
            row_id[r] = num_id;
            num_id += 1;
        }
        if num_id == 0 {
            break;
        }
        for c in 0..nc {
            if col_count[c] == 0 {
                continue;
            }
            for el in m.start_[c] as usize..m.start_[c + 1] as usize {
                let id = row_id[m.index_[el] as usize];
                if id < 0 {
                    continue;
                }
                let row_mu = row_mu_of_id[id as usize];
                col_count[c] -= 1;
                effective_costs[c] -= row_mu * m.value_[el];
            }
        }
        for id in 0..num_id as usize {
            row_id[row_of_id[id] as usize] = K_USED;
            effective_costs[col_of_id[id] as usize] = 0.0;
        }
    }
    effective_costs
}

/// `getPrimalDualGlpsolErrors(options, lp, gradient, solution,
/// primal_dual_errors)`: the largest absolute and relative primal and dual
/// infeasibilities with their variables, for the Glpsol report. The
/// residual sums are formed but, as in the original, not used.
pub fn get_primal_dual_glpsol_errors(
    options: &HighsOptions,
    lp: &HighsLp,
    gradient: &[f64],
    solution: &HighsSolution,
    e: &mut HighsPrimalDualErrors,
) {
    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let dual_feasibility_tolerance = options.dual_feasibility_tolerance;
    let mip_feasibility_tolerance = options.mip_feasibility_tolerance;
    e.glpsol_max_primal_infeasibility.invalidate();
    e.glpsol_max_dual_infeasibility.invalidate();
    let have_primal_solution = solution.value_valid;
    let have_dual_solution = solution.dual_valid;
    let have_integrality = !lp.integrality_.is_empty();
    if have_primal_solution {
        e.glpsol_max_primal_infeasibility.absolute_value = 0.0;
        e.glpsol_max_primal_infeasibility.reset();
        if have_dual_solution {
            e.glpsol_max_dual_infeasibility.absolute_value = 0.0;
            e.glpsol_max_dual_infeasibility.reset();
        }
    }
    if have_primal_solution {
        e.glpsol_num_primal_residual_errors = 0;
        e.glpsol_max_primal_residual.absolute_value = 0.0;
        e.glpsol_max_primal_residual.relative_value = 0.0;
        e.glpsol_max_primal_residual.reset();
    } else {
        e.glpsol_num_primal_residual_errors = K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        e.glpsol_max_primal_residual.absolute_value = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        e.glpsol_max_primal_residual.relative_value = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        e.glpsol_max_primal_residual.invalidate();
    }
    if have_dual_solution {
        e.glpsol_num_dual_residual_errors = 0;
        e.glpsol_max_dual_residual.absolute_value = 0.0;
        e.glpsol_max_dual_residual.relative_value = 0.0;
        e.glpsol_max_dual_residual.reset();
    } else {
        e.glpsol_num_dual_residual_errors = K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        e.glpsol_max_dual_residual.absolute_value = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        e.glpsol_max_dual_residual.relative_value = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        e.glpsol_max_dual_residual.invalidate();
    }
    if !have_primal_solution {
        return;
    }
    let nc = lp.num_col_;
    let mut primal_positive_sum = vec![0.0; lp.num_row_ as usize];
    let mut primal_negative_sum = vec![0.0; lp.num_row_ as usize];
    let (mut dual_positive_sum, mut dual_negative_sum) = (Vec::new(), Vec::new());
    if have_dual_solution {
        dual_positive_sum = vec![0.0; nc as usize];
        dual_negative_sum = vec![0.0; nc as usize];
    }
    let mut dual = 0.0;
    let mut integrality = HighsVarType::Continuous;
    let sense = lp.sense_ as i32 as f64;
    for i_var in 0..nc + lp.num_row_ {
        let (lower, upper, value);
        if i_var < nc {
            let c = i_var as usize;
            lower = lp.col_lower_[c];
            upper = lp.col_upper_[c];
            value = solution.col_value[c];
            if have_dual_solution {
                dual = solution.col_dual[c];
            }
            if have_integrality {
                integrality = lp.integrality_[c];
            }
        } else {
            let r = (i_var - nc) as usize;
            lower = lp.row_lower_[r];
            upper = lp.row_upper_[r];
            value = solution.row_value[r];
            if have_dual_solution {
                dual = solution.row_dual[r];
            }
            integrality = HighsVarType::Continuous;
        }
        dual *= sense;
        let f = get_variable_kkt_failures(
            primal_feasibility_tolerance,
            dual_feasibility_tolerance,
            mip_feasibility_tolerance,
            lower,
            upper,
            value,
            dual,
            integrality,
        );
        let primal_infeasibility = max(f.primal_infeasibility, f.semi_infeasibility);
        let mut relative_primal_infeasibility = 0.0;
        if f.mid_status == K_HIGHS_SOLUTION_LO {
            relative_primal_infeasibility = primal_infeasibility / (1.0 + lower.abs());
        } else if f.mid_status == K_HIGHS_SOLUTION_UP {
            relative_primal_infeasibility = primal_infeasibility / (1.0 + upper.abs());
        } else if lower > -K_HIGHS_INF {
            relative_primal_infeasibility = primal_infeasibility / (1.0 + lower.abs());
        }
        let p = &mut e.glpsol_max_primal_infeasibility;
        if p.absolute_value < primal_infeasibility {
            p.absolute_value = primal_infeasibility;
            p.absolute_index = i_var;
        }
        if p.relative_value < relative_primal_infeasibility {
            p.relative_value = relative_primal_infeasibility;
            p.relative_index = i_var;
        }
        if have_dual_solution {
            let d = &mut e.glpsol_max_dual_infeasibility;
            if d.absolute_value < f.dual_infeasibility {
                d.absolute_value = f.dual_infeasibility;
                d.absolute_index = i_var;
            }
        }
        if i_var < nc {
            let c = i_var as usize;
            if have_dual_solution {
                if gradient[c] > 0.0 {
                    dual_positive_sum[c] = gradient[c];
                } else {
                    dual_negative_sum[c] = -gradient[c];
                }
            }
            let m = &lp.a_matrix_;
            for el in m.start_[c] as usize..m.start_[c + 1] as usize {
                let r = m.index_[el] as usize;
                let a_value = m.value_[el];
                let term = value * a_value;
                if term > 0.0 {
                    primal_positive_sum[r] += term;
                } else {
                    primal_negative_sum[r] -= term;
                }
                if have_dual_solution {
                    let term = -solution.row_dual[r] * a_value;
                    if term > 0.0 {
                        dual_positive_sum[c] += term;
                    } else {
                        dual_negative_sum[c] -= term;
                    }
                }
            }
        }
    }
    e.glpsol_max_dual_infeasibility.relative_value = e.glpsol_max_dual_infeasibility.absolute_value;
    e.glpsol_max_dual_infeasibility.relative_index = e.glpsol_max_dual_infeasibility.absolute_index;
}

/// `getPrimalDualBasisErrors(options, lp, solution, basis,
/// primal_dual_errors)`: nonzero duals of basic variables and nonbasic
/// values off their bounds.
pub fn get_primal_dual_basis_errors(
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    e: &mut HighsPrimalDualErrors,
) {
    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let have_primal_solution = solution.value_valid;
    let have_basis = basis.valid;
    if have_basis {
        e.num_nonzero_basic_duals = 0;
        e.max_nonzero_basic_dual = 0.0;
        e.sum_nonzero_basic_duals = 0.0;
        e.num_off_bound_nonbasic = 0;
        e.max_off_bound_nonbasic = 0.0;
        e.sum_off_bound_nonbasic = 0.0;
    } else {
        e.num_nonzero_basic_duals = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        e.max_nonzero_basic_dual = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        e.sum_nonzero_basic_duals = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        e.num_off_bound_nonbasic = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        e.max_off_bound_nonbasic = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        e.sum_off_bound_nonbasic = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    }
    if !have_primal_solution || !have_basis {
        return;
    }
    let nc = lp.num_col_;
    let sense = lp.sense_ as i32 as f64;
    for i_var in 0..nc + lp.num_row_ {
        let (lower, upper, value, mut dual, status);
        if i_var < nc {
            let c = i_var as usize;
            lower = lp.col_lower_[c];
            upper = lp.col_upper_[c];
            value = solution.col_value[c];
            dual = solution.col_dual[c];
            status = basis.col_status[c];
        } else {
            let r = (i_var - nc) as usize;
            lower = lp.row_lower_[r];
            upper = lp.row_upper_[r];
            value = solution.row_value[r];
            dual = solution.row_dual[r];
            status = basis.row_status[r];
        }
        let value_residual = min((lower - value).abs(), (value - upper).abs());
        dual *= sense;
        let mut status_value_ok = true;
        if status == HighsBasisStatus::Lower {
            if lower.abs() / primal_feasibility_tolerance < 1e-16 {
                status_value_ok = value >= lower - primal_feasibility_tolerance && value <= lower + primal_feasibility_tolerance;
            }
        } else if status == HighsBasisStatus::Upper && upper.abs() / primal_feasibility_tolerance < 1e-16 {
            status_value_ok = value >= upper - primal_feasibility_tolerance && value <= upper + primal_feasibility_tolerance;
        }
        if !status_value_ok {
            highs_log_user(
                &options.log_options,
                HighsLogType::Error,
                "getPrimalDualBasisErrors: %s %d status-value error: [%23.18g; %23.18g; %23.18g] has residual %g\n",
                &[
                    Arg::S(if i_var < nc { b"Column" } else { b"Row   " }),
                    Arg::I(if i_var < nc { i_var as i32 } else { (i_var - nc) as i32 } as i64),
                    Arg::F(lower),
                    Arg::F(value),
                    Arg::F(upper),
                    Arg::F(value_residual),
                ],
            );
        }
        if status == HighsBasisStatus::Basic {
            let abs_basic_dual = dual.abs();
            if abs_basic_dual > 0.0 {
                e.num_nonzero_basic_duals += 1;
                e.max_nonzero_basic_dual = max(abs_basic_dual, e.max_nonzero_basic_dual);
                e.sum_nonzero_basic_duals += abs_basic_dual;
            }
        } else {
            let off_bound_nonbasic = value_residual;
            if off_bound_nonbasic > 0.0 {
                e.num_off_bound_nonbasic += 1;
            }
            e.max_off_bound_nonbasic = max(off_bound_nonbasic, e.max_off_bound_nonbasic);
            e.sum_off_bound_nonbasic += off_bound_nonbasic;
        }
    }
}

/// `getComplementarityViolations(lp, solution, optimality_tolerance, num,
/// max)`: products of the distance to the nearer bound and the dual.
pub fn get_complementarity_violations(
    lp: &HighsLp,
    solution: &HighsSolution,
    optimality_tolerance: f64,
    num_complementarity_violation: &mut HighsInt,
    max_complementarity_violation: &mut f64,
) -> bool {
    *num_complementarity_violation = K_HIGHS_ILLEGAL_COMPLEMENTARITY_COUNT;
    *max_complementarity_violation = K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION;
    if !solution.dual_valid {
        return false;
    }
    *num_complementarity_violation = 0;
    *max_complementarity_violation = 0.0;
    let nc = lp.num_col_;
    for i_var in 0..nc + lp.num_row_ {
        let is_col = i_var < nc;
        let r = (i_var - nc) as usize;
        let c = i_var as usize;
        let primal = if is_col { solution.col_value[c] } else { solution.row_value[r] };
        let dual = if is_col { solution.col_dual[c] } else { solution.row_dual[r] };
        let lower = if is_col { lp.col_lower_[c] } else { lp.row_lower_[r] };
        let upper = if is_col { lp.col_upper_[c] } else { lp.row_upper_[r] };
        let primal_residual = if lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF {
            1.0
        } else {
            let mid = (lower + upper) * 0.5;
            if primal < mid {
                (lower - primal).abs()
            } else {
                (upper - primal).abs()
            }
        };
        let complementarity_violation = primal_residual * dual.abs();
        if complementarity_violation > optimality_tolerance {
            *num_complementarity_violation += 1;
        }
        *max_complementarity_violation = max(complementarity_violation, *max_complementarity_violation);
    }
    true
}

/// Check the quiet node LP's feasible basic solution in one pass. The
/// general path still checks larger residuals, free singleton costs and
/// cases where relative infeasibility depends on individual variables.
pub(crate) fn check_clean_node_basis(
    info: &mut HighsInfo,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    options: &HighsOptions,
) -> bool {
    if !basis.valid || !solution.value_valid || !solution.dual_valid
        || !lp.integrality_.is_empty() || options.highs_debug_level != 0
        || options.highs_analysis_level != 0 || options.log_options.output_flag()
    {
        return false;
    }
    let nc = lp.num_col_ as usize;
    let nr = lp.num_row_ as usize;
    let tol = kkt_tolerances(options);
    if !(0.0 < tol.primal_feasibility && tol.primal_feasibility < 1.0
        && 0.0 < tol.dual_feasibility && tol.dual_feasibility < 1.0)
    {
        return false;
    }
    let sense = lp.sense_ as i32 as f64;
    let cols = (0..nc).map(|j| (
        lp.col_lower_[j], lp.col_upper_[j], solution.col_value[j], solution.col_dual[j], lp.col_cost_[j],
    ));
    let rows = (0..nr).map(|i| (
        lp.row_lower_[i], lp.row_upper_[i], solution.row_value[i], solution.row_dual[i], 0.0,
    ));
    let mut primal_obj = HighsCDouble::from(lp.offset_);
    let mut dual_obj = HighsCDouble::from(lp.offset_);
    let mut active_cost_norm = 0.0;
    let mut active_bound_norm = 0.0;
    let mut max_primal = 0.0_f64;
    let mut sum_primal = 0.0;
    let mut max_dual = 0.0_f64;
    let mut sum_dual = 0.0;
    let mut max_complementarity = 0.0_f64;
    for (j, (lo, hi, x, price, cost)) in cols.chain(rows).enumerate() {
        if !x.is_finite() || !price.is_finite() {
            return false;
        }
        let residual = max(max(lo - x, x - hi), 0.0);
        if residual > tol.primal_feasibility {
            return false;
        }
        max_primal = max(max_primal, residual);
        sum_primal += residual;
        let free = lo == -K_HIGHS_INF && hi == K_HIGHS_INF;
        if j < nc && cost != 0.0 {
            if free && lp.a_matrix_.start_[j + 1] - lp.a_matrix_.start_[j] == 1 {
                return false;
            }
            if x != 0.0 {
                primal_obj += HighsCDouble::from(cost) * x;
            }
        }
        if price * price < tol.dual_feasibility {
            active_cost_norm = max(cost.abs(), active_cost_norm);
        }
        if price != 0.0 {
            let at_lower = x < (lo + hi) * 0.5;
            let bound = if free { 1.0 } else if at_lower { lo } else { hi };
            let signed_price = sense * price;
            let width = hi - lo;
            let dual_residual = if free {
                price.abs()
            } else if width * width > tol.primal_feasibility && at_lower != (signed_price > 0.0) {
                price.abs()
            } else {
                0.0
            };
            let slack = if free { 1.0 } else { (x - bound).abs() };
            let complementarity = slack * price.abs();
            if dual_residual > tol.dual_feasibility || complementarity > tol.optimality {
                return false;
            }
            max_dual = max(max_dual, dual_residual);
            sum_dual += dual_residual;
            max_complementarity = max(max_complementarity, complementarity);
            dual_obj += HighsCDouble::from(bound) * price;
        }
        match kkt_active_bound(lo, hi, x, tol.primal_feasibility) {
            K_HIGHS_SOLUTION_LO => active_bound_norm = max(lo.abs(), active_bound_norm),
            K_HIGHS_SOLUTION_UP => active_bound_norm = max(hi.abs(), active_bound_norm),
            _ => {}
        }
    }
    let primal_obj = f64::from(primal_obj);
    let dual_obj = f64::from(dual_obj);
    let gap = (primal_obj - dual_obj).abs()
        / (1.0 + (primal_obj - lp.offset_).abs() + (dual_obj - lp.offset_).abs());
    if !gap.is_finite() || gap > tol.optimality {
        return false;
    }
    info.invalidate_kkt();
    info.objective_function_value = primal_obj;
    info.primal_solution_status = K_SOLUTION_STATUS_FEASIBLE as HighsInt;
    info.dual_solution_status = K_SOLUTION_STATUS_FEASIBLE as HighsInt;
    info.num_primal_infeasibilities = 0;
    info.max_primal_infeasibility = max_primal;
    info.sum_primal_infeasibilities = sum_primal;
    info.num_dual_infeasibilities = 0;
    info.max_dual_infeasibility = max_dual;
    info.sum_dual_infeasibilities = sum_dual;
    info.num_semi_infeasibilities = 0;
    info.max_semi_infeasibility = 0.0;
    info.sum_semi_infeasibilities = 0.0;
    info.num_relative_primal_infeasibilities = 0;
    // A nonzero residual accepted above is strictly on an active bound,
    // or has a squared price below the configured dual tolerance.
    info.max_relative_primal_infeasibility = max_primal / (1.0 + active_bound_norm);
    info.num_relative_dual_infeasibilities = 0;
    info.max_relative_dual_infeasibility = max_dual / (1.0 + active_cost_norm);
    info.num_complementarity_violations = 0;
    info.max_complementarity_violation = max_complementarity;
    info.primal_dual_objective_error = gap;
    info.active_bound_norm = active_bound_norm;
    info.active_cost_norm = active_cost_norm;
    true
}

/// `lpNoBasisKktCheck(model_status, info, lp, solution, options, message)`.
pub fn lp_no_basis_kkt_check(
    model_status: &mut HighsModelStatus,
    info: &mut HighsInfo,
    lp: &HighsLp,
    solution: &HighsSolution,
    options: &HighsOptions,
    message: &[u8],
) {
    let basis = HighsBasis::default();
    lp_kkt_check(model_status, info, lp, solution, &basis, options, message);
}

/// `lpKktCheck(model_status, info, lp, solution, basis, options, message)`:
/// the KKT failures of an LP solution, reported, and the solution and
/// model statuses they imply.
pub fn lp_kkt_check(
    model_status: &mut HighsModelStatus,
    info: &mut HighsInfo,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    options: &HighsOptions,
    message: &[u8],
) {
    if !solution.value_valid {
        return;
    }
    let lo = &options.log_options;
    let tol = kkt_tolerances(options);
    let w = HighsLogType::Warning;
    info.objective_function_value = lp.objective_value(&solution.col_value);
    let get_residuals = !basis.valid;
    get_lp_kkt_failures(options, lp, solution, basis, info, None, get_residuals);
    if *model_status == HighsModelStatus::Optimal {
        report_kkt_failures(lp, options, info, message);
    }
    if *model_status == HighsModelStatus::UnboundedOrInfeasible
        && info.num_primal_infeasibilities == 0
        && (!get_residuals || info.num_primal_residual_errors == 0)
    {
        *model_status = HighsModelStatus::Unbounded;
    }
    let was_optimal = *model_status == HighsModelStatus::Optimal;
    let mut written_optimality_error_header = false;
    let mut found_optimality_error = || {
        if !was_optimal || written_optimality_error_header {
            return;
        }
        highs_log_user(lo, w, "LP solver claims optimality, but with\n", &[]);
        written_optimality_error_header = true;
    };
    let mut max_primal_tolerance_relative_violation: f64 = 0.0;
    let mut max_dual_tolerance_relative_violation: f64 = 0.0;
    let mut primal_dual_objective_tolerance_relative_violation = 0.0;
    let max_allowed_tolerance_relative_violation = 1e2;
    let i32_of = |v: HighsInt| Arg::I(v as i32 as i64);
    if basis.valid {
        if info.num_primal_infeasibilities > 0 {
            max_primal_tolerance_relative_violation =
                max(info.max_primal_infeasibility / tol.primal_feasibility, max_primal_tolerance_relative_violation);
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "   num/max/sum %6d / %8.3g / %8.3g primal infeasibilities       (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_primal_infeasibilities),
                        Arg::F(info.max_primal_infeasibility),
                        Arg::F(info.sum_primal_infeasibilities),
                        Arg::F(tol.primal_feasibility),
                    ],
                );
            }
        }
        if info.num_dual_infeasibilities > 0 {
            max_dual_tolerance_relative_violation =
                max(info.max_dual_infeasibility / tol.dual_feasibility, max_dual_tolerance_relative_violation);
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "   num/max/sum %6d / %8.3g / %8.3g   dual infeasibilities       (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_dual_infeasibilities),
                        Arg::F(info.max_dual_infeasibility),
                        Arg::F(info.sum_dual_infeasibilities),
                        Arg::F(tol.dual_feasibility),
                    ],
                );
            }
        }
        let mut unexpected_error_if_optimal = info.num_complementarity_violations != 0;
        let mut local_dual_objective = 0.0;
        if info.primal_dual_objective_error > tol.optimality {
            compute_dual_objective_value(None, lp, solution, &mut local_dual_objective);
            if info.objective_function_value * info.objective_function_value > tol.optimality
                && local_dual_objective * local_dual_objective > tol.optimality
            {
                unexpected_error_if_optimal = true;
            }
        }
        let have_residual_errors = info.num_primal_residual_errors != K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        if have_residual_errors {
            unexpected_error_if_optimal = unexpected_error_if_optimal
                || info.num_relative_primal_residual_errors != 0
                || info.num_relative_dual_residual_errors != 0;
            max_primal_tolerance_relative_violation =
                max(info.max_relative_primal_residual_error / tol.primal_residual, max_primal_tolerance_relative_violation);
            max_dual_tolerance_relative_violation =
                max(info.max_relative_dual_residual_error / tol.dual_residual, max_dual_tolerance_relative_violation);
        }
        primal_dual_objective_tolerance_relative_violation = info.primal_dual_objective_error / tol.optimality;
        if was_optimal && unexpected_error_if_optimal {
            highs_log_user(
                lo,
                w,
                "Optimal basic solution has %d complementarity violations and %g primal dual objective error from primal (dual) objective = %g (%g)\n",
                &[
                    i32_of(info.num_complementarity_violations),
                    Arg::F(info.primal_dual_objective_error),
                    Arg::F(info.objective_function_value),
                    Arg::F(local_dual_objective),
                ],
            );
            if have_residual_errors {
                highs_log_user(
                    lo,
                    w,
                    "   num/max %6d / %8.3g  relative primal residual errors         (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_relative_primal_residual_errors),
                        Arg::F(info.max_relative_primal_residual_error),
                        Arg::F(tol.primal_residual),
                    ],
                );
                highs_log_user(
                    lo,
                    w,
                    "   num/max %6d / %8.3g  relative   dual residual errors         (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_relative_dual_residual_errors),
                        Arg::F(info.max_relative_dual_residual_error),
                        Arg::F(tol.dual_residual),
                    ],
                );
            }
        }
        if info.num_primal_infeasibilities == 0 {
            info.primal_solution_status = K_SOLUTION_STATUS_FEASIBLE as HighsInt;
        }
        if info.num_dual_infeasibilities == 0 {
            info.dual_solution_status = K_SOLUTION_STATUS_FEASIBLE as HighsInt;
        }
        if max_primal_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            info.primal_solution_status = K_SOLUTION_STATUS_INFEASIBLE as HighsInt;
        }
        if max_dual_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            info.dual_solution_status = K_SOLUTION_STATUS_INFEASIBLE as HighsInt;
        }
    } else {
        let mut v = info.max_relative_primal_infeasibility / tol.primal_feasibility;
        max_primal_tolerance_relative_violation = max(v, max_primal_tolerance_relative_violation);
        if info.num_relative_primal_infeasibilities > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "   num/max %6d / %8.3g relative primal infeasibilities (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_relative_primal_infeasibilities),
                        Arg::F(info.max_relative_primal_infeasibility),
                        Arg::F(tol.primal_feasibility),
                    ],
                );
            }
        }
        v = info.max_relative_dual_infeasibility / tol.dual_feasibility;
        max_dual_tolerance_relative_violation = max(v, max_dual_tolerance_relative_violation);
        if info.num_relative_dual_infeasibilities > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "   num/max %6d / %8.3g relative   dual infeasibilities (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_relative_dual_infeasibilities),
                        Arg::F(info.max_relative_dual_infeasibility),
                        Arg::F(tol.dual_feasibility),
                    ],
                );
            }
        }
        v = info.max_relative_primal_residual_error / tol.primal_residual;
        max_primal_tolerance_relative_violation = max(v, max_primal_tolerance_relative_violation);
        if info.num_relative_primal_residual_errors > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "   num/max %6d / %8.3g relative primal residual errors (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_relative_primal_residual_errors),
                        Arg::F(info.max_relative_primal_residual_error),
                        Arg::F(tol.primal_residual),
                    ],
                );
            }
        }
        v = info.max_relative_dual_residual_error / tol.dual_residual;
        max_dual_tolerance_relative_violation = max(v, max_dual_tolerance_relative_violation);
        if info.num_relative_dual_residual_errors > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "   num/max %6d / %8.3g relative   dual residual errors (tolerance = %4.0e)\n",
                    &[
                        i32_of(info.num_relative_dual_residual_errors),
                        Arg::F(info.max_relative_dual_residual_error),
                        Arg::F(tol.dual_residual),
                    ],
                );
            }
        }
        if info.primal_dual_objective_error > tol.optimality {
            primal_dual_objective_tolerance_relative_violation = info.primal_dual_objective_error / tol.optimality;
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    lo,
                    w,
                    "                    %8.3g relative P-D objective error    (tolerance = %4.0e)\n",
                    &[Arg::F(info.primal_dual_objective_error), Arg::F(tol.optimality)],
                );
            }
        }
        info.primal_solution_status = if max_primal_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            K_SOLUTION_STATUS_INFEASIBLE as HighsInt
        } else {
            K_SOLUTION_STATUS_FEASIBLE as HighsInt
        };
        info.dual_solution_status = if max_dual_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            K_SOLUTION_STATUS_INFEASIBLE as HighsInt
        } else {
            K_SOLUTION_STATUS_FEASIBLE as HighsInt
        };
    }
    let mut max_tolerance_relative_violation = primal_dual_objective_tolerance_relative_violation;
    max_tolerance_relative_violation = max(max_primal_tolerance_relative_violation, max_tolerance_relative_violation);
    max_tolerance_relative_violation = max(max_dual_tolerance_relative_violation, max_tolerance_relative_violation);
    if *model_status == HighsModelStatus::Optimal {
        if max_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            *model_status = HighsModelStatus::Unknown;
            highs_log_user(
                lo,
                w,
                "Model status changed from \"Optimal\" to \"Unknown\" since relative violation of tolerances is %8.3g\n",
                &[Arg::F(max_tolerance_relative_violation)],
            );
            highs_log_user(
                lo,
                HighsLogType::Info,
                "         Using active cost norm = %8.3g; active bound norm = %8.3g\n",
                &[Arg::F(info.active_cost_norm), Arg::F(info.active_bound_norm)],
            );
        } else if max_allowed_tolerance_relative_violation > 1.0 && max_tolerance_relative_violation > 1.0 {
            highs_log_user(
                lo,
                HighsLogType::Info,
                "Model status is \"Optimal\" since relative violation of tolerances is no more than %8.3g\n",
                &[Arg::F(max_tolerance_relative_violation)],
            );
        }
    } else if *model_status == HighsModelStatus::Unknown && max_tolerance_relative_violation <= max_allowed_tolerance_relative_violation {
        *model_status = HighsModelStatus::Optimal;
        highs_log_user(lo, w, "Model status changed from \"Unknown\" to \"Optimal\"\n", &[]);
    }
}

/// `computeDualObjectiveValue(model, solution, dual_objective_value)`.
pub fn compute_dual_objective_value_model(model: &HighsModel, solution: &HighsSolution, dual_objective_value: &mut f64) -> bool {
    if !model.is_qp() {
        return compute_dual_objective_value(None, &model.lp_, solution, dual_objective_value);
    }
    let mut gradient = Vec::new();
    model.objective_gradient(&solution.col_value, &mut gradient);
    compute_dual_objective_value(Some(&gradient), &model.lp_, solution, dual_objective_value)
}

/// `computeDualObjectiveValue(gradient, lp, solution,
/// dual_objective_value)`: the offset, the quadratic term (with a
/// gradient), and each variable's bound times its dual, in double-double
/// arithmetic. A free variable counts with bound 1, as in the original.
pub fn compute_dual_objective_value(
    gradient: Option<&[f64]>,
    lp: &HighsLp,
    solution: &HighsSolution,
    dual_objective_value: &mut f64,
) -> bool {
    *dual_objective_value = 0.0;
    if !solution.dual_valid {
        return false;
    }
    let mut extended = HighsCDouble::from(lp.offset_);
    if let Some(gradient) = gradient {
        let mut extended_quad_value = HighsCDouble::from(0.0);
        for c in 0..lp.num_col_ as usize {
            let coefficient = HighsCDouble::from(lp.col_cost_[c]) - HighsCDouble::from(gradient[c]);
            extended_quad_value += coefficient * solution.col_value[c];
        }
        extended += extended_quad_value * 0.5;
    }
    let nc = lp.num_col_;
    for i_var in 0..nc + lp.num_row_ {
        let is_col = i_var < nc;
        let r = (i_var - nc) as usize;
        let c = i_var as usize;
        let primal = if is_col { solution.col_value[c] } else { solution.row_value[r] };
        let dual = if is_col { solution.col_dual[c] } else { solution.row_dual[r] };
        let lower = if is_col { lp.col_lower_[c] } else { lp.row_lower_[r] };
        let upper = if is_col { lp.col_upper_[c] } else { lp.row_upper_[r] };
        let bound = if lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF {
            1.0
        } else {
            let mid = (lower + upper) * 0.5;
            if primal < mid {
                lower
            } else {
                upper
            }
        };
        extended += HighsCDouble::from(bound) * dual;
    }
    *dual_objective_value = f64::from(extended);
    true
}

/// `computeObjectiveValue(lp, solution)`: `c^T x + offset`, plainly.
pub fn compute_objective_value(lp: &HighsLp, solution: &HighsSolution) -> f64 {
    let mut objective_value = 0.0;
    for c in 0..lp.num_col_ as usize {
        objective_value += lp.col_cost_[c] * solution.col_value[c];
    }
    objective_value + lp.offset_
}

/// The nonbasic status that `refineBasis` gives a variable.
fn refined_status(lower: f64, upper: f64, value: Option<f64>) -> HighsBasisStatus {
    if lower == upper {
        HighsBasisStatus::Lower
    } else if !highs_is_infinity(-lower) {
        if !highs_is_infinity(upper) {
            let lower_side = match value {
                Some(v) => v < 0.5 * (lower + upper),
                None => lower.abs() < upper.abs(),
            };
            if lower_side {
                HighsBasisStatus::Lower
            } else {
                HighsBasisStatus::Upper
            }
        } else {
            HighsBasisStatus::Lower
        }
    } else if !highs_is_infinity(upper) {
        HighsBasisStatus::Upper
    } else {
        HighsBasisStatus::Zero
    }
}

/// `refineBasis(lp, solution, basis)`: `kNonbasic` statuses become the
/// bound the value (or else the smaller bound) suggests.
pub fn refine_basis(lp: &HighsLp, solution: &HighsSolution, basis: &mut HighsBasis) {
    let have_highs_solution = solution.value_valid;
    for c in 0..lp.num_col_ as usize {
        if basis.col_status[c] != HighsBasisStatus::Nonbasic {
            continue;
        }
        let value = have_highs_solution.then(|| solution.col_value[c]);
        basis.col_status[c] = refined_status(lp.col_lower_[c], lp.col_upper_[c], value);
    }
    for r in 0..lp.num_row_ as usize {
        if basis.row_status[r] != HighsBasisStatus::Nonbasic {
            continue;
        }
        let value = have_highs_solution.then(|| solution.row_value[r]);
        basis.row_status[r] = refined_status(lp.row_lower_[r], lp.row_upper_[r], value);
    }
}

/// `formSimplexLpBasisAndFactorReturn(return_status, solver_object)`: moves
/// the LP back from the `HEkk` instance (unscaling it) if it was moved.
pub fn form_simplex_lp_basis_and_factor_return(return_status: HighsStatus, solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    if solver_object.lp_.is_moved_ {
        solver_object.lp_.move_back_lp_and_unapply_scaling(&mut solver_object.ekk_instance_.lp_);
    }
    return_status
}

/// `formSimplexLpBasisAndFactor(solver_object, only_from_known_basis)`:
/// ideally forms a simplex basis from the solver object's HiGHS basis and
/// factors it. An alien basis (or one that is useful but not valid) is
/// checked for rank deficiency and completed with logicals instead
/// (`accommodateAlienBasis`), without touching the `HEkk` instance.
pub fn form_simplex_lp_basis_and_factor(solver_object: &mut HighsLpSolverObject, only_from_known_basis: bool) -> HighsStatus {
    let mut return_status = HighsStatus::Ok;
    solver_object.lp_.ensure_colwise();
    let passed_scaled = solver_object.lp_.is_scaled_;
    // Consider scaling the LP
    if !passed_scaled {
        consider_scaling(&solver_object.options_.borrow(), solver_object.lp_);
    }
    let check_basis = solver_object.basis_.alien || (!solver_object.basis_.valid && solver_object.basis_.useful);
    if check_basis {
        // The basis needs to be checked for rank deficiency, and possibly
        // completed if it is rectangular
        //
        // If it's not valid but useful, but not alien, accommodateAlienBasis
        // will assert, so make the basis alien
        solver_object.basis_.alien = true;
        // (assert(!only_from_known_basis))
        accommodate_alien_basis(solver_object);
        solver_object.basis_.alien = false;
        // Unapply any scaling used only for factorization to check and
        // complete the basis
        if !passed_scaled {
            solver_object.lp_.unapply_scale();
        }
        // (Any scaling the LP arrived with has not been removed: asserted.)
        return HighsStatus::Ok;
    }
    // Move the HighsLpSolverObject's LP to EKK
    solver_object.move_lp_to_ekk();
    if !solver_object.ekk_instance_.status_.has_basis {
        // The Ekk instance has no simplex basis, so pass the HiGHS basis
        let call_status = solver_object.ekk_instance_.set_basis_from(solver_object.basis_);
        return_status = interpret_call_status(&solver_object.options_.borrow().log_options, call_status, return_status, "setBasis");
        if return_status == HighsStatus::Error {
            return form_simplex_lp_basis_and_factor_return(return_status, solver_object);
        }
    }
    // Now form the invert
    // (The simplex basis exists: asserted.)
    let call_status = solver_object.ekk_instance_.initialise_simplex_lp_basis_and_factor(only_from_known_basis);
    // If the current basis cannot be inverted, return an error
    if call_status != HighsStatus::Ok {
        return form_simplex_lp_basis_and_factor_return(HighsStatus::Error, solver_object);
    }
    // Once the invert is formed, move back the LP and remove any scaling.
    form_simplex_lp_basis_and_factor_return(HighsStatus::Ok, solver_object)
}

/// `accommodateAlienBasis(solver_object)`: makes the alien HiGHS basis
/// nonsingular and square: the basic variables are factored with a
/// rectangular `HFactor`, the first `num_row` of the (rearranged) basic
/// variables stay basic, and logicals of rows without a pivot complete the
/// basis. Domain: status vectors at least as long as the LP's dimensions
/// (asserted). With more basic variables than rows, a singular column
/// among the first `num_row` of them can be replaced by the logical of a
/// fictitious row (`HFactor::build`), which the original then sets basic
/// past the row statuses: a `cxx::ub` note.
pub fn accommodate_alien_basis(solver_object: &mut HighsLpSolverObject) {
    let lp = &*solver_object.lp_;
    let basis = &mut *solver_object.basis_;
    let options = solver_object.options_.borrow();
    // (assert(basis.alien), and the status vectors are long enough)
    let num_row = lp.num_row_;
    let num_col = lp.num_col_;
    let mut basic_index: Vec<HighsInt> = Vec::new();
    for i_col in 0..num_col {
        if basis.col_status[i_col as usize] == HighsBasisStatus::Basic {
            basic_index.push(i_col);
        }
    }
    for i_row in 0..num_row {
        if basis.row_status[i_row as usize] == HighsBasisStatus::Basic {
            basic_index.push(num_col + i_row);
        }
    }
    let mut num_basic_variables = basic_index.len() as HighsInt;
    let mut factor = HFactor::new();
    factor.setup_general(
        &lp.a_matrix_,
        num_basic_variables,
        K_DEFAULT_PIVOT_THRESHOLD,
        K_DEFAULT_PIVOT_TOLERANCE,
        K_HIGHS_DEBUG_LEVEL_MIN as HighsInt,
        Some(&options.log_options),
    );
    let rank_deficiency = factor.build(FactorMatrix::of(&lp.a_matrix_), &mut basic_index, None);
    // (Must not have timed out: asserted.)
    //
    // Deduce the basis from basic_index
    //
    // Set all basic variables to nonbasic
    for i_col in 0..num_col as usize {
        if basis.col_status[i_col] == HighsBasisStatus::Basic {
            basis.col_status[i_col] = HighsBasisStatus::Nonbasic;
        }
    }
    for i_row in 0..num_row as usize {
        if basis.row_status[i_row] == HighsBasisStatus::Basic {
            basis.row_status[i_row] = HighsBasisStatus::Nonbasic;
        }
    }
    // Set at most the first num_row variables in basic_index to basic
    let use_basic_variables = min(num_row, num_basic_variables);
    // num_basic_variables is no longer needed, so can be used as a check
    num_basic_variables = 0;
    for i_row in 0..use_basic_variables {
        let i_var = basic_index[i_row as usize];
        if i_var < num_col {
            basis.col_status[i_var as usize] = HighsBasisStatus::Basic;
        } else if ((i_var - num_col) as usize) < basis.row_status.len() {
            basis.row_status[(i_var - num_col) as usize] = HighsBasisStatus::Basic;
        } else {
            ub::note("accommodateAlienBasis sets a fictitious logical basic past the row statuses");
        }
        num_basic_variables += 1;
    }
    // Complete the assignment of basic variables using the logicals of
    // non-pivotal rows
    let num_missing = num_row - num_basic_variables;
    for k in 0..num_missing {
        let i_row = factor.row_with_no_pivot[(rank_deficiency + k) as usize];
        basis.row_status[i_row as usize] = HighsBasisStatus::Basic;
        num_basic_variables += 1;
    }
    // (num_basic_variables == num_row: asserted.)
    let _ = num_basic_variables;
}

/// `resetModelStatusAndHighsInfo(solver_object)`.
pub fn reset_model_status_and_highs_info_object(solver_object: &mut HighsLpSolverObject) {
    reset_model_status_and_highs_info(&mut solver_object.model_status_, solver_object.highs_info_);
}

/// `resetModelStatusAndHighsInfo(model_status, highs_info)`.
pub fn reset_model_status_and_highs_info(model_status: &mut HighsModelStatus, highs_info: &mut HighsInfo) {
    *model_status = HighsModelStatus::Notset;
    highs_info.objective_function_value = 0.0;
    highs_info.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    highs_info.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    highs_info.invalidate_kkt();
}

/// `isBasisConsistent(lp, basis)`: the right size, with as many basic
/// variables as rows.
pub fn is_basis_consistent(lp: &HighsLp, basis: &HighsBasis) -> bool {
    if !is_basis_right_size(lp, basis) {
        return false;
    }
    let num_basic = basis.col_status.iter().chain(basis.row_status.iter()).filter(|&&s| s == HighsBasisStatus::Basic).count();
    num_basic as HighsInt == lp.num_row_
}

/// `isColPrimalSolutionRightSize(lp, solution)`.
pub fn is_col_primal_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    solution.col_value.len() == lp.num_col_ as usize
}
/// `isRowPrimalSolutionRightSize(lp, solution)`.
pub fn is_row_primal_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    solution.row_value.len() == lp.num_row_ as usize
}
/// `isPrimalSolutionRightSize(lp, solution)`.
pub fn is_primal_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    is_col_primal_solution_right_size(lp, solution) && is_row_primal_solution_right_size(lp, solution)
}
/// `isColDualSolutionRightSize(lp, solution)`.
pub fn is_col_dual_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    solution.col_dual.len() == lp.num_col_ as usize
}
/// `isRowDualSolutionRightSize(lp, solution)`.
pub fn is_row_dual_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    solution.row_dual.len() == lp.num_row_ as usize
}
/// `isDualSolutionRightSize(lp, solution)`.
pub fn is_dual_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    is_col_dual_solution_right_size(lp, solution) && is_row_dual_solution_right_size(lp, solution)
}
/// `isSolutionRightSize(lp, solution)`.
pub fn is_solution_right_size(lp: &HighsLp, solution: &HighsSolution) -> bool {
    is_primal_solution_right_size(lp, solution) && is_dual_solution_right_size(lp, solution)
}
/// `isBasisRightSize(lp, basis)`.
pub fn is_basis_right_size(lp: &HighsLp, basis: &HighsBasis) -> bool {
    basis.col_status.len() == lp.num_col_ as usize && basis.row_status.len() == lp.num_row_ as usize
}

/// `reportKktFailures(lp, options, info, message)`: whether there are KKT
/// failures; they are reported, and with `log_dev_level` set even without.
pub fn report_kkt_failures(lp: &HighsLp, options: &HighsOptions, info: &HighsInfo, message: &[u8]) -> bool {
    let lo = &options.log_options;
    let mut mip_feasibility_tolerance = options.mip_feasibility_tolerance;
    let mut tol = KktTolerances {
        primal_feasibility: options.primal_feasibility_tolerance,
        dual_feasibility: options.dual_feasibility_tolerance,
        primal_residual: options.primal_residual_tolerance,
        dual_residual: options.dual_residual_tolerance,
        optimality: options.optimality_tolerance,
    };
    let solved_as_mip = lp.is_mip() && !options.solve_relaxation;
    if solved_as_mip {
        tol.primal_feasibility = mip_feasibility_tolerance;
    } else if options.kkt_tolerance != K_DEFAULT_KKT_TOLERANCE {
        let k = options.kkt_tolerance;
        mip_feasibility_tolerance = k;
        tol = KktTolerances { primal_feasibility: k, dual_feasibility: k, primal_residual: k, dual_residual: k, optimality: k };
    }
    let force_report = options.log_dev_level.get() >= K_HIGHS_LOG_DEV_LEVEL_INFO;
    let complementarity_error = !solved_as_mip && info.primal_dual_objective_error > tol.optimality;
    let integrality_error = solved_as_mip && info.max_integrality_violation >= mip_feasibility_tolerance;
    let has_kkt_failures = integrality_error
        || info.num_primal_infeasibilities > 0
        || info.num_dual_infeasibilities > 0
        || info.num_primal_residual_errors > 0
        || info.num_dual_residual_errors > 0
        || complementarity_error;
    if !has_kkt_failures && !force_report {
        return has_kkt_failures;
    }
    let i = HighsLogType::Info;
    let log_type = if has_kkt_failures { HighsLogType::Warning } else { i };
    let empty = message.is_empty();
    highs_log_user(
        lo,
        log_type,
        "Solution optimality conditions%s%s\n",
        &[Arg::S(if empty { b"" } else { b": " }), Arg::S(if empty { b"" } else { message })],
    );
    highs_log_user(
        lo,
        i,
        "Using active cost norm = %8.3g; active bound norm = %8.3g\n",
        &[Arg::F(info.active_cost_norm), Arg::F(info.active_bound_norm)],
    );
    let i32_of = |v: HighsInt| Arg::I(v as i32 as i64);
    if solved_as_mip && info.max_integrality_violation >= 0.0 {
        highs_log_user(
            lo,
            i,
            "    max      %8.3g                                  integrality violations     (tolerance = %4.0e)\n",
            &[Arg::F(info.max_integrality_violation), Arg::F(mip_feasibility_tolerance)],
        );
    }
    let quad = |num: HighsInt, max_v: f64, num_rel: HighsInt, max_rel: f64, what: &str, t: f64| {
        highs_log_user(
            lo,
            i,
            &format!("num/max %6d / %8.3g (relative %6d / %8.3g) {what}     (tolerance = %4.0e)\n"),
            &[i32_of(num), Arg::F(max_v), i32_of(num_rel), Arg::F(max_rel), Arg::F(t)],
        );
    };
    if info.num_primal_infeasibilities >= 0 {
        quad(
            info.num_primal_infeasibilities,
            info.max_primal_infeasibility,
            info.num_relative_primal_infeasibilities,
            info.max_relative_primal_infeasibility,
            "primal infeasibilities",
            tol.primal_feasibility,
        );
    }
    if info.num_dual_infeasibilities >= 0 {
        quad(
            info.num_dual_infeasibilities,
            info.max_dual_infeasibility,
            info.num_relative_dual_infeasibilities,
            info.max_relative_dual_infeasibility,
            "  dual infeasibilities",
            tol.dual_feasibility,
        );
    }
    if info.num_primal_residual_errors >= 0 {
        quad(
            info.num_primal_residual_errors,
            info.max_primal_residual_error,
            info.num_relative_primal_residual_errors,
            info.max_relative_primal_residual_error,
            "primal residual errors",
            tol.primal_residual,
        );
    }
    if info.num_dual_residual_errors >= 0 {
        quad(
            info.num_dual_residual_errors,
            info.max_dual_residual_error,
            info.num_relative_dual_residual_errors,
            info.max_relative_dual_residual_error,
            "  dual residual errors",
            tol.dual_residual,
        );
    }
    if info.primal_dual_objective_error != K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION {
        highs_log_user(
            lo,
            i,
            "                                         %1d / %8.3g  P-D objective error        (tolerance = %4.0e)\n",
            &[
                Arg::I((info.primal_dual_objective_error > tol.optimality) as i64),
                Arg::F(info.primal_dual_objective_error),
                Arg::F(tol.optimality),
            ],
        );
    }
    has_kkt_failures
}

/// `assessUserColValues(lp, options, num_entries, index, value,
/// perform_feasibility_check)`: a full or packed (`index` given) user
/// solution: sizes, index range, duplicates and infeasible values.
pub fn assess_user_col_values(
    lp: &HighsLp,
    options: &HighsOptions,
    num_entries: HighsInt,
    index: Option<&[HighsInt]>,
    value: &[f64],
    perform_feasibility_check: bool,
) -> HighsStatus {
    let lo = &options.log_options;
    let i32_of = |v: HighsInt| Arg::I(v as i32 as i64);
    let packed = index.is_some();
    if packed {
        if num_entries < 0 {
            highs_log_user(
                lo,
                HighsLogType::Error,
                "assessUserColValues: packed solution has num_entries = %d < 0\n",
                &[i32_of(num_entries)],
            );
            return HighsStatus::Error;
        }
        if num_entries == 0 {
            highs_log_user(
                lo,
                HighsLogType::Warning,
                "assessUserColValues: packed solution has num_entries = 0, so no user solution is defined\n",
                &[],
            );
            return HighsStatus::Warning;
        }
    } else if num_entries != lp.num_col_ {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "assessUserColValues: full solution has num_entries (%d) not equal to num_col (%d)\n",
            &[i32_of(num_entries), i32_of(lp.num_col_)],
        );
        return HighsStatus::Error;
    }
    let mut return_status = HighsStatus::Ok;
    let to_ix = if packed { num_entries } else { lp.num_col_ };
    let mut num_duplicates: HighsInt = 0;
    let mut is_set = vec![false; lp.num_col_ as usize];
    let mut num_infeasible_value: HighsInt = 0;
    let max_warning: HighsInt = 10;
    let has_integrality = !lp.integrality_.is_empty();
    let assess_as_mip = lp.is_mip() && !options.solve_relaxation;
    let tol = if assess_as_mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
    for i_x in 0..to_ix {
        let i_col = match index {
            Some(ix) => ix[i_x as usize],
            None => i_x,
        };
        if i_col < 0 || i_col >= lp.num_col_ {
            highs_log_user(
                lo,
                HighsLogType::Error,
                "assessUserColValues: Entry %d of user solution has index %d out of range [0, %d)\n",
                &[i32_of(i_x), i32_of(i_col), i32_of(lp.num_col_)],
            );
            return HighsStatus::Error;
        }
        let c = i_col as usize;
        if is_set[c] {
            num_duplicates += 1;
        }
        is_set[c] = true;
        let v = value[i_x as usize];
        if !perform_feasibility_check || v == K_HIGHS_UNDEFINED {
            continue;
        }
        let type_ = if has_integrality { lp.integrality_[c] } else { HighsVarType::Continuous };
        let (mut col_infeasibility, mut integer_infeasibility) = (0.0, 0.0);
        assess_col_primal_solution(
            assess_as_mip,
            options,
            v,
            lp.col_lower_[c],
            lp.col_upper_[c],
            type_,
            &mut col_infeasibility,
            &mut integer_infeasibility,
        );
        if col_infeasibility > tol || integer_infeasibility > options.mip_feasibility_tolerance {
            num_infeasible_value += 1;
            if num_infeasible_value <= max_warning {
                highs_log_user(
                    lo,
                    HighsLogType::Warning,
                    "assessUserColValues: Entry %d of user solution has value %g: infeasible for bounds [%g, %g]%s%s\n",
                    &[
                        i32_of(i_x),
                        Arg::F(v),
                        Arg::F(lp.col_lower_[c]),
                        Arg::F(lp.col_upper_[c]),
                        Arg::S(if has_integrality { b" and type " } else { b"" }),
                        Arg::S(if has_integrality { highs_var_type_to_string(type_).as_bytes() } else { b"" }),
                    ],
                );
            }
            return_status = HighsStatus::Warning;
        }
    }
    if num_duplicates > 0 {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            "assessUserColValues: Set of user solution indices has %d duplicate%s: last value used\n",
            &[i32_of(num_duplicates), Arg::S(if num_duplicates == 1 { b"" } else { b"s" })],
        );
        return_status = HighsStatus::Warning;
    }
    if num_infeasible_value > max_warning {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            "assessUserColValues: %d entries of user solution are infeasible\n",
            &[i32_of(num_infeasible_value)],
        );
        return_status = HighsStatus::Warning;
    }
    return_status
}

/// `assignUserColValues(num_col, col_value, num_entries, index, value)`:
/// undefined values, with the user's values at their columns.
pub fn assign_user_col_values(
    num_col: HighsInt,
    col_value: &mut Vec<f64>,
    num_entries: HighsInt,
    index: Option<&[HighsInt]>,
    value: &[f64],
) {
    let to_ix = if index.is_some() { num_entries } else { num_col };
    *col_value = vec![K_HIGHS_UNDEFINED; num_col as usize];
    // A negative count (packed) makes no entries.
    for i_x in 0..to_ix.max(0) as usize {
        let c = match index {
            Some(ix) => ix[i_x] as usize,
            None => i_x,
        };
        col_value[c] = value[i_x];
    }
}

impl HighsSolution {
    /// `HighsSolution::print(prefix, message)`.
    pub fn print(&self, prefix: &[u8], message: &[u8]) {
        let (nc, nr) = (self.col_value.len(), self.row_value.len());
        let header = |nc: usize, nr: usize| {
            printf(
                "%s HighsSolution(num_col = %d, num_row = %d): %s\n",
                &[Arg::S(prefix), Arg::I(nc as i32 as i64), Arg::I(nr as i32 as i64), Arg::S(message)],
            );
        };
        header(nc, nr);
        for (c, v) in self.col_value.iter().enumerate() {
            printf("%s col_value[%3d] = %11.4g\n", &[Arg::S(prefix), Arg::I(c as i64), Arg::F(*v)]);
        }
        for (r, v) in self.row_value.iter().enumerate() {
            printf("%s row_value[%3d] = %11.4g\n", &[Arg::S(prefix), Arg::I(r as i64), Arg::F(*v)]);
        }
        header(self.col_dual.len(), self.row_dual.len());
        for (c, v) in self.col_dual.iter().enumerate() {
            printf("%s col_dual[%3d] = %11.4g\n", &[Arg::S(prefix), Arg::I(c as i64), Arg::F(*v)]);
        }
        for (r, v) in self.row_dual.iter().enumerate() {
            printf("%s row_dual[%3d] = %11.4g\n", &[Arg::S(prefix), Arg::I(r as i64), Arg::F(*v)]);
        }
    }
}

impl HighsBasis {
    /// `HighsBasis::print(prefix, message)`.
    pub fn print(&self, prefix: &[u8], message: &[u8]) {
        self.print_scalars(prefix, message);
        if !self.useful {
            return;
        }
        for (c, s) in self.col_status.iter().enumerate() {
            printf("%s HighsBasis: col_status[%2d] = %d\n", &[Arg::S(prefix), Arg::I(c as i64), Arg::I(*s as i64)]);
        }
        for (r, s) in self.row_status.iter().enumerate() {
            printf("%s HighsBasis: row_status[%2d] = %d\n", &[Arg::S(prefix), Arg::I(r as i64), Arg::I(*s as i64)]);
        }
    }

    /// `HighsBasis::printScalars(prefix, message)`.
    pub fn print_scalars(&self, prefix: &[u8], message: &[u8]) {
        let p = Arg::S(prefix);
        printf(
            "\n%s HighsBasis(num_col = %d, num_row = %d): %s\n",
            &[p, Arg::I(self.col_status.len() as i32 as i64), Arg::I(self.row_status.len() as i32 as i64), Arg::S(message)],
        );
        printf("%s valid = %d\n", &[p, Arg::I(self.valid as i64)]);
        printf("%s alien = %d\n", &[p, Arg::I(self.alien as i64)]);
        printf("%s useful = %d\n", &[p, Arg::I(self.useful as i64)]);
        printf("%s was_alien = %d\n", &[p, Arg::I(self.was_alien as i64)]);
        printf("%s debug_id = %d\n", &[p, Arg::I(self.debug_id as i32 as i64)]);
        printf("%s debug_update_count = %d\n", &[p, Arg::I(self.debug_update_count as i32 as i64)]);
        printf("%s debug_origin_name = %s\n", &[p, Arg::S(&self.debug_origin_name)]);
    }
}

#[cfg(test)]
mod node_kkt_tests {
    use super::*;
    use crate::util::highs_sparse_matrix::HighsSparseMatrix;

    #[test]
    fn quiet_node_check_matches_full_kkt_for_a_tolerated_bound_residual() {
        let options = HighsOptions::default();
        options.output_flag.set(false);
        let lp = HighsLp {
            num_col_: 2,
            num_row_: 1,
            col_cost_: vec![-1., 0.],
            col_lower_: vec![0., 0.],
            col_upper_: vec![1., 1.],
            row_lower_: vec![0.],
            row_upper_: vec![2.],
            a_matrix_: HighsSparseMatrix {
                format_: MatrixFormat::Colwise,
                num_col_: 2,
                num_row_: 1,
                start_: vec![0, 1, 1],
                index_: vec![0],
                value_: vec![1.],
                ..HighsSparseMatrix::default()
            },
            ..HighsLp::default()
        };
        let mut solution = HighsSolution {
            value_valid: true,
            dual_valid: true,
            col_value: vec![1. + 2e-10, 0.5],
            row_value: vec![1. + 2e-10],
            col_dual: vec![-1., 0.],
            row_dual: vec![0.],
        };
        let basis = HighsBasis {
            valid: true,
            col_status: vec![HighsBasisStatus::Upper, HighsBasisStatus::Basic],
            row_status: vec![HighsBasisStatus::Lower],
            ..HighsBasis::default()
        };
        let mut status = HighsModelStatus::Optimal;
        let mut expected = HighsInfo::default();
        lp_kkt_check(&mut status, &mut expected, &lp, &solution, &basis, &options, b"");
        let mut actual = HighsInfo::default();
        assert_eq!(status, HighsModelStatus::Optimal);
        assert!(check_clean_node_basis(&mut actual, &lp, &solution, &basis, &options));
        assert!(actual.equal(&expected));
        solution.col_value[0] = 1.1;
        assert!(!check_clean_node_basis(&mut actual, &lp, &solution, &basis, &options));
    }
}
