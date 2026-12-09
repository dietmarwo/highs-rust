//! Port of `highs/lp_data/HighsInfo.{h,cpp}`: the solver information
//! (`HighsInfoStruct`, generated from the reference's records in
//! `highs_records_table.rs`), its invalidation and comparison, and the
//! record functions (lookup by name, checks, reports).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::io::highs_io::{HighsFileType, HighsLogOptions, LogStream};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_records::{self as rec, RecordStatus, RecordValue, Records, INFO_FLAVOR};
pub use crate::lp_data::highs_records::RecordStatus as InfoStatus;
pub use crate::lp_data::highs_records_table::{HighsInfoStruct, INFO_RECORDS};
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

/// `HighsInfo`: the struct; its records are the static `INFO_RECORDS`.
pub type HighsInfo = HighsInfoStruct;

impl Default for HighsInfoStruct {
    fn default() -> Self {
        Self::new()
    }
}

impl Records for HighsInfoStruct {
    fn specs() -> &'static [rec::RecordSpec] {
        &INFO_RECORDS
    }
    fn value(&self, index: usize) -> RecordValue {
        self.record_value(index)
    }
    fn address(&self, index: usize) -> usize {
        self.record_address(index)
    }
}

impl HighsInfoStruct {
    /// `HighsInfo()`: the record defaults, not valid.
    pub fn new() -> Self {
        Self::with_record_defaults()
    }

    /// `invalidate()`.
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.mip_node_count = -1;
        self.simplex_iteration_count = -1;
        self.ipm_iteration_count = -1;
        self.crossover_iteration_count = -1;
        self.pdlp_iteration_count = -1;
        self.qp_iteration_count = -1;
        self.basis_validity = K_BASIS_VALIDITY_INVALID as HighsInt;
        self.centring_status = K_CENTRING_STATUS_NONE as HighsInt;
        self.objective_function_value = 0.0;
        self.mip_dual_bound = 0.0;
        self.mip_gap = K_HIGHS_INF;
        self.max_integrality_violation = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.invalidate_kkt();
        self.primal_dual_integral = -K_HIGHS_INF;
    }

    /// `invalidateKkt()`.
    pub fn invalidate_kkt(&mut self) {
        self.invalidate_primal_kkt();
        self.invalidate_dual_kkt();
    }

    /// `invalidatePrimalKkt()`.
    pub fn invalidate_primal_kkt(&mut self) {
        self.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        self.num_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.max_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.sum_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.num_semi_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.max_semi_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.sum_semi_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.num_relative_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.max_relative_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.num_primal_residual_errors = K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        self.max_primal_residual_error = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        self.num_relative_primal_residual_errors = K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        self.max_relative_primal_residual_error = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        self.num_complementarity_violations = K_HIGHS_ILLEGAL_COMPLEMENTARITY_COUNT;
        self.max_complementarity_violation = K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION;
        self.primal_dual_objective_error = K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION;
        self.active_bound_norm = K_HIGHS_ILLEGAL_DOUBLE_MEASURE;
    }

    /// `invalidateDualKkt()`.
    pub fn invalidate_dual_kkt(&mut self) {
        self.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        self.num_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.max_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.sum_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.num_relative_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.max_relative_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.num_dual_residual_errors = K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        self.max_dual_residual_error = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        self.num_relative_dual_residual_errors = K_HIGHS_ILLEGAL_RESIDUAL_COUNT;
        self.max_relative_dual_residual_error = K_HIGHS_ILLEGAL_RESIDUAL_MEASURE;
        self.num_complementarity_violations = K_HIGHS_ILLEGAL_COMPLEMENTARITY_COUNT;
        self.max_complementarity_violation = K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION;
        self.primal_dual_objective_error = K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION;
        self.active_cost_norm = K_HIGHS_ILLEGAL_DOUBLE_MEASURE;
    }

    /// `equal(info)`: the fields compared in the original's order (doubles
    /// with `==`, so NaN is never equal). `primal_dual_integral` is not
    /// compared, as in the original.
    pub fn equal(&self, info: &HighsInfoStruct) -> bool {
        let (a, s) = (info, self);
        a.valid == s.valid
            && a.mip_node_count == s.mip_node_count
            && a.simplex_iteration_count == s.simplex_iteration_count
            && a.ipm_iteration_count == s.ipm_iteration_count
            && a.crossover_iteration_count == s.crossover_iteration_count
            && a.pdlp_iteration_count == s.pdlp_iteration_count
            && a.qp_iteration_count == s.qp_iteration_count
            && a.primal_solution_status == s.primal_solution_status
            && a.dual_solution_status == s.dual_solution_status
            && a.basis_validity == s.basis_validity
            && a.centring_status == s.centring_status
            && a.objective_function_value == s.objective_function_value
            && a.mip_dual_bound == s.mip_dual_bound
            && a.mip_gap == s.mip_gap
            && a.max_integrality_violation == s.max_integrality_violation
            && a.num_primal_infeasibilities == s.num_primal_infeasibilities
            && a.max_primal_infeasibility == s.max_primal_infeasibility
            && a.sum_primal_infeasibilities == s.sum_primal_infeasibilities
            && a.num_dual_infeasibilities == s.num_dual_infeasibilities
            && a.max_dual_infeasibility == s.max_dual_infeasibility
            && a.sum_dual_infeasibilities == s.sum_dual_infeasibilities
            && a.num_semi_infeasibilities == s.num_semi_infeasibilities
            && a.max_semi_infeasibility == s.max_semi_infeasibility
            && a.sum_semi_infeasibilities == s.sum_semi_infeasibilities
            && a.num_relative_primal_infeasibilities == s.num_relative_primal_infeasibilities
            && a.max_relative_primal_infeasibility == s.max_relative_primal_infeasibility
            && a.num_relative_dual_infeasibilities == s.num_relative_dual_infeasibilities
            && a.max_relative_dual_infeasibility == s.max_relative_dual_infeasibility
            && a.num_primal_residual_errors == s.num_primal_residual_errors
            && a.max_primal_residual_error == s.max_primal_residual_error
            && a.num_dual_residual_errors == s.num_dual_residual_errors
            && a.max_dual_residual_error == s.max_dual_residual_error
            && a.num_relative_primal_residual_errors == s.num_relative_primal_residual_errors
            && a.max_relative_primal_residual_error == s.max_relative_primal_residual_error
            && a.num_relative_dual_residual_errors == s.num_relative_dual_residual_errors
            && a.max_relative_dual_residual_error == s.max_relative_dual_residual_error
            && a.num_complementarity_violations == s.num_complementarity_violations
            && a.max_complementarity_violation == s.max_complementarity_violation
            && a.primal_dual_objective_error == s.primal_dual_objective_error
            && a.active_cost_norm == s.active_cost_norm
            && a.active_bound_norm == s.active_bound_norm
    }
}

/// `getInfoIndex(report_log_options, name, info_records, index)`.
pub fn get_info_index(report_log_options: &HighsLogOptions, name: &[u8], index: &mut HighsInt) -> InfoStatus {
    rec::get_index(&INFO_FLAVOR, report_log_options, name, &INFO_RECORDS, index)
}

/// `checkInfo(report_log_options, info_records)`.
pub fn check_info(report_log_options: &HighsLogOptions, info: &HighsInfo) -> InfoStatus {
    rec::check_records(report_log_options, info)
}

/// `getLocalInfoValue(..., int64_t& value)` (32-bit builds only).
#[cfg(not(feature = "highsint64"))]
pub fn get_local_info_value_int64(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    info: &HighsInfo,
    value: &mut i64,
) -> InfoStatus {
    rec::get_value_int64(&INFO_FLAVOR, report_log_options, name, valid, info, value)
}

/// `getLocalInfoValue(..., HighsInt& value)`.
pub fn get_local_info_value_int(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    info: &HighsInfo,
    value: &mut HighsInt,
) -> InfoStatus {
    rec::get_value_int(&INFO_FLAVOR, report_log_options, name, valid, info, value)
}

/// `getLocalInfoValue(..., double& value)`.
pub fn get_local_info_value_double(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    info: &HighsInfo,
    value: &mut f64,
) -> InfoStatus {
    rec::get_value_double(&INFO_FLAVOR, report_log_options, name, valid, info, value)
}

/// `getLocalInfoType(report_log_options, name, info_records, type)`.
pub fn get_local_info_type(report_log_options: &HighsLogOptions, name: &[u8], type_: &mut HighsInfoType) -> InfoStatus {
    let mut code = 0;
    let status = rec::get_type(&INFO_FLAVOR, report_log_options, name, &INFO_RECORDS, &mut code);
    if status == RecordStatus::Ok {
        *type_ = match code {
            -1 => HighsInfoType::Int64,
            1 => HighsInfoType::Int,
            _ => HighsInfoType::Double,
        };
    }
    status
}

/// `writeInfoToFile(file, valid, info, file_type)`.
pub fn write_info_to_file(file: &LogStream, valid: bool, info: &HighsInfo, file_type: HighsFileType) -> HighsStatus {
    rec::write_to_file(file, valid, info, file_type)
}

/// `reportInfo(file, info_records, file_type)`.
pub fn report_info(file: &LogStream, info: &HighsInfo, file_type: HighsFileType) {
    rec::report(file, info, file_type)
}
