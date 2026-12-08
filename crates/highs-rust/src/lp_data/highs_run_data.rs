//! Port of `highs/lp_data/HighsRunData.{h,cpp}`: run data of the last solve
//! (presolved model size, times), with the same record machinery as
//! `HighsInfo`. `valid` has no initialiser in the original; it is false
//! here.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::io::highs_io::{HighsFileType, HighsLogOptions, LogStream};
use crate::lp_data::hconst::{HighsRunDataType, K_HIGHS_ILLEGAL_DOUBLE_MEASURE, K_HIGHS_ILLEGAL_INT_MEASURE};
use crate::lp_data::highs_records::{self as rec, RecordStatus, RecordValue, Records, RUN_DATA_FLAVOR};
pub use crate::lp_data::highs_records::RecordStatus as RunDataStatus;
pub use crate::lp_data::highs_records_table::{HighsRunDataStruct, RUN_DATA_RECORDS};
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

/// `HighsRunData`.
pub type HighsRunData = HighsRunDataStruct;

impl Default for HighsRunDataStruct {
    fn default() -> Self {
        Self::with_record_defaults()
    }
}

impl Records for HighsRunDataStruct {
    fn specs() -> &'static [rec::RecordSpec] {
        &RUN_DATA_RECORDS
    }
    fn value(&self, index: usize) -> RecordValue {
        self.record_value(index)
    }
    fn address(&self, index: usize) -> usize {
        self.record_address(index)
    }
}

impl HighsRunDataStruct {
    /// `HighsRunData()`.
    pub fn new() -> Self {
        Self::with_record_defaults()
    }

    /// `invalidate()`.
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.presolved_model_num_col = K_HIGHS_ILLEGAL_INT_MEASURE;
        self.presolved_model_num_row = K_HIGHS_ILLEGAL_INT_MEASURE;
        self.presolved_model_num_nz = K_HIGHS_ILLEGAL_INT_MEASURE;
        self.num_simplex_iterations_after_postsolve = K_HIGHS_ILLEGAL_INT_MEASURE;
        self.presolve_time = K_HIGHS_ILLEGAL_DOUBLE_MEASURE;
        self.solve_time = K_HIGHS_ILLEGAL_DOUBLE_MEASURE;
        self.postsolve_time = K_HIGHS_ILLEGAL_DOUBLE_MEASURE;
    }

    /// `equal(run_data)`.
    pub fn equal(&self, run_data: &HighsRunDataStruct) -> bool {
        if run_data.valid != self.valid {
            return false;
        }
        (0..RUN_DATA_RECORDS.len()).all(|i| match (run_data.record_value(i), self.record_value(i)) {
            (RecordValue::Int64(a), RecordValue::Int64(b)) => a == b,
            (RecordValue::Int(a), RecordValue::Int(b)) => a == b,
            (RecordValue::Double(a), RecordValue::Double(b)) => a == b,
            _ => false,
        })
    }
}

/// `getRunDataIndex(report_log_options, name, run_data_records, index)`.
pub fn get_run_data_index(report_log_options: &HighsLogOptions, name: &[u8], index: &mut HighsInt) -> RunDataStatus {
    rec::get_index(&RUN_DATA_FLAVOR, report_log_options, name, &RUN_DATA_RECORDS, index)
}

/// `getLocalRunDataValue(..., int64_t& value)` (32-bit builds only).
#[cfg(not(feature = "highsint64"))]
pub fn get_local_run_data_value_int64(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    run_data: &HighsRunData,
    value: &mut i64,
) -> RunDataStatus {
    rec::get_value_int64(&RUN_DATA_FLAVOR, report_log_options, name, valid, run_data, value)
}

/// `getLocalRunDataValue(..., HighsInt& value)`.
pub fn get_local_run_data_value_int(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    run_data: &HighsRunData,
    value: &mut HighsInt,
) -> RunDataStatus {
    rec::get_value_int(&RUN_DATA_FLAVOR, report_log_options, name, valid, run_data, value)
}

/// `getLocalRunDataValue(..., double& value)`.
pub fn get_local_run_data_value_double(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    run_data: &HighsRunData,
    value: &mut f64,
) -> RunDataStatus {
    rec::get_value_double(&RUN_DATA_FLAVOR, report_log_options, name, valid, run_data, value)
}

/// `getLocalRunDataType(report_log_options, name, run_data_records, type)`.
pub fn get_local_run_data_type(
    report_log_options: &HighsLogOptions,
    name: &[u8],
    type_: &mut HighsRunDataType,
) -> RunDataStatus {
    let mut code = 0;
    let status = rec::get_type(&RUN_DATA_FLAVOR, report_log_options, name, &RUN_DATA_RECORDS, &mut code);
    if status == RecordStatus::Ok {
        *type_ = match code {
            -1 => HighsRunDataType::Int64,
            1 => HighsRunDataType::Int,
            _ => HighsRunDataType::Double,
        };
    }
    status
}

/// `writeRunDataToFile(file, valid, run_data, file_type)`.
pub fn write_run_data_to_file(file: &LogStream, valid: bool, run_data: &HighsRunData, file_type: HighsFileType) -> HighsStatus {
    rec::write_to_file(file, valid, run_data, file_type)
}

/// `reportRunData(file, run_data_records, file_type)`.
pub fn report_run_data(file: &LogStream, run_data: &HighsRunData, file_type: HighsFileType) {
    rec::report(file, run_data, file_type)
}
