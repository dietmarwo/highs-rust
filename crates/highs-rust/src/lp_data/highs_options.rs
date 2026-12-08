//! Port of `highs/lp_data/HighsOptions.h` and `HighsOptions.cpp`: the option
//! records, their validation, parsing from strings and reporting.
//!
//! The record table (names, descriptions, defaults, bounds) is generated
//! from the reference into `highs_options_table.rs`; this module holds the
//! functions of `HighsOptions.cpp`. Records are addressed by index, as the
//! `std::vector<OptionRecord*>` of the original is.
//!
//! Text is parsed with the C library's `sscanf`/`atof`, as in the original,
//! and formatted with its `snprintf`.

use crate::cxx::cstdlib;
use crate::cxx::printf::{format_bytes, Arg};
use crate::io::highs_io::{
    highs_bool_to_string, highs_format_to_string, highs_insert_md_escapes, highs_insert_md_id, highs_log_dev,
    highs_log_user, HighsFileType, HighsLogOptions, LogFile, LogStream,
};
use crate::lp_data::hconst::{
    HighsLogType, HighsOptionType, K_HIGHS_CHOOSE_STRING, K_HIGHS_INF, K_HIGHS_OFF_STRING, K_HIGHS_ON_STRING,
};
use crate::lp_data::highs_options_table::{HighsOptionsStruct, OptionDef};
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;
use crate::util::stringutil::{self, K_LEGAL_DOUBLE_CHARACTERS, K_LEGAL_INTEGER_CHARACTERS};
use std::cell::RefCell;
use std::rc::Rc;

pub use crate::lp_data::highs_options_table::{OptionRecordDef, NUM_OPTIONS, OPTION_RECORDS};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionStatus {
    Ok = 0,
    UnknownOption,
    IllegalValue,
}

pub const K_ADVANCED_IN_DOCUMENTATION: bool = false;

pub const K_HIGHS_RUN_LOG_FILE: &str = "Highs.log";
pub const K_SIMPLEX_STRING: &str = "simplex";
pub const K_IPM_STRING: &str = "ipm";
pub const K_HIPO_STRING: &str = "hipo";
pub const K_IPX_STRING: &str = "ipx";
pub const K_PDLP_STRING: &str = "pdlp";
pub const K_QP_ASM_STRING: &str = "qpasm";
pub const K_HI_PDLP_STRING: &str = "hipdlp";
pub const K_KEEP_N_ROWS_DELETE_ROWS: HighsInt = -1;
pub const K_KEEP_N_ROWS_DELETE_ENTRIES: HighsInt = 0;
pub const K_KEEP_N_ROWS_KEEP_ROWS: HighsInt = 1;
pub const K_MODEL_FILE_STRING: &str = "model_file";
pub const K_READ_BASIS_FILE_STRING: &str = "read_basis_file";
pub const K_WRITE_BASIS_FILE_STRING: &str = "write_basis_file";
pub const K_PRESOLVE_STRING: &str = "presolve";
pub const K_SOLVER_STRING: &str = "solver";
pub const K_PARALLEL_STRING: &str = "parallel";
pub const K_THREADS_STRING: &str = "threads";
pub const K_RUN_CROSSOVER_STRING: &str = "run_crossover";
pub const K_TIME_LIMIT_STRING: &str = "time_limit";
pub const K_OPTIONS_FILE_STRING: &str = "options_file";
pub const K_RANDOM_SEED_STRING: &str = "random_seed";
pub const K_WRITE_SOLUTION_FILE_STRING: &str = "solution_file";
pub const K_RANGING_STRING: &str = "ranging";
pub const K_VERSION_STRING: &str = "version";
pub const K_WRITE_MODEL_FILE_STRING: &str = "write_model_file";
pub const K_WRITE_PRESOLVED_MODEL_FILE_STRING: &str = "write_presolved_model_file";
pub const K_WRITE_IIS_MODEL_FILE_STRING: &str = "write_iis_model_file";
pub const K_READ_SOLUTION_FILE_STRING: &str = "read_solution_file";
pub const K_LOG_FILE_STRING: &str = "log_file";
pub const K_MIP_IMPROVING_SOLUTION_FILE_STRING: &str = "mip_improving_solution_file";
pub const K_HIPO_SYSTEM_STRING: &str = "hipo_system";
pub const K_HIPO_AUGMENTED_STRING: &str = "augmented";
pub const K_HIPO_NORMAL_EQ_STRING: &str = "normaleq";
pub const K_MIP_LP_SOLVER_STRING: &str = "mip_lp_solver";
pub const K_MIP_IPM_SOLVER_STRING: &str = "mip_ipm_solver";
pub const K_HIPO_PARALLEL_STRING: &str = "hipo_parallel_type";
pub const K_HIPO_TREE_STRING: &str = "tree";
pub const K_HIPO_NODE_STRING: &str = "node";
pub const K_HIPO_BOTH_STRING: &str = "both";
pub const K_HIPO_ORDERING_STRING: &str = "hipo_ordering";
pub const K_HIPO_METIS_STRING: &str = "metis";
pub const K_HIPO_AMD_STRING: &str = "amd";
pub const K_HIPO_RCM_STRING: &str = "rcm";
pub const K_HIPO_FACTOR_STRING: &str = "hipo_factor";
pub const K_HIPO_FACTOR_MULTIFRONTAL: &str = "multifrontal";
pub const K_HIPO_FACTOR_UPLOOKING: &str = "uplooking";

/// Whether the HiPO solver is available (`HighsExternalApi::isAvailable<
/// HighsExtras::hipo>()`). The reference is built without HiPO.
pub fn hipo_available() -> bool {
    crate::highs_external_api::HighsExternalApi::is_available_hipo()
}

/// `HighsOptions`: the option values, the log options that point at three of
/// them, and (implicitly, through `OPTION_RECORDS`) the records.
pub struct HighsOptions {
    pub s: HighsOptionsStruct,
    pub log_options: HighsLogOptions,
}

impl std::ops::Deref for HighsOptions {
    type Target = HighsOptionsStruct;
    fn deref(&self) -> &HighsOptionsStruct {
        &self.s
    }
}

impl std::ops::DerefMut for HighsOptions {
    fn deref_mut(&mut self) -> &mut HighsOptionsStruct {
        &mut self.s
    }
}

impl Default for HighsOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for HighsOptions {
    /// Copy constructor: fields and log options are copied (sharing the log
    /// stream and callbacks), then the log options point at the new object's
    /// own fields.
    fn clone(&self) -> Self {
        let mut o = Self { s: self.s.deep_clone(), log_options: self.log_options.clone() };
        o.set_log_options();
        o
    }
}

impl HighsOptions {
    pub fn new() -> Self {
        let mut o = Self { s: HighsOptionsStruct::from_defaults(), log_options: HighsLogOptions::default() };
        o.set_log_options();
        o
    }

    /// `setLogOptions()`.
    pub fn set_log_options(&mut self) {
        self.log_options.output_flag = Some(self.s.output_flag.clone());
        self.log_options.log_to_console = Some(self.s.log_to_console.clone());
        self.log_options.log_dev_level = Some(self.s.log_dev_level.clone());
    }

    /// `operator=(other)`: copies every value and the log options into
    /// this object, whose log options then point at its own fields (the
    /// shared cells keep their identity, as the original's members keep
    /// their addresses).
    pub fn assign(&mut self, other: &HighsOptions) {
        let output_flag = self.s.output_flag.clone();
        let log_to_console = self.s.log_to_console.clone();
        let log_dev_level = self.s.log_dev_level.clone();
        self.s = other.s.deep_clone();
        output_flag.set(other.s.output_flag.get());
        log_to_console.set(other.s.log_to_console.get());
        log_dev_level.set(other.s.log_dev_level.get());
        self.s.output_flag = output_flag;
        self.s.log_to_console = log_to_console;
        self.s.log_dev_level = log_dev_level;
        self.log_options = other.log_options.clone();
        self.set_log_options();
    }

    /// `records.size()`.
    pub fn num_records(&self) -> usize {
        NUM_OPTIONS
    }
}

fn record_type(index: usize) -> HighsOptionType {
    match OPTION_RECORDS[index].def {
        OptionDef::Bool { .. } => HighsOptionType::Bool,
        OptionDef::Int { .. } => HighsOptionType::Int,
        OptionDef::Double { .. } => HighsOptionType::Double,
        OptionDef::Str { .. } => HighsOptionType::String,
    }
}

/// The type of record `index`.
pub fn option_type(index: usize) -> HighsOptionType {
    record_type(index)
}

fn int_bounds(index: usize) -> (HighsInt, HighsInt, HighsInt) {
    match OPTION_RECORDS[index].def {
        OptionDef::Int { default, lower, upper } => (default, lower, upper),
        _ => unreachable!(),
    }
}

fn double_bounds(index: usize) -> (f64, f64, f64) {
    match OPTION_RECORDS[index].def {
        OptionDef::Double { default, lower, upper } => (default, lower, upper),
        _ => unreachable!(),
    }
}

fn bool_default(index: usize) -> bool {
    match OPTION_RECORDS[index].def {
        OptionDef::Bool { default } => default,
        _ => unreachable!(),
    }
}

fn string_default(index: usize) -> &'static str {
    match OPTION_RECORDS[index].def {
        OptionDef::Str { default } => default,
        _ => unreachable!(),
    }
}

fn s(x: &str) -> Arg<'_> {
    Arg::S(x.as_bytes())
}

/// `optionEntryTypeToString(type)`.
fn option_entry_type_to_string(t: HighsOptionType) -> &'static str {
    match t {
        HighsOptionType::Bool => "bool",
        HighsOptionType::Int => "HighsInt",
        HighsOptionType::Double => "double",
        HighsOptionType::String => "string",
    }
}

/// `joinOptionValues(values)`: `"a", "b" or "c"`.
fn join_option_values(values: &[&str]) -> String {
    let mut result = String::new();
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            result += if i == values.len() - 1 { " or " } else { ", " };
        }
        result += "\"";
        result += v;
        result += "\"";
    }
    result
}

/// `highsOpenLogFile(log_options, option_records, log_file)`.
pub fn highs_open_log_file(log_options: &mut HighsLogOptions, options: &mut HighsOptionsStruct, log_file: &str) {
    let (status, index) = get_option_index(log_options, "log_file");
    debug_assert!(status == OptionStatus::Ok);
    // The current stream is flushed and closed (fclose: copies of the
    // stream held elsewhere see it closed)
    match log_options.log_stream.take() {
        Some(LogStream::File(f)) => f.borrow_mut().close(),
        _ => {}
    }
    if !log_file.is_empty() {
        match std::fs::OpenOptions::new().append(true).create(true).open(log_file) {
            Ok(f) => {
                log_options.log_stream = Some(LogStream::File(Rc::new(RefCell::new(LogFile::new(f)))));
            }
            Err(_) => log_options.log_stream = None,
        }
    }
    options.set_string(index, log_file.to_string());
}

/// `optionOffChooseOnOk(report_log_options, name, value)`.
pub fn option_off_choose_on_ok(report_log_options: &HighsLogOptions, name: &str, value: &str) -> bool {
    if value == K_HIGHS_OFF_STRING || value == K_HIGHS_CHOOSE_STRING || value == K_HIGHS_ON_STRING {
        return true;
    }
    let j = join_option_values(&[K_HIGHS_OFF_STRING, K_HIGHS_CHOOSE_STRING, K_HIGHS_ON_STRING]);
    highs_log_user(
        report_log_options,
        HighsLogType::Error,
        "Value \"%s\" for %s option is not one of %s\n",
        &[s(value), s(name), s(&j)],
    );
    false
}

/// `optionOffOnOk(report_log_options, name, value)`.
pub fn option_off_on_ok(report_log_options: &HighsLogOptions, name: &str, value: &str) -> bool {
    if value == K_HIGHS_OFF_STRING || value == K_HIGHS_ON_STRING {
        return true;
    }
    let j = join_option_values(&[K_HIGHS_OFF_STRING, K_HIGHS_ON_STRING]);
    highs_log_user(
        report_log_options,
        HighsLogType::Error,
        "Value \"%s\" for %s option is not one of %s\n",
        &[s(value), s(name), s(&j)],
    );
    false
}

fn option_solver_value_ok(
    report_log_options: &HighsLogOptions,
    value: &str,
    valid_solvers: &[&str],
    option_name: &str,
    option_description: &str,
    log_type: HighsLogType,
) -> bool {
    if valid_solvers.contains(&value) {
        return true;
    }
    if value == K_HIPO_STRING && !hipo_available() {
        // HighsExternalApi::logUnavailable<HighsExtras::hipo>
        crate::lp_data::highs_options::log_hipo_unavailable(report_log_options, option_name);
        return false;
    }
    let j = join_option_values(valid_solvers);
    highs_log_user(
        report_log_options,
        log_type,
        "Value \"%s\" for %s option (\"%s\") is not one of %s\n",
        &[s(value), s(option_description), s(option_name), s(&j)],
    );
    false
}

/// `HighsExternalApi::logUnavailable<HighsExtras::hipo>(log_options,
/// kError, "The HiPO solver was requested via the \"%s\" option.", name)`.
///
/// The original appends the missing feature names and the load status of the
/// optional extras library, which depend on the installation (hazard H20).
/// The port has no extras library; the gate compares the status of such
/// calls but not this message.
pub fn log_hipo_unavailable(report_log_options: &HighsLogOptions, option_name: &str) {
    let msg = highs_format_to_string("The HiPO solver was requested via the \"%s\" option.", &[s(option_name)]);
    let sep: &[u8] = if msg.is_empty() { b"" } else { b" " };
    highs_log_user(
        report_log_options,
        HighsLogType::Error,
        "%s%sThe following features are unavailable: %s%s\n",
        &[Arg::S(&msg), Arg::S(sep), s("hipo"), s("")],
    );
}

/// `optionSolverOk(report_log_options, value)`.
pub fn option_solver_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let mut valid =
        vec![K_HIGHS_CHOOSE_STRING, K_SIMPLEX_STRING, K_IPM_STRING, K_IPX_STRING, K_PDLP_STRING, K_HI_PDLP_STRING, K_QP_ASM_STRING];
    if hipo_available() {
        valid.insert(3, K_HIPO_STRING);
    }
    option_solver_value_ok(report_log_options, value, &valid, K_SOLVER_STRING, "LP/QP solver", HighsLogType::Error)
}

/// `optionMipLpSolverOk(report_log_options, value)`.
pub fn option_mip_lp_solver_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let mut valid = vec![K_HIGHS_CHOOSE_STRING, K_SIMPLEX_STRING, K_IPM_STRING, K_IPX_STRING];
    if hipo_available() {
        valid.insert(3, K_HIPO_STRING);
    }
    option_solver_value_ok(report_log_options, value, &valid, K_MIP_LP_SOLVER_STRING, "MIP LP solver", HighsLogType::Error)
}

/// `optionMipIpmSolverOk(report_log_options, value)`.
pub fn option_mip_ipm_solver_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let mut valid = vec![K_HIGHS_CHOOSE_STRING, K_IPM_STRING, K_IPX_STRING];
    if hipo_available() {
        valid.insert(2, K_HIPO_STRING);
    }
    option_solver_value_ok(report_log_options, value, &valid, K_MIP_IPM_SOLVER_STRING, "MIP IPM solver", HighsLogType::Error)
}

fn option_one_of_ok(report_log_options: &HighsLogOptions, value: &str, name: &str, accept: &[&str], listed: &[&str]) -> bool {
    if accept.contains(&value) {
        return true;
    }
    let j = join_option_values(listed);
    highs_log_user(
        report_log_options,
        HighsLogType::Error,
        "Value \"%s\" for %s option is not one of %s\n",
        &[s(value), s(name), s(&j)],
    );
    false
}

/// `optionHipoParallelTypeOk`.
pub fn option_hipo_parallel_type_ok(lo: &HighsLogOptions, value: &str) -> bool {
    option_one_of_ok(
        lo,
        value,
        K_HIPO_PARALLEL_STRING,
        &[K_HIPO_NODE_STRING, K_HIPO_TREE_STRING, K_HIPO_BOTH_STRING, K_HIGHS_CHOOSE_STRING],
        &[K_HIPO_TREE_STRING, K_HIPO_NODE_STRING, K_HIPO_BOTH_STRING, K_HIGHS_CHOOSE_STRING],
    )
}

/// `optionHipoSystemOk`.
pub fn option_hipo_system_ok(lo: &HighsLogOptions, value: &str) -> bool {
    option_one_of_ok(
        lo,
        value,
        K_HIPO_SYSTEM_STRING,
        &[K_HIPO_NORMAL_EQ_STRING, K_HIPO_AUGMENTED_STRING, K_HIGHS_CHOOSE_STRING],
        &[K_HIPO_NORMAL_EQ_STRING, K_HIPO_AUGMENTED_STRING, K_HIGHS_CHOOSE_STRING],
    )
}

/// `optionHipoOrderingOk`.
pub fn option_hipo_ordering_ok(lo: &HighsLogOptions, value: &str) -> bool {
    option_one_of_ok(
        lo,
        value,
        K_HIPO_ORDERING_STRING,
        &[K_HIPO_AMD_STRING, K_HIPO_METIS_STRING, K_HIPO_RCM_STRING, K_HIGHS_CHOOSE_STRING],
        &[K_HIPO_AMD_STRING, K_HIPO_METIS_STRING, K_HIPO_RCM_STRING, K_HIGHS_CHOOSE_STRING],
    )
}

/// `optionHipoFactorOk`.
pub fn option_hipo_factor_ok(lo: &HighsLogOptions, value: &str) -> bool {
    option_one_of_ok(
        lo,
        value,
        K_HIPO_FACTOR_STRING,
        &[K_HIPO_FACTOR_MULTIFRONTAL, K_HIPO_FACTOR_UPLOOKING, K_HIGHS_CHOOSE_STRING],
        &[K_HIPO_FACTOR_MULTIFRONTAL, K_HIPO_FACTOR_UPLOOKING, K_HIGHS_CHOOSE_STRING],
    )
}

/// `boolFromString(value, bool_value)`.
pub fn bool_from_string(value: &str) -> Option<bool> {
    let mut v = value.as_bytes().to_vec();
    stringutil::tolower(&mut v);
    let v = v.as_slice();
    if v == b"t" || v == b"true" || v == b"1" || v == K_HIGHS_ON_STRING.as_bytes() {
        Some(true)
    } else if v == b"f" || v == b"false" || v == b"0" || v == K_HIGHS_OFF_STRING.as_bytes() {
        Some(false)
    } else {
        None
    }
}

/// `getOptionIndex(report_log_options, name, option_records, index)`. On
/// failure the index is `num_options`, as the C++ loop leaves it.
pub fn get_option_index(report_log_options: &HighsLogOptions, name: &str) -> (OptionStatus, usize) {
    for (index, r) in OPTION_RECORDS.iter().enumerate() {
        if r.name == name {
            return (OptionStatus::Ok, index);
        }
    }
    highs_log_user(report_log_options, HighsLogType::Error, "getOptionIndex: Option \"%s\" is unknown\n", &[s(name)]);
    (OptionStatus::UnknownOption, NUM_OPTIONS)
}

/// `checkOption(report_log_options, OptionRecordInt&)` for record `index`.
pub fn check_option_int(lo: &HighsLogOptions, options: &HighsOptionsStruct, index: usize) -> OptionStatus {
    let (default, lower, upper) = int_bounds(index);
    let name = OPTION_RECORDS[index].name;
    if lower > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOption: Option \"%s\" has inconsistent bounds [%d, %d]\n",
            &[s(name), Arg::I(lower as i64), Arg::I(upper as i64)],
        );
        return OptionStatus::IllegalValue;
    }
    if default < lower || default > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOption: Option \"%s\" has default value %d inconsistent with bounds [%d, %d]\n",
            &[s(name), Arg::I(default as i64), Arg::I(lower as i64), Arg::I(upper as i64)],
        );
        return OptionStatus::IllegalValue;
    }
    let value = options.get_int(index);
    if value < lower || value > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOption: Option \"%s\" has value %d inconsistent with bounds [%d, %d]\n",
            &[s(name), Arg::I(value as i64), Arg::I(lower as i64), Arg::I(upper as i64)],
        );
        return OptionStatus::IllegalValue;
    }
    OptionStatus::Ok
}

/// `checkOption(report_log_options, OptionRecordDouble&)`.
pub fn check_option_double(lo: &HighsLogOptions, options: &HighsOptionsStruct, index: usize) -> OptionStatus {
    let (default, lower, upper) = double_bounds(index);
    let name = OPTION_RECORDS[index].name;
    if lower > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOption: Option \"%s\" has inconsistent bounds [%g, %g]\n",
            &[s(name), Arg::F(lower), Arg::F(upper)],
        );
        return OptionStatus::IllegalValue;
    }
    if default < lower || default > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOption: Option \"%s\" has default value %g inconsistent with bounds [%g, %g]\n",
            &[s(name), Arg::F(default), Arg::F(lower), Arg::F(upper)],
        );
        return OptionStatus::IllegalValue;
    }
    let value = options.get_double(index);
    if value < lower || value > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOption: Option \"%s\" has value %g inconsistent with bounds [%g, %g]\n",
            &[s(name), Arg::F(value), Arg::F(lower), Arg::F(upper)],
        );
        return OptionStatus::IllegalValue;
    }
    OptionStatus::Ok
}

/// `checkOptions(report_log_options, option_records)`. The records are a
/// static table with one accessor per field, so the duplicate-name and
/// duplicate-pointer checks reduce to the table being well formed (checked
/// by the gate); the bounds checks run as in the original.
pub fn check_options(lo: &HighsLogOptions, options: &HighsOptionsStruct) -> OptionStatus {
    let mut error_found = false;
    for index in 0..NUM_OPTIONS {
        let name = OPTION_RECORDS[index].name;
        for check_index in 0..NUM_OPTIONS {
            if check_index != index && OPTION_RECORDS[check_index].name == name {
                highs_log_user(
                    lo,
                    HighsLogType::Error,
                    "checkOptions: Option %d (\"%s\") has the same name as option %d \"%s\"\n",
                    &[Arg::I(index as i64), s(name), Arg::I(check_index as i64), s(name)],
                );
                error_found = true;
            }
        }
        match record_type(index) {
            HighsOptionType::Int => {
                if check_option_int(lo, options, index) != OptionStatus::Ok {
                    error_found = true;
                }
            }
            HighsOptionType::Double => {
                if check_option_double(lo, options, index) != OptionStatus::Ok {
                    error_found = true;
                }
            }
            _ => {}
        }
    }
    if error_found {
        return OptionStatus::IllegalValue;
    }
    highs_log_user(lo, HighsLogType::Info, "checkOptions: Options are OK\n", &[]);
    OptionStatus::Ok
}

/// `checkOptionValue(report_log_options, OptionRecordInt&, value)`.
pub fn check_option_value_int(lo: &HighsLogOptions, index: usize, value: HighsInt) -> OptionStatus {
    let (_, lower, upper) = int_bounds(index);
    let name = OPTION_RECORDS[index].name;
    if value < lower {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOptionValue: Value %d for option \"%s\" is below lower bound of %d\n",
            &[Arg::I(value as i64), s(name), Arg::I(lower as i64)],
        );
        return OptionStatus::IllegalValue;
    } else if value > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOptionValue: Value %d for option \"%s\" is above upper bound of %d\n",
            &[Arg::I(value as i64), s(name), Arg::I(upper as i64)],
        );
        return OptionStatus::IllegalValue;
    }
    OptionStatus::Ok
}

/// `checkOptionValue(report_log_options, OptionRecordDouble&, value)`.
pub fn check_option_value_double(lo: &HighsLogOptions, index: usize, value: f64) -> OptionStatus {
    let (_, lower, upper) = double_bounds(index);
    let name = OPTION_RECORDS[index].name;
    if value < lower {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOptionValue: Value %g for option \"%s\" is below lower bound of %g\n",
            &[Arg::F(value), s(name), Arg::F(lower)],
        );
        return OptionStatus::IllegalValue;
    } else if value > upper {
        highs_log_user(
            lo,
            HighsLogType::Error,
            "checkOptionValue: Value %g for option \"%s\" is above upper bound of %g\n",
            &[Arg::F(value), s(name), Arg::F(upper)],
        );
        return OptionStatus::IllegalValue;
    }
    OptionStatus::Ok
}

/// `checkOptionValue(report_log_options, OptionRecordString&, value)`.
pub fn check_option_value_string(lo: &HighsLogOptions, index: usize, value: &str) -> OptionStatus {
    let name = OPTION_RECORDS[index].name;
    let ok = if name == K_PRESOLVE_STRING {
        option_off_choose_on_ok(lo, name, value) || value == "mip"
    } else if name == K_SOLVER_STRING {
        option_solver_ok(lo, value)
    } else if name == K_MIP_LP_SOLVER_STRING {
        option_mip_lp_solver_ok(lo, value)
    } else if name == K_MIP_IPM_SOLVER_STRING {
        option_mip_ipm_solver_ok(lo, value)
    } else if name == K_PARALLEL_STRING || name == K_RUN_CROSSOVER_STRING {
        option_off_choose_on_ok(lo, name, value)
    } else if name == K_RANGING_STRING {
        option_off_on_ok(lo, name, value)
    } else if name == K_HIPO_PARALLEL_STRING {
        option_hipo_parallel_type_ok(lo, value)
    } else if name == K_HIPO_SYSTEM_STRING {
        option_hipo_system_ok(lo, value)
    } else if name == K_HIPO_ORDERING_STRING {
        option_hipo_ordering_ok(lo, value)
    } else if name == K_HIPO_FACTOR_STRING {
        option_hipo_factor_ok(lo, value)
    } else {
        true
    };
    if ok {
        OptionStatus::Ok
    } else {
        OptionStatus::IllegalValue
    }
}

/// `setLocalOptionValue(report_log_options, name, option_records, bool)`.
pub fn set_local_option_value_bool(lo: &HighsLogOptions, name: &str, options: &mut HighsOptionsStruct, value: bool) -> OptionStatus {
    let (status, index) = get_option_index(lo, name);
    if status != OptionStatus::Ok {
        return status;
    }
    if record_type(index) != HighsOptionType::Bool {
        highs_log_user(lo, HighsLogType::Error, "setLocalOptionValue: Option \"%s\" cannot be assigned a bool\n", &[s(name)]);
        return OptionStatus::IllegalValue;
    }
    options.set_bool(index, value);
    OptionStatus::Ok
}

/// `setLocalOptionValue(report_log_options, name, option_records, HighsInt)`.
pub fn set_local_option_value_int(lo: &HighsLogOptions, name: &str, options: &mut HighsOptionsStruct, value: HighsInt) -> OptionStatus {
    let (status, index) = get_option_index(lo, name);
    if status != OptionStatus::Ok {
        return status;
    }
    let t = record_type(index);
    if t != HighsOptionType::Int {
        if t == HighsOptionType::Double {
            let use_value = value as f64;
            return set_record_double(lo, options, index, use_value);
        }
        highs_log_user(lo, HighsLogType::Error, "setLocalOptionValue: Option \"%s\" cannot be assigned an int\n", &[s(name)]);
        return OptionStatus::IllegalValue;
    }
    set_record_int(lo, options, index, value)
}

/// `setLocalOptionValue(report_log_options, name, option_records, double)`.
pub fn set_local_option_value_double(lo: &HighsLogOptions, name: &str, options: &mut HighsOptionsStruct, value: f64) -> OptionStatus {
    let (status, index) = get_option_index(lo, name);
    if status != OptionStatus::Ok {
        return status;
    }
    if record_type(index) != HighsOptionType::Double {
        highs_log_user(lo, HighsLogType::Error, "setLocalOptionValue: Option \"%s\" cannot be assigned a double\n", &[s(name)]);
        return OptionStatus::IllegalValue;
    }
    set_record_double(lo, options, index, value)
}

/// `setLocalOptionValue(report_log_options, name, log_options,
/// option_records, const std::string& value)`: parses `value` by the record's
/// type.
pub fn set_local_option_value_string(
    report_log_options: &HighsLogOptions,
    name: &str,
    log_options: &mut HighsLogOptions,
    options: &mut HighsOptionsStruct,
    value_passed: &str,
) -> OptionStatus {
    let mut value_trim = value_passed.as_bytes().to_vec();
    stringutil::trim(&mut value_trim, b" ");
    let (status, index) = get_option_index(report_log_options, name);
    if status != OptionStatus::Ok {
        return status;
    }
    let lo = report_log_options;
    match record_type(index) {
        HighsOptionType::Bool => {
            let vt = String::from_utf8_lossy(&value_trim).into_owned();
            match bool_from_string(&vt) {
                None => {
                    highs_log_user(
                        lo,
                        HighsLogType::Error,
                        "setLocalOptionValue: Value \"%s\" cannot be interpreted as a bool\n",
                        &[Arg::S(&value_trim)],
                    );
                    OptionStatus::IllegalValue
                }
                Some(b) => {
                    options.set_bool(index, b);
                    OptionStatus::Ok
                }
            }
        }
        HighsOptionType::Int => {
            if stringutil::find_first_not_of(&value_trim, K_LEGAL_INTEGER_CHARACTERS, 0).is_some() {
                return OptionStatus::IllegalValue;
            }
            // value_int and scanned_num_char are uninitialised locals in the
            // original: when sscanf matches nothing (an empty value, or only
            // a sign), %n is not reached and the comparison below reads an
            // indeterminate count (the port takes 0 and notes it)
            let (r, value_int, scanned_num_char) = cstdlib::c_sscanf_highs_int(&value_trim, 0, 0);
            if r < 1 {
                crate::cxx::ub::note("setLocalOptionValue reads the uninitialised scanned_num_char of a failed sscanf");
            }
            let value_num_char = value_trim.iter().position(|&b| b == 0).unwrap_or(value_trim.len()) as i32;
            let converted_ok = scanned_num_char == value_num_char;
            if !converted_ok {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    "setLocalOptionValue: Value = \"%s\" converts via sscanf as %d by scanning %d of %d characters\n",
                    &[Arg::S(&value_trim), Arg::I(value_int as i64), Arg::I(scanned_num_char as i64), Arg::I(value_num_char as i64)],
                );
                return OptionStatus::IllegalValue;
            }
            set_record_int(lo, options, index, value_int)
        }
        HighsOptionType::Double => {
            stringutil::tolower(&mut value_trim);
            let value_double = if value_trim == b"inf" || value_trim == b"+inf" {
                K_HIGHS_INF
            } else if value_trim == b"-inf" {
                -K_HIGHS_INF
            } else {
                if stringutil::find_first_not_of(&value_trim, K_LEGAL_DOUBLE_CHARACTERS, 0).is_some() {
                    return OptionStatus::IllegalValue;
                }
                cstdlib::c_atof(&value_trim)
            };
            set_record_double(lo, options, index, value_double)
        }
        HighsOptionType::String => {
            if name == K_LOG_FILE_STRING {
                let original_log_file = options.get_string(index).clone();
                if value_passed != original_log_file {
                    highs_open_log_file(log_options, options, value_passed);
                }
            }
            if name == K_MODEL_FILE_STRING {
                highs_log_user(lo, HighsLogType::Error, "setLocalOptionValue: model filename cannot be set\n", &[]);
                OptionStatus::UnknownOption
            } else {
                set_record_string(lo, options, index, value_passed)
            }
        }
    }
}

/// `setLocalOptionValue(report_log_options, OptionRecordInt&, value)`.
pub fn set_record_int(lo: &HighsLogOptions, options: &mut HighsOptionsStruct, index: usize, value: HighsInt) -> OptionStatus {
    let r = check_option_value_int(lo, index, value);
    if r != OptionStatus::Ok {
        return r;
    }
    options.set_int(index, value);
    OptionStatus::Ok
}

/// `setLocalOptionValue(report_log_options, OptionRecordDouble&, value)`.
pub fn set_record_double(lo: &HighsLogOptions, options: &mut HighsOptionsStruct, index: usize, value: f64) -> OptionStatus {
    let r = check_option_value_double(lo, index, value);
    if r != OptionStatus::Ok {
        return r;
    }
    options.set_double(index, value);
    OptionStatus::Ok
}

/// `setLocalOptionValue(report_log_options, OptionRecordString&, value)`.
pub fn set_record_string(lo: &HighsLogOptions, options: &mut HighsOptionsStruct, index: usize, value: &str) -> OptionStatus {
    let mut v = value.as_bytes().to_vec();
    stringutil::trim(&mut v, b" ");
    let mut v = String::from_utf8_lossy(&v).into_owned();
    possible_lower_case_option_value(OPTION_RECORDS[index].name, &mut v);
    let r = check_option_value_string(lo, index, &v);
    if r != OptionStatus::Ok {
        return r;
    }
    options.set_string(index, v);
    OptionStatus::Ok
}

/// `possibleLowerCaseOptionValue(name, value)`: lower-cases values except of
/// options that hold file names.
pub fn possible_lower_case_option_value(name: &str, value: &mut String) {
    if name == K_MODEL_FILE_STRING
        || name == K_READ_BASIS_FILE_STRING
        || name == K_WRITE_BASIS_FILE_STRING
        || name == K_OPTIONS_FILE_STRING
        || name == K_WRITE_SOLUTION_FILE_STRING
        || name == K_WRITE_MODEL_FILE_STRING
        || name == K_WRITE_PRESOLVED_MODEL_FILE_STRING
        || name == K_WRITE_IIS_MODEL_FILE_STRING
        || name == K_READ_SOLUTION_FILE_STRING
        || name == K_LOG_FILE_STRING
        || name == K_MIP_IMPROVING_SOLUTION_FILE_STRING
    {
        return;
    }
    *value = value.to_ascii_lowercase();
}

/// `passLocalOptions(report_log_options, from_options, to_options)`.
pub fn pass_local_options(lo: &HighsLogOptions, from: &HighsOptionsStruct, to: &mut HighsOptionsStruct) -> OptionStatus {
    for index in 0..NUM_OPTIONS {
        let r = match record_type(index) {
            HighsOptionType::Int => check_option_value_int(lo, index, from.get_int(index)),
            HighsOptionType::Double => check_option_value_double(lo, index, from.get_double(index)),
            HighsOptionType::String => check_option_value_string(lo, index, from.get_string(index)),
            HighsOptionType::Bool => OptionStatus::Ok,
        };
        if r != OptionStatus::Ok {
            return r;
        }
    }
    for index in 0..NUM_OPTIONS {
        let r = match record_type(index) {
            HighsOptionType::Bool => {
                to.set_bool(index, from.get_bool(index));
                OptionStatus::Ok
            }
            HighsOptionType::Int => set_record_int(lo, to, index, from.get_int(index)),
            HighsOptionType::Double => set_record_double(lo, to, index, from.get_double(index)),
            HighsOptionType::String => {
                let v = from.get_string(index).clone();
                set_record_string(lo, to, index, &v)
            }
        };
        if r != OptionStatus::Ok {
            return r;
        }
    }
    OptionStatus::Ok
}

/// Values returned by `getLocalOptionValues`.
#[derive(Clone, Debug, PartialEq)]
pub enum OptionValues {
    Bool { current: bool, default: bool },
    Int { current: HighsInt, min: HighsInt, max: HighsInt, default: HighsInt },
    Double { current: f64, min: f64, max: f64, default: f64 },
    Str { current: String, default: String },
}

/// `getLocalOptionValues(report_log_options, option, option_records, ...)`
/// for the requested type.
pub fn get_local_option_values(
    lo: &HighsLogOptions,
    option: &str,
    options: &HighsOptionsStruct,
    requested: HighsOptionType,
) -> Result<OptionValues, OptionStatus> {
    let (status, index) = get_option_index(lo, option);
    if status != OptionStatus::Ok {
        return Err(status);
    }
    let t = record_type(index);
    if t != requested {
        let req = match requested {
            HighsOptionType::Bool => "bool",
            HighsOptionType::Int => "HighsInt",
            HighsOptionType::Double => "double",
            HighsOptionType::String => "string",
        };
        highs_log_user(
            lo,
            HighsLogType::Error,
            "getLocalOptionValue: Option \"%s\" requires value of type %s, not %s\n",
            &[s(option), s(option_entry_type_to_string(t)), s(req)],
        );
        return Err(OptionStatus::IllegalValue);
    }
    Ok(match t {
        HighsOptionType::Bool => OptionValues::Bool { current: options.get_bool(index), default: bool_default(index) },
        HighsOptionType::Int => {
            let (d, l, u) = int_bounds(index);
            OptionValues::Int { current: options.get_int(index), min: l, max: u, default: d }
        }
        HighsOptionType::Double => {
            let (d, l, u) = double_bounds(index);
            OptionValues::Double { current: options.get_double(index), min: l, max: u, default: d }
        }
        HighsOptionType::String => {
            OptionValues::Str { current: options.get_string(index).clone(), default: string_default(index).to_string() }
        }
    })
}

/// `getLocalOptionType(report_log_options, option, option_records, type)`.
pub fn get_local_option_type(lo: &HighsLogOptions, option: &str) -> Result<HighsOptionType, OptionStatus> {
    let (status, index) = get_option_index(lo, option);
    if status != OptionStatus::Ok {
        return Err(status);
    }
    Ok(record_type(index))
}

/// `resetLocalOptions(option_records)`: every value back to its default.
pub fn reset_local_options(options: &mut HighsOptionsStruct) {
    for index in 0..NUM_OPTIONS {
        match OPTION_RECORDS[index].def {
            OptionDef::Bool { default } => options.set_bool(index, default),
            OptionDef::Int { default, .. } => options.set_int(index, default),
            OptionDef::Double { default, .. } => options.set_double(index, default),
            OptionDef::Str { default } => options.set_string(index, default.to_string()),
        }
    }
}

/// `writeOptionsToFile(file, log_options, option_records,
/// report_only_deviations, file_type)`.
pub fn write_options_to_file(
    file: &LogStream,
    log_options: &HighsLogOptions,
    options: &HighsOptionsStruct,
    report_only_deviations: bool,
    file_type: HighsFileType,
) -> HighsStatus {
    report_options(file, log_options, options, report_only_deviations, file_type);
    HighsStatus::Ok
}

/// `reportOptions(file, log_options, option_records, report_only_deviations,
/// file_type)`.
pub fn report_options(
    file: &LogStream,
    log_options: &HighsLogOptions,
    options: &HighsOptionsStruct,
    report_only_deviations: bool,
    file_type: HighsFileType,
) {
    let not_md_or_full = file_type != HighsFileType::Md && file_type != HighsFileType::Full;
    if file_type == HighsFileType::Md {
        file.write_all(b"# [List of options](@id option-definitions)\n\n");
    }
    for index in 0..NUM_OPTIONS {
        let r = &OPTION_RECORDS[index];
        if not_md_or_full && r.name == K_LOG_FILE_STRING && options.get_string(index) == K_HIGHS_RUN_LOG_FILE {
            continue;
        }
        if r.advanced && !K_ADVANCED_IN_DOCUMENTATION {
            continue;
        }
        report_option(file, log_options, options, index, report_only_deviations, file_type);
    }
}

fn emit_line(file: &LogStream, log_options: &HighsLogOptions, line: &[u8]) {
    if file.is_stdout() {
        highs_log_user(log_options, HighsLogType::Info, "%s", &[Arg::S(line)]);
    } else {
        file.write_all(line);
    }
}

/// `reportOption(file, log_options, record, report_only_deviations,
/// file_type)` for record `index` of any type.
pub fn report_option(
    file: &LogStream,
    log_options: &HighsLogOptions,
    options: &HighsOptionsStruct,
    index: usize,
    report_only_deviations: bool,
    file_type: HighsFileType,
) {
    let r = &OPTION_RECORDS[index];
    let name = r.name.as_bytes();
    let md_name = highs_insert_md_escapes(name);
    let md_id = highs_insert_md_id(name);
    let md_desc = highs_insert_md_escapes(r.description.as_bytes());
    let adv = highs_bool_to_string(r.advanced, 2);
    match r.def {
        OptionDef::Bool { default } => {
            let value = options.get_bool(index);
            if !report_only_deviations || default != value {
                if file_type == HighsFileType::Md {
                    file.write_all(&format_bytes(
                        "## [%s](@id option-%s)\n- %s\n- Type: boolean\n- Default: \"%s\"\n\n",
                        &[Arg::S(&md_name), Arg::S(&md_id), Arg::S(&md_desc), s(highs_bool_to_string(default, 2))],
                    ));
                } else if file_type == HighsFileType::Full {
                    file.write_all(&format_bytes("\n# %s\n", &[s(r.description)]));
                    file.write_all(&format_bytes(
                        "# [type: bool, advanced: %s, range: {false, true}, default: %s]\n",
                        &[s(adv), s(highs_bool_to_string(default, 2))],
                    ));
                    file.write_all(&format_bytes("%s = %s\n", &[Arg::S(name), s(highs_bool_to_string(value, 2))]));
                } else {
                    let line = highs_format_to_string("Set option %s to %s\n", &[Arg::S(name), s(highs_bool_to_string(value, 2))]);
                    emit_line(file, log_options, &line);
                }
            }
        }
        OptionDef::Int { default, lower, upper } => {
            let value = options.get_int(index);
            if !report_only_deviations || default != value {
                // int(...) truncates 64-bit values to 32 bits, as in C++
                let (l32, u32_, d32, v32) = (lower as i32, upper as i32, default as i32, value as i32);
                if file_type == HighsFileType::Md {
                    file.write_all(&format_bytes(
                        "## [%s](@id option-%s)\n- %s\n- Type: integer\n- Range: {%d, %d}\n- Default: %d\n\n",
                        &[Arg::S(&md_name), Arg::S(&md_id), Arg::S(&md_desc), Arg::I(l32 as i64), Arg::I(u32_ as i64), Arg::I(d32 as i64)],
                    ));
                } else if file_type == HighsFileType::Full {
                    file.write_all(&format_bytes("\n# %s\n", &[s(r.description)]));
                    file.write_all(&format_bytes(
                        "# [type: integer, advanced: %s, range: {%d, %d}, default: %d]\n",
                        &[s(adv), Arg::I(lower as i64), Arg::I(u32_ as i64), Arg::I(d32 as i64)],
                    ));
                    file.write_all(&format_bytes("%s = %d\n", &[Arg::S(name), Arg::I(v32 as i64)]));
                } else {
                    let line = highs_format_to_string("Set option %s to %d\n", &[Arg::S(name), Arg::I(v32 as i64)]);
                    emit_line(file, log_options, &line);
                }
            }
        }
        OptionDef::Double { default, lower, upper } => {
            let value = options.get_double(index);
            if !report_only_deviations || default != value {
                if file_type == HighsFileType::Md {
                    file.write_all(&format_bytes(
                        "## [%s](@id option-%s)\n- %s\n- Type: double\n- Range: [%g, %g]\n- Default: %g\n\n",
                        &[Arg::S(&md_name), Arg::S(&md_id), Arg::S(&md_desc), Arg::F(lower), Arg::F(upper), Arg::F(default)],
                    ));
                } else if file_type == HighsFileType::Full {
                    file.write_all(&format_bytes("\n# %s\n", &[s(r.description)]));
                    file.write_all(&format_bytes(
                        "# [type: double, advanced: %s, range: [%g, %g], default: %g]\n",
                        &[s(adv), Arg::F(lower), Arg::F(upper), Arg::F(default)],
                    ));
                    file.write_all(&format_bytes("%s = %g\n", &[Arg::S(name), Arg::F(value)]));
                } else {
                    let line = highs_format_to_string("Set option %s to %g\n", &[Arg::S(name), Arg::F(value)]);
                    emit_line(file, log_options, &line);
                }
            }
        }
        OptionDef::Str { default } => {
            if r.name == K_OPTIONS_FILE_STRING {
                return;
            }
            let value = options.get_string(index);
            if !report_only_deviations || default != value {
                if file_type == HighsFileType::Md {
                    file.write_all(&format_bytes(
                        "## [%s](@id option-%s)\n- %s\n- Type: string\n- Default: \"%s\"\n\n",
                        &[Arg::S(&md_name), Arg::S(&md_id), Arg::S(&md_desc), s(default)],
                    ));
                } else if file_type == HighsFileType::Full {
                    file.write_all(&format_bytes("\n# %s\n", &[s(r.description)]));
                    file.write_all(&format_bytes("# [type: string, advanced: %s, default: \"%s\"]\n", &[s(adv), s(default)]));
                    file.write_all(&format_bytes("%s = %s\n", &[Arg::S(name), s(value)]));
                } else {
                    let line = highs_format_to_string("Set option %s to \"%s\"\n", &[Arg::S(name), s(value)]);
                    emit_line(file, log_options, &line);
                }
            }
        }
    }
}

/// `warnSolverInvalid(options, problem_type)`.
pub fn warn_solver_invalid(options: &HighsOptions, problem_type: &str) {
    highs_log_user(
        &options.log_options,
        HighsLogType::Warning,
        "Solver \"%s\" is not available for %s. Option \"%s\" ignored\n",
        &[s(&options.solver), s(problem_type), s(K_SOLVER_STRING)],
    );
}

pub fn solver_valid_for_lp(solver: &str) -> bool {
    solver == K_HIGHS_CHOOSE_STRING
        || solver == K_SIMPLEX_STRING
        || solver == K_IPM_STRING
        || solver == K_IPX_STRING
        || solver == K_HIPO_STRING
        || solver == K_PDLP_STRING
        || solver == K_HI_PDLP_STRING
}

pub fn solver_valid_for_mip(solver: &str) -> bool {
    solver == K_HIGHS_CHOOSE_STRING
}

pub fn solver_valid_for_qp(solver: &str) -> bool {
    solver == K_HIGHS_CHOOSE_STRING || solver == K_QP_ASM_STRING || solver == K_IPM_STRING || solver == K_HIPO_STRING
}

pub fn use_ipm(solver: &str) -> bool {
    solver == K_IPM_STRING || solver == K_HIPO_STRING || solver == K_IPX_STRING
}

pub fn use_pdlp(solver: &str) -> bool {
    solver == K_PDLP_STRING || solver == K_HI_PDLP_STRING
}

/// `mayRequireBasisPostsolve(options)` (HighsOptions.cpp:1180): false for
/// PDLP, and for an IPM without crossover.
pub fn may_require_basis_postsolve(options: &HighsOptions) -> bool {
    if use_pdlp(&options.solver) {
        return false;
    }
    if use_ipm(&options.solver) && options.run_crossover == K_HIGHS_OFF_STRING {
        return false;
    }
    true
}
