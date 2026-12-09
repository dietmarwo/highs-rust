//! Port of `app/HighsRuntimeOptions.h`: the command-line values and
//! `loadOptions`, which applies them to the options.
//!
//! `setupCommandLineOptions` (the CLI11 definition of the command line) is
//! `cli11::App`.

use highs_rust::cxx::printf::{format_bytes, stdout_write, Arg};
use highs_rust::highs::{HIGHS_GITHASH, HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH};
use highs_rust::io::highs_io::{HighsFileType, HighsLogOptions, LogStream};
use highs_rust::io::load_options::{load_options_from_file, HighsLoadOptionsStatus};
use highs_rust::lp_data::hconst::K_HIGHS_COPYRIGHT_STATEMENT;
use highs_rust::lp_data::highs::third_party_notice;
use highs_rust::lp_data::highs_options::{
    set_local_option_value_double, set_local_option_value_int, set_local_option_value_string, write_options_to_file, HighsOptions,
    OptionStatus, K_PARALLEL_STRING, K_PRESOLVE_STRING, K_RANDOM_SEED_STRING, K_RANGING_STRING, K_READ_BASIS_FILE_STRING,
    K_READ_SOLUTION_FILE_STRING, K_RUN_CROSSOVER_STRING, K_SOLVER_STRING, K_THREADS_STRING, K_TIME_LIMIT_STRING,
    K_WRITE_BASIS_FILE_STRING, K_WRITE_MODEL_FILE_STRING, K_WRITE_SOLUTION_FILE_STRING,
};
use highs_rust::util::highs_int::HighsInt;

use crate::cli11::{App, CLI11_VERSION};

/// `HighsCommandLineOptions`.
#[derive(Clone, Debug, Default)]
pub struct HighsCommandLineOptions {
    pub cmd_version: bool,
    pub cmd_notice: bool,
    pub cmd_time_limit: f64,
    pub cmd_random_seed: i32,
    pub cmd_threads: i32,

    pub model_file: String,
    pub cmd_read_basis_file: String,
    pub cmd_write_basis_file: String,
    pub options_file: String,
    pub cmd_read_solution_file: String,
    pub cmd_presolve: String,
    pub cmd_solver: String,
    pub cmd_parallel: String,
    pub cmd_crossover: String,
    pub cmd_write_solution_file: String,
    pub cmd_write_model_file: String,
    pub cmd_ranging: String,
}

/// `std::cout << text`.
fn cout(text: &[u8]) {
    stdout_write(text);
}

/// `HighsExternalApi::getThirdPartyNotice<HighsExtras::appAll>()`:
/// `require<all, cli11>`, with the row of `HighsAppExternalDeps.h`.
fn app_third_party_notice() -> String {
    third_party_notice(&[["cli11", "CLI11", CLI11_VERSION, "BSD-3-Clause"]])
}

/// The value of `loadOptions`, with its `exit(0)` made explicit: the caller
/// exits at once (no destructor runs, as after `exit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadOptions {
    /// `false`
    Failed,
    /// `true`
    Loaded,
    /// `exit(0)` after printing the version
    Exit0,
}

/// `setLocalOptionValue(report_log_options, name, options.log_options,
/// options.records, value)` for a string.
fn set_string(report_log_options: &HighsLogOptions, name: &str, options: &mut HighsOptions, value: &str) -> OptionStatus {
    let HighsOptions { s, log_options } = options;
    set_local_option_value_string(report_log_options, name, log_options, s, value)
}

/// `loadOptions(app, report_log_options, c, options)`.
pub fn load_options(app: &App, report_log_options: &HighsLogOptions, c: &HighsCommandLineOptions, options: &mut HighsOptions) -> LoadOptions {
    if c.cmd_version || c.cmd_notice {
        cout(b"HiGHS version ");
        cout(&format_bytes(
            "%d.%d.%d",
            &[Arg::I(HIGHS_VERSION_MAJOR as i64), Arg::I(HIGHS_VERSION_MINOR as i64), Arg::I(HIGHS_VERSION_PATCH as i64)],
        ));
        cout(b" Githash ");
        cout(HIGHS_GITHASH.as_bytes());
        cout(b". ");
        cout(K_HIGHS_COPYRIGHT_STATEMENT.as_bytes());
        cout(b"\n");
        // HighsExternalApi::thirdPartyNoticeHeader()
        cout(b"Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details");
        cout(b"\n");

        if c.cmd_notice {
            cout(b"\n");
            cout(app_third_party_notice().as_bytes());
            cout(b"\n");
        }

        return LoadOptions::Exit0;
    }

    // Options file.
    if !c.options_file.is_empty() {
        match load_options_from_file(report_log_options, options, &c.options_file) {
            HighsLoadOptionsStatus::Error => return LoadOptions::Failed,
            HighsLoadOptionsStatus::Empty => {
                write_options_to_file(&LogStream::Stdout, &options.log_options, &options.s, false, HighsFileType::Full);
                return LoadOptions::Failed;
            }
            _ => {}
        }
    }

    // Read solution file option.
    if !c.cmd_read_solution_file.is_empty()
        && set_string(report_log_options, K_READ_SOLUTION_FILE_STRING, options, &c.cmd_read_solution_file) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Read basis file option.
    if !c.cmd_read_basis_file.is_empty()
        && set_string(report_log_options, K_READ_BASIS_FILE_STRING, options, &c.cmd_read_basis_file) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Write model file option.
    if !c.cmd_write_model_file.is_empty()
        && set_string(report_log_options, K_WRITE_MODEL_FILE_STRING, options, &c.cmd_write_model_file) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Write solution file option.
    if !c.cmd_write_solution_file.is_empty()
        && set_string(report_log_options, K_WRITE_SOLUTION_FILE_STRING, options, &c.cmd_write_solution_file) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Write basis file option.
    if !c.cmd_write_basis_file.is_empty()
        && set_string(report_log_options, K_WRITE_BASIS_FILE_STRING, options, &c.cmd_write_basis_file) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Handle command line option specifications.
    // Presolve option.
    if !c.cmd_presolve.is_empty() && set_string(report_log_options, K_PRESOLVE_STRING, options, &c.cmd_presolve) != OptionStatus::Ok {
        return LoadOptions::Failed;
    }

    // Solver option.
    if !c.cmd_solver.is_empty() && set_string(report_log_options, K_SOLVER_STRING, options, &c.cmd_solver) != OptionStatus::Ok {
        return LoadOptions::Failed;
    }

    // Parallel option.
    if !c.cmd_parallel.is_empty() && set_string(report_log_options, K_PARALLEL_STRING, options, &c.cmd_parallel) != OptionStatus::Ok {
        return LoadOptions::Failed;
    }

    // Threads option.
    if app.count(&format!("--{K_THREADS_STRING}")) > 0 {
        let value = c.cmd_threads as HighsInt;
        if set_local_option_value_int(report_log_options, K_THREADS_STRING, &mut options.s, value) != OptionStatus::Ok {
            return LoadOptions::Failed;
        }
    }

    // Run crossover option.
    if !c.cmd_crossover.is_empty()
        && set_string(report_log_options, K_RUN_CROSSOVER_STRING, options, &c.cmd_crossover) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Time limit option.
    if app.count(&format!("--{K_TIME_LIMIT_STRING}")) > 0
        && set_local_option_value_double(report_log_options, K_TIME_LIMIT_STRING, &mut options.s, c.cmd_time_limit) != OptionStatus::Ok
    {
        return LoadOptions::Failed;
    }

    // Random seed option.
    if app.count(&format!("--{K_RANDOM_SEED_STRING}")) > 0 {
        let value = c.cmd_random_seed as HighsInt;
        if set_local_option_value_int(report_log_options, K_RANDOM_SEED_STRING, &mut options.s, value) != OptionStatus::Ok {
            return LoadOptions::Failed;
        }
    }

    // Ranging option.
    if !c.cmd_ranging.is_empty() && set_string(report_log_options, K_RANGING_STRING, options, &c.cmd_ranging) != OptionStatus::Ok {
        return LoadOptions::Failed;
    }

    // (The commented-out "horrible hack for Windows Visual Studio" of the
    // original is not ported.)

    if c.model_file.is_empty() {
        cout(b"Please specify filename in .mps or .lp format\n");
        return LoadOptions::Failed;
    }

    LoadOptions::Loaded
}
