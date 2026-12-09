//! The `highs` command-line program: port of `app/RunHighs.cpp` (HiGHS
//! v1.16.1), with `app/HighsRuntimeOptions.h` in `highs_runtime_options`
//! and the part of CLI11 that stage 8f supports in `cli11`.
//!
//! **Exit codes.** As the original: the `int` that `main` returns, so
//! `HighsStatus` -1 (error) is 255, 0 is OK, 1 is a warning, and CLI11's
//! `ValidationError` and `ConversionError` are 105 and 104. Beyond the
//! original, the port can stop where it is not complete; it then writes one
//! line to standard error and exits with:
//!
//! - **2**: a command line outside what `cli11` ports ("not ported yet:
//!   CLI11: ..."), before anything else is printed;
//! - **3**: code of a later phase (`cxx::ub::not_ported`: presolve, IPX,
//!   MIP, QP, PDLP, threads, ...): "not ported yet: <what>", after whatever
//!   the run printed until then;
//! - **4**: the run reached behaviour that is undefined in the original (a
//!   `cxx::ub` note or an endless loop the port stops): "outside the
//!   ported domain: <what>", one line per kind, after the run's output.
//!   A panic after such a note is the same case: the port stops where the
//!   original reads or writes out of range;
//! - **101**: any other panic of the port (a bug): "internal error: ...".

mod cli11;
mod highs_runtime_options;

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use highs_rust::cxx::printf::{stdout_write, Arg};
use highs_rust::cxx::ub;
use highs_rust::highs::Highs;
use highs_rust::io::highs_io::{highs_log_user, HighsLogOptions};
use highs_rust::lp_data::hconst::{HighsLogType, HighsPresolveStatus};
use highs_rust::lp_data::highs_options::{HighsOptions, K_HIGHS_RUN_LOG_FILE};
use highs_rust::lp_data::highs_status::HighsStatus;

use cli11::{App, ParseError, CLI11_VERSION};
use highs_runtime_options::{load_options, HighsCommandLineOptions, LoadOptions};

/// `static bool written_cli_copyright_line`.
static WRITTEN_CLI_COPYRIGHT_LINE: AtomicBool = AtomicBool::new(false);

/// `cliCopyrightLine(log_options)`.
fn cli_copyright_line(log_options: &HighsLogOptions) {
    if WRITTEN_CLI_COPYRIGHT_LINE.load(Ordering::SeqCst) {
        return;
    }
    highs_log_user(
        log_options,
        HighsLogType::Info,
        "Command line parsed using CLI11 %s: Copyright (c) 2017-2025 University of Cincinnati\n",
        &[Arg::S(CLI11_VERSION.as_bytes())],
    );
    WRITTEN_CLI_COPYRIGHT_LINE.store(true, Ordering::SeqCst);
}

/// `runHighsReturn(highs, status)` (both overloads: a `HighsStatus` is
/// passed as `int(status)`).
fn run_highs_return(highs: &mut Highs, status: i32) -> i32 {
    // Possibly write out the HiGHS and CLI copyright lines
    highs.log_header();
    cli_copyright_line(&highs.get_options().log_options);
    // Close any log file explicitly
    highs.close_log_file();
    // Check that the log file has been closed: assert(log_stream ==
    // nullptr) (not checked in the release build)
    status
}

/// How `main` ends.
enum Exit {
    /// `return status` from `main`.
    Return(i32),
    /// `exit(status)` (from `loadOptions`).
    Exit(i32),
    /// A command line that `cli11` does not port.
    CliNotPorted(String),
}

/// `main(argc, argv)`.
fn run_highs_main(argv: &[String]) -> Exit {
    // Create the Highs instance.
    let mut highs = Highs::new();

    // Load user options.
    let mut cmd_options = HighsCommandLineOptions::default();
    let mut loaded_options = HighsOptions::new();

    // Set kHighsRunLogFile as the default log_file for the app so that
    // log_file has this value if it isn't set in the file
    loaded_options.log_file = K_HIGHS_RUN_LOG_FILE.to_string();
    // When loading the options file, any messages are reported using
    // the default HighsLogOptions

    // CLI::App app{""}; argv = app.ensure_utf8(argv) (nothing on Linux);
    // setupCommandLineOptions(app, cmd_options)
    let mut app = App::new();

    // app.usage(...) only shapes the help text
    match app.parse(argv, &mut cmd_options) {
        Ok(()) => {}
        Err(ParseError::NotPorted(what)) => return Exit::CliNotPorted(what),
        Err(e) => {
            // catch (const CLI::ParseError& e)
            stdout_write(e.what().as_bytes());
            stdout_write(b"\n");
            // app.exit() should be called from main.
            let code = app_exit(&e);
            return Exit::Return(run_highs_return(&mut highs, code));
        }
    }

    let loaded = {
        let options = highs.get_options();
        load_options(&app, &options.log_options, &cmd_options, &mut loaded_options)
    };
    match loaded {
        LoadOptions::Exit0 => return Exit::Exit(0),
        LoadOptions::Failed => return Exit::Return(run_highs_return(&mut highs, HighsStatus::Error as i32)),
        LoadOptions::Loaded => {}
    }

    // Open the app log file - unless output_flag is false, to avoid
    // creating an empty file. It does nothing if its name is "".
    if loaded_options.output_flag.get() {
        highs.open_log_file(&loaded_options.log_file);
    }

    // Pass the option settings to HiGHS. Only error-checking produces
    // output, but values are checked in loadOptions, so it's safe to
    // call this first so that Highs::logHeader() uses reporting
    // settings defined in any options file.
    highs.pass_options(&loaded_options);

    highs.log_header();
    // Acknowledge use of CLI for command line parsing
    cli_copyright_line(&highs.get_options().log_options);
    // Log changes from the default option settings
    highs.write_options("", true);

    // Load the model from model_file
    let read_status = highs.read_model(&cmd_options.model_file);
    if read_status == HighsStatus::Error {
        highs_log_user(&highs.get_options().log_options, HighsLogType::Info, "Error loading file\n", &[]);
        return Exit::Return(run_highs_return(&mut highs, read_status as i32));
    }

    let write_presolved_model_file = highs.get_options().write_presolved_model_file.clone();
    if !write_presolved_model_file.is_empty() {
        // Run presolve and write the presolved model to a file
        let mut status = highs.presolve();
        if status == HighsStatus::Error {
            return Exit::Return(run_highs_return(&mut highs, status as i32));
        }
        let model_presolve_status = *highs.get_model_presolve_status();
        let ok_to_write = model_presolve_status == HighsPresolveStatus::NotReduced
            || model_presolve_status == HighsPresolveStatus::Reduced
            || model_presolve_status == HighsPresolveStatus::ReducedToEmpty
            || model_presolve_status == HighsPresolveStatus::Timeout;
        if !ok_to_write {
            highs_log_user(&highs.get_options().log_options, HighsLogType::Info, "No presolved model to write to file\n", &[]);
            return Exit::Return(run_highs_return(&mut highs, status as i32));
        }
        status = highs.write_presolved_model(&write_presolved_model_file);
        return Exit::Return(run_highs_return(&mut highs, status as i32));
    }
    // Solve the model
    let run_status = highs.run();
    if run_status == HighsStatus::Error {
        return Exit::Return(run_highs_return(&mut highs, run_status as i32));
    }

    // Shut down task executor for explicit release of memory.
    // Valgrind still reachable otherwise.
    Highs::reset_thread_scheduler(true);

    Exit::Return(run_highs_return(&mut highs, run_status as i32))
}

/// `app.exit(e)` for a parse error: the message and the hint on standard
/// error (`failure_message_` is `simple`), and the error's exit code.
fn app_exit(e: &ParseError) -> i32 {
    let mut err = std::io::stderr().lock();
    let _ = write!(err, "{}\nRun with --help for more information.\n", e.what());
    let _ = err.flush();
    e.get_exit_code()
}

/// The message of the last panic (the hook keeps it instead of printing).
static PANIC_MESSAGE: Mutex<Option<String>> = Mutex::new(None);

fn finish(code: i32) -> ! {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::process::exit(code)
}

fn main() {
    let mut argv: Vec<String> = Vec::new();
    for a in std::env::args_os() {
        match a.into_string() {
            Ok(s) => argv.push(s),
            Err(_) => {
                eprintln!("not ported yet: CLI11: an argument that is not UTF-8");
                finish(2);
            }
        }
    }
    std::panic::set_hook(Box::new(|info| {
        let payload = info.payload();
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "(no message)".to_string()
        };
        let msg = match info.location() {
            Some(l) => format!("{msg}\u{0}{}:{}", l.file(), l.line()),
            None => msg,
        };
        *PANIC_MESSAGE.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
    }));
    ub::collect_outside_capture();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_highs_main(&argv)));
    let _ = std::io::stdout().flush();
    match result {
        Ok(Exit::Return(code)) | Ok(Exit::Exit(code)) => {
            let notes = ub::collected_outside_capture();
            if !notes.is_empty() {
                let mut seen: Vec<&str> = Vec::new();
                for n in notes {
                    if !seen.contains(&n) {
                        seen.push(n);
                        eprintln!("outside the ported domain: {n}");
                    }
                }
                finish(4);
            }
            finish(code)
        }
        Ok(Exit::CliNotPorted(what)) => {
            eprintln!("not ported yet: {what}");
            finish(2)
        }
        Err(_) => {
            let msg = PANIC_MESSAGE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let (text, location) = msg.split_once('\u{0}').unwrap_or((msg.as_str(), ""));
            if let Some(what) = text.strip_prefix("not yet ported: ") {
                eprintln!("not ported yet: {what}");
                finish(3)
            }
            if let Some(what) = text.strip_prefix("the original does not end: ") {
                eprintln!("outside the ported domain: the original does not end: {what}");
                finish(4)
            }
            // A note of undefined behaviour in the original, and then a panic:
            // from the note on the original's run is not defined, and the port
            // stops where the original reads or writes out of range (H52: the
            // dual LP is unscaled with the primal's scale factors). That is
            // outside the ported domain, as it is in the gate of the API.
            let notes = ub::collected_outside_capture();
            if !notes.is_empty() {
                let mut seen: Vec<&str> = Vec::new();
                for n in notes {
                    if !seen.contains(&n) {
                        seen.push(n);
                        eprintln!("outside the ported domain: {n}");
                    }
                }
                finish(4)
            }
            eprintln!("internal error: {text} at {location}");
            finish(101)
        }
    }
}
