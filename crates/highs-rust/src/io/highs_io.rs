//! Port of `highs/io/HighsIO.h` and `HighsIO.cpp`: logging and string
//! helpers.
//!
//! `HighsLogOptions` in C++ holds pointers to three option fields
//! (`output_flag`, `log_to_console`, `log_dev_level`), so changing the option
//! changes logging at once. The port shares those fields as `Rc<Cell<_>>`.
//! The log stream (`FILE*`) is a [`LogStream`]; callbacks are closures.
//!
//! Messages are formatted with the C library's `snprintf` (`cxx::printf`),
//! so log text is byte-identical. Callback messages are truncated to
//! `kIoBufferSize - 1` bytes, as the original's fixed buffer does.

use crate::cxx;
use crate::cxx::printf::{format_bytes, Arg};
use crate::lp_data::hconst::{HighsLogType, K_HIGHS_INF};
use crate::util::highs_int::HighsInt;
use std::cell::{Cell, RefCell};
use std::io::Write;
use std::rc::Rc;

pub const K_IO_BUFFER_SIZE: usize = 1024;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighsFileType {
    Minimal = 0,
    Full,
    Mps,
    Lp,
    Md,
}

/// `HighsLogTypeTag`.
pub const HIGHS_LOG_TYPE_TAG: [&str; 6] = ["", "", "", "", "WARNING: ", "ERROR:   "];

// LogDevLevel
pub const K_HIGHS_LOG_DEV_LEVEL_MIN: HighsInt = 0;
pub const K_HIGHS_LOG_DEV_LEVEL_NONE: HighsInt = 0;
pub const K_HIGHS_LOG_DEV_LEVEL_INFO: HighsInt = 1;
pub const K_HIGHS_LOG_DEV_LEVEL_DETAILED: HighsInt = 2;
pub const K_HIGHS_LOG_DEV_LEVEL_VERBOSE: HighsInt = 3;
pub const K_HIGHS_LOG_DEV_LEVEL_MAX: HighsInt = 3;

/// A `FILE*` used as log stream.
#[derive(Clone)]
pub enum LogStream {
    /// `stdout`
    Stdout,
    /// Any other stream.
    Writer(Rc<RefCell<dyn Write>>),
    /// A log file opened by `highsOpenLogFile`, which `fclose` can close
    /// while copies of the pointer are still held (see `LogFile`).
    File(Rc<RefCell<LogFile>>),
}

/// A log file as `fopen(log_file, "a")` gives it. `close` is `fclose`:
/// every copy of the stream sees it closed. Writing to a closed stream is
/// undefined in the original (the `FILE*` has been freed; for example a
/// report copy of the log options taken before the log file changed): the
/// port writes nothing and notes it.
pub struct LogFile {
    file: Option<std::fs::File>,
}

impl LogFile {
    pub fn new(file: std::fs::File) -> Self {
        LogFile { file: Some(file) }
    }
    /// `fflush` and `fclose`.
    pub fn close(&mut self) {
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
    }
    pub fn is_open(&self) -> bool {
        self.file.is_some()
    }
}

impl Write for LogFile {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        match self.file.as_mut() {
            Some(f) => f.write(b),
            None => {
                crate::cxx::ub::note("a message is written to a log stream that fclose has closed");
                Ok(b.len())
            }
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self.file.as_mut() {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}

impl LogStream {
    pub fn is_stdout(&self) -> bool {
        matches!(self, LogStream::Stdout)
    }
    pub fn write_all(&self, b: &[u8]) {
        match self {
            LogStream::Stdout => {
                // Through the capture-aware writer, so that gates see
                // console log output as the reference's stdout.
                crate::cxx::printf::stdout_write(b);
                let _ = std::io::stdout().flush();
            }
            LogStream::Writer(w) => {
                let mut w = w.borrow_mut();
                let _ = w.write_all(b);
                let _ = w.flush();
            }
            LogStream::File(w) => {
                let mut w = w.borrow_mut();
                let _ = w.write_all(b);
                let _ = w.flush();
            }
        }
    }
}

/// The data a logging callback receives (`HighsCallbackOutput` with only the
/// field that logging sets).
#[derive(Clone, Debug)]
pub struct HighsCallbackLogOutput {
    pub log_type: HighsLogType,
}

/// `void (*user_log_callback)(HighsLogType, const char*, void*)`.
pub type UserLogCallback = Rc<dyn Fn(HighsLogType, &[u8])>;
/// `HighsCallbackFunctionType` as used for logging: (callback type, message,
/// output data).
pub type UserCallback = Rc<dyn Fn(i32, &[u8], &HighsCallbackLogOutput)>;

/// `HighsLogOptions`.
#[derive(Clone, Default)]
pub struct HighsLogOptions {
    pub log_stream: Option<LogStream>,
    pub output_flag: Option<Rc<Cell<bool>>>,
    pub log_to_console: Option<Rc<Cell<bool>>>,
    pub log_dev_level: Option<Rc<Cell<HighsInt>>>,
    pub user_log_callback: Option<UserLogCallback>,
    pub user_callback: Option<UserCallback>,
    pub user_callback_active: bool,
}

impl HighsLogOptions {
    /// `clear()`.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn output_flag(&self) -> bool {
        self.output_flag.as_ref().expect("output_flag pointer").get()
    }
    pub fn log_to_console(&self) -> bool {
        self.log_to_console.as_ref().expect("log_to_console pointer").get()
    }
    pub fn log_dev_level(&self) -> HighsInt {
        self.log_dev_level.as_ref().expect("log_dev_level pointer").get()
    }
}

/// `msgbuffer` semantics: at most `kIoBufferSize - 1` bytes.
fn truncate_buffer(mut v: Vec<u8>) -> Vec<u8> {
    v.truncate(K_IO_BUFFER_SIZE - 1);
    v
}

/// `highsLogUser(log_options, type, format, ...)`.
pub fn highs_log_user(log_options: &HighsLogOptions, type_: HighsLogType, format: &str, args: &[Arg]) {
    if !log_options.output_flag() {
        return;
    }
    let log_to_file = matches!(&log_options.log_stream, Some(s) if !s.is_stdout());
    let log_to_console = log_options.log_to_console();
    let log_to_callback =
        log_options.user_log_callback.is_some() || (log_options.user_callback.is_some() && log_options.user_callback_active);
    if !log_to_file && !log_to_console && !log_to_callback {
        return;
    }
    debug_assert!(type_ != HighsLogType::Detailed);
    debug_assert!(type_ != HighsLogType::Verbose);
    let prefix = type_ == HighsLogType::Warning || type_ == HighsLogType::Error;
    let tag = HIGHS_LOG_TYPE_TAG[type_ as i32 as usize];
    let body = format_bytes(format, args);
    let mut prefixed = Vec::new();
    if prefix {
        prefixed = format_bytes("%-9s", &[Arg::S(tag.as_bytes())]);
    }
    prefixed.extend_from_slice(&body);
    if log_to_file {
        log_options.log_stream.as_ref().unwrap().write_all(&prefixed);
    }
    if log_to_console {
        LogStream::Stdout.write_all(&prefixed);
    }
    if log_to_callback {
        let msg = truncate_buffer(prefixed);
        if let Some(cb) = &log_options.user_log_callback {
            cb(type_, &msg);
        }
        if log_options.user_callback_active {
            let cb = log_options.user_callback.as_ref().expect("user_callback");
            cb(crate::lp_data::hconst::K_CALLBACK_LOGGING, &msg, &HighsCallbackLogOutput { log_type: type_ });
        }
    }
}

/// `highsLogHeader(log_options, log_githash)`: the version, git hash and
/// copyright line, then the third-party notice header. The BLAS line needs
/// the extras library, which the reference build does not have.
pub fn highs_log_header(log_options: &HighsLogOptions, log_githash: bool) {
    let githash_text = if log_githash { format!(" (git hash: {})", crate::highs::HIGHS_GITHASH) } else { String::new() };
    highs_log_user(
        log_options,
        HighsLogType::Info,
        "Running HiGHS %d.%d.%d%s: %s\n",
        &[
            Arg::I(crate::highs::HIGHS_VERSION_MAJOR as i32 as i64),
            Arg::I(crate::highs::HIGHS_VERSION_MINOR as i32 as i64),
            Arg::I(crate::highs::HIGHS_VERSION_PATCH as i32 as i64),
            Arg::S(githash_text.as_bytes()),
            Arg::S(crate::lp_data::hconst::K_HIGHS_COPYRIGHT_STATEMENT.as_bytes()),
        ],
    );
    highs_log_user(
        log_options,
        HighsLogType::Info,
        "%s\n",
        &[Arg::S(b"Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details")],
    );
    if crate::highs_external_api::HighsExternalApi::is_available(&[crate::highs_external_api::HighsExtrasFeature::Blas]) {
        crate::cxx::ub::not_ported("highsLogHeader: the BLAS provider of the extras library");
    }
}

/// `highsLogDev(log_options, type, format, ...)`.
pub fn highs_log_dev(log_options: &HighsLogOptions, type_: HighsLogType, format: &str, args: &[Arg]) {
    if !log_options.output_flag() || log_options.log_dev_level() == 0 {
        return;
    }
    let log_to_file = matches!(&log_options.log_stream, Some(s) if !s.is_stdout());
    let log_to_console = log_options.log_to_console();
    let log_to_callback =
        log_options.user_log_callback.is_some() || (log_options.user_callback.is_some() && log_options.user_callback_active);
    if !log_to_file && !log_to_console && !log_to_callback {
        return;
    }
    if type_ == HighsLogType::Detailed && log_options.log_dev_level() < K_HIGHS_LOG_DEV_LEVEL_DETAILED {
        return;
    }
    if type_ == HighsLogType::Verbose && log_options.log_dev_level() < K_HIGHS_LOG_DEV_LEVEL_VERBOSE {
        return;
    }
    let body = format_bytes(format, args);
    if log_to_file {
        log_options.log_stream.as_ref().unwrap().write_all(&body);
    }
    if log_to_console {
        LogStream::Stdout.write_all(&body);
    }
    if log_to_callback {
        let msg = truncate_buffer(body);
        if let Some(cb) = &log_options.user_log_callback {
            cb(type_, &msg);
        } else if log_options.user_callback_active {
            let cb = log_options.user_callback.as_ref().expect("user_callback");
            cb(crate::lp_data::hconst::K_CALLBACK_LOGGING, &msg, &HighsCallbackLogOutput { log_type: type_ });
        }
    }
}

/// `highsDoubleToString(val, tolerance)`: `val` with as many significant
/// digits as `tolerance` requires (at most 31 characters).
pub fn highs_double_to_string(val: f64, tolerance: f64) -> String {
    let l = if val.abs() == K_HIGHS_INF {
        1.0
    } else {
        1.0 - tolerance + cxx::libm::log10(cxx::max(tolerance, val.abs()) / tolerance)
    };
    let s = match cxx::cast::f64_to_i32(l) {
        0 => format_bytes("%c", &[Arg::C(b'0')]),
        k @ 1..=15 => format_bytes(&format!("%.{k}g"), &[Arg::F(val)]),
        _ => format_bytes("%.16g", &[Arg::F(val)]),
    };
    let mut s = s;
    s.truncate(31);
    String::from_utf8(s).expect("ASCII")
}

/// `highsGapToString(gap)`.
pub fn highs_gap_to_string(gap: f64) -> String {
    highs_double_to_string(100.0 * gap, cxx::max(cxx::min(1e-2, 1e-1 * gap), 1e-6))
}

/// `highsFprintfString(file, log_options, s)`: `None` is a null `FILE*`.
pub fn highs_fprintf_string(file: Option<&LogStream>, log_options: &HighsLogOptions, s: &[u8]) {
    match file {
        None => {}
        Some(f) if f.is_stdout() => highs_log_user(log_options, HighsLogType::Info, "%s", &[Arg::S(s)]),
        Some(f) => f.write_all(s),
    }
}

/// `getFilenameExt(filename)`: the text after the last `.`, or empty.
pub fn get_filename_ext(filename: &str) -> String {
    match filename.rfind('.') {
        Some(found) if found < filename.len() => filename[found + 1..].to_string(),
        _ => String::new(),
    }
}

/// `highsReportDevInfo(log_options, line)`.
pub fn highs_report_dev_info(log_options: Option<&HighsLogOptions>, line: &str) {
    highs_report_dev_info_bytes(log_options, line.as_bytes());
}

/// `highsReportDevInfo(log_options, line)` for a line of bytes. Without log
/// options the line goes to standard output with `printf("%s", ...)`, so
/// it ends at the first NUL.
pub fn highs_report_dev_info_bytes(log_options: Option<&HighsLogOptions>, line: &[u8]) {
    match log_options {
        Some(lo) => highs_log_dev(lo, HighsLogType::Info, "%s", &[Arg::S(line)]),
        None => crate::cxx::printf::printf("%s", &[Arg::S(line)]),
    }
}

/// `highsReportLogOptions(log_options)`.
pub fn highs_report_log_options(log_options: &HighsLogOptions) -> String {
    let mut s = String::from("\nHighs log options\n");
    if log_options.log_stream.is_none() {
        s.push_str("   log_stream = NULL\n");
    } else {
        s.push_str("   log_stream = Not NULL\n");
    }
    s.push_str(&format!("   output_flag = {}\n", highs_bool_to_string(log_options.output_flag(), 2)));
    s.push_str(&format!("   log_to_console = {}\n", highs_bool_to_string(log_options.log_to_console(), 2)));
    s.push_str(&format!("   log_dev_level = {}\n\n", log_options.log_dev_level()));
    s
}

/// `highsPrintStringAsHeading(text)` as text.
pub fn highs_print_string_as_heading(text: &str) -> String {
    let bar = "=".repeat(text.len() + 2);
    format!("\n{bar}\n {text}\n{bar}\n")
}

/// `highsFormatToString(format, ...)`: at most `kIoBufferSize - 1` bytes, cut
/// at the first NUL as `std::string(msgbuffer.data())` does.
pub fn highs_format_to_string(format: &str, args: &[Arg]) -> Vec<u8> {
    let mut v = truncate_buffer(format_bytes(format, args));
    if let Some(p) = v.iter().position(|&b| b == 0) {
        v.truncate(p);
    }
    v
}

/// `highsBoolToString(b, field_width)`.
pub fn highs_bool_to_string(b: bool, field_width: HighsInt) -> &'static str {
    let abs_field_width = field_width.abs();
    if abs_field_width <= 1 {
        return if b { "T" } else { "F" };
    }
    if abs_field_width <= 2 {
        return if b { "true" } else { "false" };
    }
    if field_width < 0 {
        return if b { "true " } else { "false" };
    }
    if b {
        " true"
    } else {
        "false"
    }
}

/// `highsIntToPlural(i, y)`.
pub fn highs_int_to_plural(i: HighsInt, y: bool) -> &'static str {
    if y {
        return if i == 1 { "y" } else { "ies" };
    }
    if i == 1 {
        ""
    } else {
        "s"
    }
}

/// `highsIntToBe(i)`.
pub fn highs_int_to_be(i: HighsInt) -> &'static str {
    if i == 1 {
        "is"
    } else {
        "are"
    }
}

/// `highsTimeToString(time)` as the release (`NDEBUG`) build compiles it:
/// `std::to_string(static_cast<int>(time))`.
pub fn highs_time_to_string(time: f64) -> String {
    cxx::cast::f64_to_i32(time).to_string()
}

/// `highsTimeSecondToString(time)`.
pub fn highs_time_second_to_string(time: f64) -> String {
    highs_time_to_string(time) + "s"
}

/// `highsInsertMdEscapes(from)`: backslash before every underscore.
pub fn highs_insert_md_escapes(from: &[u8]) -> Vec<u8> {
    let mut to = Vec::with_capacity(from.len());
    for &c in from {
        if c == b'_' {
            to.push(b'\\');
        }
        to.push(c);
    }
    to
}

/// `highsInsertMdId(from)`: underscores become hyphens.
pub fn highs_insert_md_id(from: &[u8]) -> Vec<u8> {
    from.iter().map(|&c| if c == b'_' { b'-' } else { c }).collect()
}
