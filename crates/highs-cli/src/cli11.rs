//! The command line of the `highs` program: a small parser for the forms
//! that stage 8f supports, in place of CLI11 2.5.0 (`extern/cli11`), whose
//! behaviour is ported in full in Phase 15.
//!
//! `setupCommandLineOptions` (app/HighsRuntimeOptions.h) defines, in this
//! order: `--model_file` (also the one positional argument), `--options_file`,
//! `--read_solution_file`, `--read_basis_file` (these four checked with
//! `CLI::ExistingFile`), `--write_model_file`, `--solution_file`,
//! `--write_basis_file`, `--presolve`, `--solver`, `--parallel`, `--threads`
//! (`int`), `--run_crossover`, `--time_limit` (`double`), `--random_seed`
//! (`int`), `--ranging`, the flags `--version,-v` and `--notice`, and the help
//! flag `-h,--help`.
//!
//! **Ported here** (what CLI11 does for these, read from CLI11.hpp):
//!
//! - `--name value` and `--name=value` for each option, a value that begins
//!   with `-` and a digit (CLI11 classifies it as a value, `App::_recognize`),
//!   the positional model file, `--version`, `-v` and `--notice`;
//! - after the arguments are taken, `App::_process_callbacks` in the order
//!   of definition: the `ExistingFile` check (`stat`: "File does not exist: "
//!   or "File is actually a directory: ", a `ValidationError` named
//!   `--<option>`, exit code 105) and the conversion of the `int` and
//!   `double` values (`integral_conversion`, `lexical_cast` with `strtold`:
//!   "Could not convert: --<option> = <value>", a `ConversionError`, exit
//!   code 104), for the values whose result this module can decide exactly
//!   (see `int_value` and `double_value`);
//! - `App::exit`: the message and "Run with --help for more information." on
//!   standard error.
//!
//! **Not ported** (an explicit `NotPorted` error: the program says so on
//! standard error and exits with code 2, see `main.rs`): `-h`/`--help` (the
//! help text), unknown options and other short options (CLI11's
//! `ExtrasError`), a missing value or a value that CLI11 would take for an
//! option (`ArgumentMismatch`), an option or flag given twice and a second
//! model file (`ArgumentMismatch`, `ExtrasError`), an empty value, `--`,
//! `--name=value` for a flag, and the `int`/`double` values outside the
//! grammar below (octal, hexadecimal and binary prefixes, digit separators,
//! white space, `nan`, decimals that `strtold` followed by a cast to `double`
//! might round differently from one correct rounding).

use highs_rust::lp_data::highs_options::{
    K_MODEL_FILE_STRING, K_OPTIONS_FILE_STRING, K_PARALLEL_STRING, K_PRESOLVE_STRING, K_RANDOM_SEED_STRING, K_RANGING_STRING,
    K_READ_BASIS_FILE_STRING, K_READ_SOLUTION_FILE_STRING, K_RUN_CROSSOVER_STRING, K_SOLVER_STRING, K_THREADS_STRING,
    K_TIME_LIMIT_STRING, K_WRITE_BASIS_FILE_STRING, K_WRITE_MODEL_FILE_STRING, K_WRITE_SOLUTION_FILE_STRING,
};

use crate::highs_runtime_options::HighsCommandLineOptions;

/// `CLI11_VERSION`.
pub const CLI11_VERSION: &str = "2.5.0";

/// What the value of an option is converted to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `std::string` checked with `CLI::ExistingFile`.
    ExistingFile,
    /// `std::string`.
    Text,
    /// `int`.
    Int,
    /// `double`.
    Double,
}

/// The options with a value, in the order `setupCommandLineOptions` adds
/// them (CLI11 runs their callbacks in this order).
const OPTIONS: [(&str, Kind); 15] = [
    (K_MODEL_FILE_STRING, Kind::ExistingFile),
    (K_OPTIONS_FILE_STRING, Kind::ExistingFile),
    (K_READ_SOLUTION_FILE_STRING, Kind::ExistingFile),
    (K_READ_BASIS_FILE_STRING, Kind::ExistingFile),
    (K_WRITE_MODEL_FILE_STRING, Kind::Text),
    (K_WRITE_SOLUTION_FILE_STRING, Kind::Text),
    (K_WRITE_BASIS_FILE_STRING, Kind::Text),
    (K_PRESOLVE_STRING, Kind::Text),
    (K_SOLVER_STRING, Kind::Text),
    (K_PARALLEL_STRING, Kind::Text),
    (K_THREADS_STRING, Kind::Int),
    (K_RUN_CROSSOVER_STRING, Kind::Text),
    (K_TIME_LIMIT_STRING, Kind::Double),
    (K_RANDOM_SEED_STRING, Kind::Int),
    (K_RANGING_STRING, Kind::Text),
];

/// The index of `--model_file` in `OPTIONS`.
const MODEL_FILE: usize = 0;

/// A parse error, as the `catch` clauses of `main` see it.
#[derive(Debug)]
pub enum ParseError {
    /// `CLI::ValidationError` (exit code 105): `what()`.
    Validation(String),
    /// `CLI::ConversionError` (exit code 104): `what()`.
    Conversion(String),
    /// A command line outside what this module ports.
    NotPorted(String),
}

impl ParseError {
    /// `what()`.
    pub fn what(&self) -> &str {
        match self {
            ParseError::Validation(w) | ParseError::Conversion(w) | ParseError::NotPorted(w) => w,
        }
    }
    /// `get_exit_code()`.
    pub fn get_exit_code(&self) -> i32 {
        match self {
            ParseError::Validation(_) => 105,
            ParseError::Conversion(_) => 104,
            ParseError::NotPorted(_) => 2,
        }
    }
}

fn not_ported(what: &str) -> ParseError {
    ParseError::NotPorted(format!("CLI11: {what}"))
}

/// `CLI::App` with the options of `setupCommandLineOptions`.
#[derive(Default)]
pub struct App {
    /// The value given for each option of `OPTIONS`.
    results: [Option<String>; 15],
    version: bool,
    notice: bool,
}

impl App {
    pub fn new() -> Self {
        Self::default()
    }

    /// `app.count("--" + name)`: how often the option was given.
    pub fn count(&self, long_name: &str) -> usize {
        let name = long_name.strip_prefix("--").unwrap_or(long_name);
        match OPTIONS.iter().position(|(n, _)| *n == name) {
            Some(k) => usize::from(self.results[k].is_some()),
            None => match name {
                "version" => usize::from(self.version),
                "notice" => usize::from(self.notice),
                _ => 0,
            },
        }
    }

    /// `app.parse(argc, argv)`: takes the arguments, then runs the
    /// callbacks that store, check and convert the values into `cmd`.
    pub fn parse(&mut self, args: &[String], cmd: &mut HighsCommandLineOptions) -> Result<(), ParseError> {
        self.take_arguments(args)?;
        self.process_callbacks(cmd)
    }

    /// The argument loop of `App::_parse`, for the supported forms.
    fn take_arguments(&mut self, args: &[String]) -> Result<(), ParseError> {
        let mut i = 1;
        while i < args.len() {
            let a = args[i].as_str();
            i += 1;
            if a == "--" {
                return Err(not_ported("the positional marker \"--\""));
            }
            if let Some(rest) = a.strip_prefix("--") {
                let (name, inline_value) = match rest.find('=') {
                    Some(k) => (&rest[..k], Some(&rest[k + 1..])),
                    None => (rest, None),
                };
                match name {
                    "help" => return Err(not_ported("--help (the help text)")),
                    "version" | "notice" => {
                        if inline_value.is_some() {
                            return Err(not_ported("a value given to a flag"));
                        }
                        self.set_flag(name)?;
                        continue;
                    }
                    _ => {}
                }
                let Some(k) = OPTIONS.iter().position(|(n, _)| *n == name) else {
                    return Err(not_ported(&format!("the unknown option \"{a}\" (ExtrasError)")));
                };
                let value = match inline_value {
                    Some(v) => v.to_string(),
                    None => {
                        let Some(v) = args.get(i) else {
                            return Err(not_ported(&format!("a missing value for --{name} (ArgumentMismatch)")));
                        };
                        if is_option_like(v) {
                            return Err(not_ported(&format!(
                                "the value \"{v}\" of --{name}, which CLI11 would take for an option (ArgumentMismatch)"
                            )));
                        }
                        i += 1;
                        v.clone()
                    }
                };
                if value.is_empty() {
                    return Err(not_ported(&format!("an empty value for --{name}")));
                }
                if self.results[k].is_some() {
                    return Err(not_ported(&format!(
                        "--{name} given more than once, or with a positional model file (ArgumentMismatch, ExtrasError)"
                    )));
                }
                self.results[k] = Some(value);
            } else if is_option_like(a) {
                match a {
                    "-v" => self.set_flag("version")?,
                    "-h" => return Err(not_ported("-h (the help text)")),
                    _ => return Err(not_ported(&format!("the short option \"{a}\" (ExtrasError)"))),
                }
            } else {
                // The positional model file
                if a.is_empty() {
                    return Err(not_ported("an empty positional argument"));
                }
                if self.results[MODEL_FILE].is_some() {
                    return Err(not_ported("a second model file (ExtrasError, ArgumentMismatch)"));
                }
                self.results[MODEL_FILE] = Some(a.to_string());
            }
        }
        Ok(())
    }

    fn set_flag(&mut self, name: &str) -> Result<(), ParseError> {
        let flag = if name == "version" { &mut self.version } else { &mut self.notice };
        if *flag {
            return Err(not_ported(&format!("the flag --{name} given more than once")));
        }
        *flag = true;
        Ok(())
    }

    /// `App::_process_callbacks`: each option's callback in the order of
    /// definition; `Option::run_callback` validates the value, then the
    /// callback converts it into the target.
    fn process_callbacks(&self, cmd: &mut HighsCommandLineOptions) -> Result<(), ParseError> {
        for (k, (name, kind)) in OPTIONS.iter().enumerate() {
            let Some(value) = self.results[k].as_deref() else { continue };
            let get_name = format!("--{name}");
            match kind {
                Kind::ExistingFile => {
                    // ExistingFileValidator: check_path(filename) with stat
                    match std::fs::metadata(value) {
                        Err(_) => return Err(ParseError::Validation(format!("{get_name}: File does not exist: {value}"))),
                        Ok(m) if m.is_dir() => {
                            return Err(ParseError::Validation(format!("{get_name}: File is actually a directory: {value}")))
                        }
                        Ok(_) => {}
                    }
                    store_text(cmd, name, value);
                }
                Kind::Text => store_text(cmd, name, value),
                Kind::Int => match int_value(value)? {
                    Some(v) => {
                        if *name == K_THREADS_STRING {
                            cmd.cmd_threads = v;
                        } else {
                            cmd.cmd_random_seed = v;
                        }
                    }
                    None => return Err(ParseError::Conversion(format!("Could not convert: {get_name} = {value}"))),
                },
                Kind::Double => match double_value(value)? {
                    Some(v) => cmd.cmd_time_limit = v,
                    None => return Err(ParseError::Conversion(format!("Could not convert: {get_name} = {value}"))),
                },
            }
        }
        cmd.cmd_version = self.version;
        cmd.cmd_notice = self.notice;
        Ok(())
    }
}

/// Whether CLI11 classifies an argument as an option (`App::_recognize`):
/// `--...`, or `-` and a character that is not a digit (`-1` is a value:
/// there is no option named `-1`). `-` alone is a value.
fn is_option_like(a: &str) -> bool {
    let b = a.as_bytes();
    b.len() > 1 && b[0] == b'-' && !b[1].is_ascii_digit()
}

fn store_text(cmd: &mut HighsCommandLineOptions, name: &str, value: &str) {
    let v = value.to_string();
    match name {
        n if n == K_MODEL_FILE_STRING => cmd.model_file = v,
        n if n == K_OPTIONS_FILE_STRING => cmd.options_file = v,
        n if n == K_READ_SOLUTION_FILE_STRING => cmd.cmd_read_solution_file = v,
        n if n == K_READ_BASIS_FILE_STRING => cmd.cmd_read_basis_file = v,
        n if n == K_WRITE_MODEL_FILE_STRING => cmd.cmd_write_model_file = v,
        n if n == K_WRITE_SOLUTION_FILE_STRING => cmd.cmd_write_solution_file = v,
        n if n == K_WRITE_BASIS_FILE_STRING => cmd.cmd_write_basis_file = v,
        n if n == K_PRESOLVE_STRING => cmd.cmd_presolve = v,
        n if n == K_SOLVER_STRING => cmd.cmd_solver = v,
        n if n == K_PARALLEL_STRING => cmd.cmd_parallel = v,
        n if n == K_RUN_CROSSOVER_STRING => cmd.cmd_crossover = v,
        n if n == K_RANGING_STRING => cmd.cmd_ranging = v,
        _ => unreachable!("not a text option: {name}"),
    }
}

/// `integral_conversion<int>` (signed): `strtoll(input, &end, 0)` must take
/// the whole string and the value must fit in an `int`; else "true" is 1;
/// else the digit separators, trailing white space and the `0o`/`0b`
/// prefixes are tried. `Ok(Some(v))`: converted; `Ok(None)`: the conversion
/// fails. Decided here:
///
/// - `[+-]?(0|[1-9][0-9]*)`: `strtoll` takes it all in base 10; the value
///   converts if it fits in an `int`, else (`ERANGE` or a cast that changes
///   it) nothing else applies and the conversion fails;
/// - `true`: 1;
/// - a nonempty string without white space, `_` or `'` that does not start
///   with `[+-]?0` (no octal, hexadecimal, `0o` or `0b` form) and is not of
///   the first form: `strtoll` stops early and nothing else applies, so the
///   conversion fails.
///
/// Anything else is not ported.
fn int_value(s: &str) -> Result<Option<i32>, ParseError> {
    let b = s.as_bytes();
    let digits = match b.first() {
        Some(b'+') | Some(b'-') => &b[1..],
        _ => b,
    };
    let decimal = !digits.is_empty() && digits.iter().all(|c| c.is_ascii_digit()) && (digits[0] != b'0' || digits.len() == 1);
    if decimal {
        // At most 19 digits fit; more is ERANGE (or does not fit an int)
        if digits.len() > 18 {
            return Ok(None);
        }
        let mut v: i64 = 0;
        for &c in digits {
            v = v * 10 + i64::from(c - b'0');
        }
        if b[0] == b'-' {
            v = -v;
        }
        return Ok(i32::try_from(v).ok());
    }
    if s == "true" {
        return Ok(Some(1));
    }
    let starts_with_zero = digits.first() == Some(&b'0');
    if !b.is_empty() && !starts_with_zero && !b.iter().any(|&c| c.is_ascii_whitespace() || c == 0x0b || c == b'_' || c == b'\'') {
        return Ok(None);
    }
    Err(not_ported(&format!("the integer value \"{s}\" (octal, hexadecimal or binary forms, separators, white space)")))
}

/// `lexical_cast<double>`: `strtold` must take the whole string (or leave
/// only white space), else the digit separators are removed and it is tried
/// again; the `long double` is cast to `double`. Decided here:
///
/// - `[+-]?(inf|infinity)` in any case: plus or minus infinity;
/// - `[+-]?(D+.?D*|.D+)([eE][+-]?D+)?` whose value is a `double` exactly:
///   then rounding to `long double` and then to `double` gives that
///   `double`, as one correct rounding does (the port parses with Rust's
///   correctly rounded parser and checks that the decimal value is exact);
/// - a nonempty string without white space, `_` or `'`, without digits and
///   not starting with `[+-]?(inf|nan)`: `strtold` takes nothing and the
///   conversion fails.
///
/// Anything else (a decimal that is not a `double`, which `strtold` could
/// round twice; hexadecimal floats; `nan`) is not ported.
fn double_value(s: &str) -> Result<Option<f64>, ParseError> {
    let b = s.as_bytes();
    let (negative, body) = match b.first() {
        Some(b'+') => (false, &b[1..]),
        Some(b'-') => (true, &b[1..]),
        _ => (false, b),
    };
    let lower = String::from_utf8_lossy(body).to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" {
        return Ok(Some(if negative { f64::NEG_INFINITY } else { f64::INFINITY }));
    }
    if let Some((digits, exp10)) = decimal_parts(body) {
        let v: f64 = s.parse().map_err(|_| not_ported(&format!("the value \"{s}\"")))?;
        if is_exact(v, &digits, exp10) {
            return Ok(Some(v));
        }
        return Err(not_ported(&format!(
            "the double value \"{s}\", which is not a double exactly (strtold rounds it to long double first)"
        )));
    }
    let has_digit = b.iter().any(|c| c.is_ascii_digit());
    let special = lower.starts_with("inf") || lower.starts_with("nan");
    if !b.is_empty() && !has_digit && !special && !b.iter().any(|&c| c.is_ascii_whitespace() || c == 0x0b || c == b'_' || c == b'\'') {
        return Ok(None);
    }
    Err(not_ported(&format!("the double value \"{s}\" (hexadecimal, nan, separators, white space or trailing text)")))
}

/// The significant digits (no leading or trailing zeros; empty for zero)
/// and the power of ten of a decimal `D+.?D*|.D+` with an optional exponent;
/// `None` if `body` is not of that form.
fn decimal_parts(body: &[u8]) -> Option<(Vec<u8>, i64)> {
    let mut i = 0;
    let mut int_part = Vec::new();
    while i < body.len() && body[i].is_ascii_digit() {
        int_part.push(body[i]);
        i += 1;
    }
    let mut frac_part = Vec::new();
    if i < body.len() && body[i] == b'.' {
        i += 1;
        while i < body.len() && body[i].is_ascii_digit() {
            frac_part.push(body[i]);
            i += 1;
        }
    }
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    let mut exp: i64 = 0;
    if i < body.len() && (body[i] == b'e' || body[i] == b'E') {
        i += 1;
        let mut neg = false;
        if i < body.len() && (body[i] == b'+' || body[i] == b'-') {
            neg = body[i] == b'-';
            i += 1;
        }
        let start = i;
        while i < body.len() && body[i].is_ascii_digit() {
            if exp < 1_000_000 {
                exp = exp * 10 + i64::from(body[i] - b'0');
            }
            i += 1;
        }
        if i == start {
            return None;
        }
        if neg {
            exp = -exp;
        }
    }
    if i != body.len() {
        return None;
    }
    let mut digits = int_part;
    let frac_len = frac_part.len() as i64;
    digits.extend_from_slice(&frac_part);
    Some(normalise(digits, exp - frac_len))
}

/// Strips leading and trailing zeros, adjusting the power of ten.
fn normalise(mut digits: Vec<u8>, mut exp10: i64) -> (Vec<u8>, i64) {
    let lead = digits.iter().take_while(|&&c| c == b'0').count();
    digits.drain(..lead);
    while digits.last() == Some(&b'0') {
        digits.pop();
        exp10 += 1;
    }
    if digits.is_empty() {
        exp10 = 0;
    }
    (digits, exp10)
}

/// Whether the finite decimal `digits * 10^exp10` is exactly `v`.
fn is_exact(v: f64, digits: &[u8], exp10: i64) -> bool {
    if !v.is_finite() {
        return false;
    }
    if v == 0.0 {
        return digits.is_empty();
    }
    // Rust prints the exact decimal value of a double with enough digits
    // (at most 767 significant digits are needed)
    let text = format!("{:.800e}", v.abs());
    let (mantissa, exponent) = text.split_once('e').expect("exponent");
    let e: i64 = exponent.parse().expect("exponent");
    let m: Vec<u8> = mantissa.bytes().filter(|c| c.is_ascii_digit()).collect();
    let frac_len = m.len() as i64 - 1;
    let (vd, ve) = normalise(m, e - frac_len);
    vd == digits && ve == exp10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ints() {
        assert_eq!(int_value("12").unwrap(), Some(12));
        assert_eq!(int_value("-5").unwrap(), Some(-5));
        assert_eq!(int_value("+0").unwrap(), Some(0));
        assert_eq!(int_value("2147483647").unwrap(), Some(i32::MAX));
        assert_eq!(int_value("2147483648").unwrap(), None);
        assert_eq!(int_value("99999999999999999999999").unwrap(), None);
        assert_eq!(int_value("true").unwrap(), Some(1));
        assert_eq!(int_value("x").unwrap(), None);
        assert_eq!(int_value("1.5").unwrap(), None);
        assert!(int_value("010").is_err());
        assert!(int_value("0x10").is_err());
        assert!(int_value("1_0").is_err());
    }

    #[test]
    fn doubles() {
        assert_eq!(double_value("0").unwrap(), Some(0.0));
        assert_eq!(double_value("2.5").unwrap(), Some(2.5));
        assert_eq!(double_value("1e3").unwrap(), Some(1000.0));
        assert_eq!(double_value("-Inf").unwrap(), Some(f64::NEG_INFINITY));
        assert_eq!(double_value("abc").unwrap(), None);
        assert!(double_value("0.1").is_err());
        assert!(double_value("1e-300").is_err());
        assert!(double_value("nan").is_err());
        assert!(double_value("0x1p3").is_err());
        assert_eq!(double_value("0.000").unwrap(), Some(0.0));
        assert_eq!(double_value("-0").unwrap().map(|v| v.to_bits()), Some((-0.0f64).to_bits()));
    }
}
