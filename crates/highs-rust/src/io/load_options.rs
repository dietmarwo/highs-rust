//! Port of `highs/io/LoadOptions.{h,cpp}`: options read from a file of
//! `name = value` lines.
//!
//! The file is read as `std::getline` on an `std::ifstream` reads it: line
//! by line, while the stream is good, so a file that ends with a newline
//! gives one more (empty) line. A file that opens but cannot be read (a
//! directory) reads as empty, as the original's stream does.

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_options::{set_local_option_value_string, HighsOptions, OptionStatus};
use crate::util::highs_int::HIGHSINT_FORMAT;
use crate::util::stringutil;
use std::io::Read;

/// `HighsLoadOptionsStatus`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighsLoadOptionsStatus {
    Error = -1,
    Ok = 0,
    Empty = 1,
}

/// The bytes up to the first NUL (`c_str()`).
fn c_str(b: &[u8]) -> &[u8] {
    &b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]
}

/// `loadOptionsFromFile(report_log_options, options, filename)`.
pub fn load_options_from_file(report_log_options: &HighsLogOptions, options: &mut HighsOptions, filename: &str) -> HighsLoadOptionsStatus {
    if filename.is_empty() {
        return HighsLoadOptionsStatus::Empty;
    }
    // loadOptionsFromFile needs its own non-chars string, since the default
    // of stringutil excludes the quotes that can appear in an MPS name
    let non_chars: &[u8] = b"\t\n\x0b\x0c\r\"' ";
    let mut file = match std::fs::File::open(filename) {
        Ok(f) => f,
        Err(_) => {
            highs_log_user(report_log_options, HighsLogType::Error, "Options file not found\n", &[]);
            return HighsLoadOptionsStatus::Error;
        }
    };
    let mut content = Vec::new();
    // A read error (a directory) ends the stream: what was read is used.
    let _ = file.read_to_end(&mut content);
    let mut line_count: i64 = 0;
    let mut pos = 0usize;
    let mut good = true;
    while good {
        // getline(file, line)
        let line: Vec<u8> = if pos >= content.len() {
            good = false;
            Vec::new()
        } else {
            match content[pos..].iter().position(|&c| c == b'\n') {
                Some(k) => {
                    let l = content[pos..pos + k].to_vec();
                    pos += k + 1;
                    l
                }
                None => {
                    let l = content[pos..].to_vec();
                    pos = content.len();
                    good = false;
                    l
                }
            }
        };
        line_count += 1;
        let non_space = line.iter().position(|&c| c != b' ');
        if line.is_empty() || line[0] == b'#' || non_space.is_none() {
            continue;
        }
        let equals = line.iter().position(|&c| c == b'=');
        let equals = match equals {
            Some(e) if e + 1 < line.len() => e,
            _ => {
                highs_log_user(
                    report_log_options,
                    HighsLogType::Error,
                    &format!("Error on line %{HIGHSINT_FORMAT} (\"%s\") of options file\n"),
                    &[Arg::I(line_count), Arg::S(c_str(&line))],
                );
                return HighsLoadOptionsStatus::Error;
            }
        };
        let mut option = line[..equals].to_vec();
        let mut value = line[equals + 1..].to_vec();
        stringutil::trim(&mut option, non_chars);
        stringutil::trim(&mut value, non_chars);
        let option_s = String::from_utf8_lossy(&option).into_owned();
        let value_s = String::from_utf8_lossy(&value).into_owned();
        let o = &mut *options;
        if set_local_option_value_string(report_log_options, &option_s, &mut o.log_options, &mut o.s, &value_s) != OptionStatus::Ok {
            highs_log_user(
                report_log_options,
                HighsLogType::Error,
                "Cannot read value \"%s\" for option \"%s\"\n",
                &[Arg::S(c_str(&value)), Arg::S(c_str(&option))],
            );
            return HighsLoadOptionsStatus::Error;
        }
    }
    HighsLoadOptionsStatus::Ok
}
