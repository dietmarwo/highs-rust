//! Port of the return codes of `highs/io/Filereader.h`. The dispatch
//! (`Filereader::getFilereader`) and `interpretFilereaderRetcode` are ported
//! with the LP reader (see the log, "Remaining").

/// `FilereaderRetcode`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilereaderRetcode {
    Ok = 0,
    Warning = 1,
    FileNotFound = 2,
    ParserError = 3,
    NotImplemented = 4,
    Timeout,
}

use crate::cxx::printf::Arg;
use crate::io::highs_io::{get_filename_ext, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;

/// `Filereader`: the reader/writer that `getFilereader` hands out.
pub enum Filereader {
    Mps,
    Lp(crate::io::filereader_lp::FilereaderLp),
}

impl Filereader {
    /// `getFilereader(log_options, filename)`: by extension, ignoring a
    /// trailing `.gz` when built with zlib. `None` is the original's NULL.
    pub fn get_filereader(log_options: &HighsLogOptions, filename: &[u8]) -> Option<Filereader> {
        let name = String::from_utf8_lossy(filename).into_owned();
        let mut extension = get_filename_ext(&name).into_bytes();
        if extension == b"gz" {
            if cfg!(feature = "zlib") {
                let stem = &filename[..filename.len() - 3];
                extension = get_filename_ext(&String::from_utf8_lossy(stem)).into_bytes();
            } else {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "HiGHS build without zlib support. Cannot read .gz file.\n",
                    &[Arg::S(filename)],
                );
            }
        }
        extension.make_ascii_lowercase();
        if extension == b"mps" {
            Some(Filereader::Mps)
        } else if extension == b"lp" {
            Some(Filereader::Lp(crate::io::filereader_lp::FilereaderLp::new()))
        } else {
            None
        }
    }

    /// `readModelFromFile(options, filename, model)`.
    pub fn read_model_from_file(&mut self, options: &HighsOptions, filename: &[u8], model: &mut HighsModel) -> FilereaderRetcode {
        match self {
            Filereader::Mps => crate::io::filereader_mps::read_model_from_file(options, filename, model),
            Filereader::Lp(_) => crate::io::filereader_lp::read_model_from_file(options, filename, model),
        }
    }

    /// `writeModelToFile(options, filename, model)`.
    pub fn write_model_to_file(&mut self, options: &HighsOptions, filename: &[u8], model: &HighsModel) -> HighsStatus {
        match self {
            Filereader::Mps => {
                debug_assert!(model.lp_.a_matrix_.is_colwise());
                crate::io::hmpsio::write_model_as_mps(options, filename, model, options.mps_parser_type_free)
            }
            Filereader::Lp(w) => w.write_model_to_file(options, filename, model),
        }
    }
}

/// `interpretFilereaderRetcode(log_options, filename, code)`.
pub fn interpret_filereader_retcode(log_options: &HighsLogOptions, filename: &[u8], code: FilereaderRetcode) {
    let (fmt, args): (&str, Vec<Arg>) = match code {
        FilereaderRetcode::Ok | FilereaderRetcode::Warning => return,
        FilereaderRetcode::FileNotFound => ("File %s not found\n", vec![Arg::S(filename)]),
        FilereaderRetcode::ParserError => ("Parser error reading %s\n", vec![Arg::S(filename)]),
        FilereaderRetcode::NotImplemented => ("Parser not implemented for %s", vec![Arg::S(filename)]),
        FilereaderRetcode::Timeout => ("Parser reached timeout\n", vec![Arg::S(filename)]),
    };
    highs_log_user(log_options, HighsLogType::Error, fmt, &args);
}

/// `extractModelName(filename)`.
pub fn extract_model_name(filename: &[u8]) -> Vec<u8> {
    let mut name = filename.to_vec();
    if let Some(found) = name.iter().rposition(|&c| c == b'/' || c == b'\\') {
        name = name[found + 1..].to_vec();
    }
    let mut found = match name.iter().rposition(|&c| c == b'.') {
        Some(f) => f,
        None => return name,
    };
    if &name[found + 1..] == b"gz" {
        name.truncate(found);
        found = match name.iter().rposition(|&c| c == b'.') {
            Some(f) => f,
            None => return name,
        };
    }
    name.truncate(found);
    name
}
