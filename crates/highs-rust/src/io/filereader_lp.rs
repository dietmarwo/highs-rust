//! Port of `highs/io/FilereaderLp.{h,cpp}`: reading through `readLpFile`,
//! and the LP writer.
//!
//! Hazard H25: `linelength` has no initialiser in the original. HiGHS
//! creates its writers with `new FilereaderLp()` (value-initialisation,
//! so 0); a writer default-initialised on the stack would start from an
//! indeterminate value. The port starts from 0.

use crate::cxx::printf::{format_bytes, Arg};
use crate::io::filereader::FilereaderRetcode;
use crate::io::highs_io::highs_log_user;
use crate::io::lp_reader::read_lp_file;
use crate::lp_data::hconst::{HighsLogType, HighsVarType, ObjSense, K_HIGHS_INF};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

pub const BUFFERSIZE: usize = 561;
pub const LP_MAX_LINE_LENGTH: HighsInt = 560;
pub const LP_MAX_NAME_LENGTH: HighsInt = 255;
pub const LP_COMMENT_FILESTART: &[u8] = b"File written by HiGHS .lp file handler";

/// `FilereaderLp::readModelFromFile(options, filename, model)`.
pub fn read_model_from_file(options: &HighsOptions, filename: &[u8], model: &mut HighsModel) -> FilereaderRetcode {
    read_lp_file(&options.log_options, filename, model)
}

/// The writer state of a `FilereaderLp`.
pub struct FilereaderLp {
    linelength: HighsInt,
    out: Vec<u8>,
}

impl Default for FilereaderLp {
    fn default() -> Self {
        Self::new()
    }
}

impl FilereaderLp {
    /// `new FilereaderLp()`: value-initialised, so `linelength` is 0.
    pub fn new() -> Self {
        FilereaderLp { linelength: 0, out: Vec::new() }
    }

    /// `writeToFile(file, format, ...)`: `vsnprintf` into a 561-byte
    /// buffer (so at most 560 bytes are printed), while the line-length
    /// test uses the full length that `vsnprintf` returns.
    fn write_to_file(&mut self, format: &str, args: &[Arg]) {
        let mut text = format_bytes(format, args);
        let tokenlength = text.len() as HighsInt;
        text.truncate(BUFFERSIZE - 1);
        let printed = match text.iter().position(|&c| c == 0) {
            Some(p) => &text[..p],
            None => &text[..],
        };
        if self.linelength + tokenlength >= LP_MAX_LINE_LENGTH {
            self.out.push(b'\n');
            self.out.extend_from_slice(printed);
            self.linelength = tokenlength;
        } else {
            self.out.extend_from_slice(printed);
            self.linelength += tokenlength;
        }
    }

    fn write_to_file_line_end(&mut self) {
        self.out.push(b'\n');
        self.linelength = 0;
    }

    fn write_to_file_value(&mut self, value: f64, force_plus: bool) {
        if force_plus {
            self.write_to_file(" %+.17g", &[Arg::F(value)]);
        } else {
            self.write_to_file(" %.17g", &[Arg::F(value)]);
        }
    }

    fn write_to_file_var(&mut self, var_name: &[u8]) {
        self.write_to_file(" %s", &[Arg::S(var_name)]);
    }

    fn write_to_file_matrix_row(&mut self, i_row: usize, ar_matrix: &HighsSparseMatrix, col_names: &[Vec<u8>]) {
        debug_assert!(ar_matrix.is_rowwise());
        for i_el in ar_matrix.start_[i_row] as usize..ar_matrix.start_[i_row + 1] as usize {
            let i_col = ar_matrix.index_[i_el] as usize;
            let coef = ar_matrix.value_[i_el];
            self.write_to_file_value(coef, true);
            self.write_to_file_var(&col_names[i_col]);
        }
    }

    /// `FilereaderLp::writeModelToFile(options, filename, model)`.
    pub fn write_model_to_file(&mut self, options: &HighsOptions, filename: &[u8], model: &HighsModel) -> HighsStatus {
        let lp = &model.lp_;
        // `assert(ok_names)` is input-reachable (R10).
        if !lp.ok_names() {
            return HighsStatus::Error;
        }
        let ar_matrix = lp.a_matrix_.get_rowwise();
        use std::os::unix::ffi::OsStrExt;
        let len = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
        let mut file = match std::fs::File::create(std::ffi::OsStr::from_bytes(&filename[..len])) {
            Ok(f) => f,
            Err(_) => {
                highs_log_user(&options.log_options, HighsLogType::Error, "Cannot open file %s\n", &[Arg::S(filename)]);
                return HighsStatus::Error;
            }
        };
        self.out.clear();
        self.write_to_file("\\ %s", &[Arg::S(LP_COMMENT_FILESTART)]);
        self.write_to_file_line_end();
        self.write_to_file("%s", &[Arg::S(if lp.sense_ == ObjSense::Minimize { b"min" } else { b"max" })]);
        self.write_to_file_line_end();
        self.write_to_file(" obj:", &[]);
        for i_col in 0..lp.num_col_.max(0) as usize {
            let coef = lp.col_cost_[i_col];
            if coef != 0.0 {
                self.write_to_file_value(coef, true);
                self.write_to_file_var(&lp.col_names_[i_col]);
            }
        }
        self.write_to_file(" ", &[]);
        if model.is_qp() {
            self.write_to_file("+ [", &[]);
            let h = &model.hessian_;
            for i_col in 0..lp.num_col_.max(0) as usize {
                for i_el in h.start_[i_col] as usize..h.start_[i_col + 1] as usize {
                    let i_row = h.index_[i_el] as usize;
                    if i_col <= i_row {
                        let mut coef = h.value_[i_el];
                        if i_col != i_row {
                            coef *= 2.0;
                        }
                        if coef != 0.0 {
                            self.write_to_file_value(coef, true);
                            self.write_to_file_var(&lp.col_names_[i_col]);
                            self.write_to_file(" *", &[]);
                            self.write_to_file_var(&lp.col_names_[i_row]);
                        }
                    }
                }
            }
            self.write_to_file("  ]/2 ", &[]);
        }
        let coef = lp.offset_;
        if coef != 0.0 {
            self.write_to_file_value(coef, true);
        }
        self.write_to_file_line_end();
        self.write_to_file("st", &[]);
        self.write_to_file_line_end();
        for i_row in 0..lp.num_row_.max(0) as usize {
            let (lo, up) = (lp.row_lower_[i_row], lp.row_upper_[i_row]);
            if lo == up {
                self.write_to_file_var(&lp.row_names_[i_row]);
                self.write_to_file(":", &[]);
                self.write_to_file_matrix_row(i_row, &ar_matrix, &lp.col_names_);
                self.write_to_file(" =", &[]);
                self.write_to_file_value(lo, true);
                self.write_to_file_line_end();
            } else {
                let boxed = lo > -K_HIGHS_INF && up < K_HIGHS_INF;
                if lo > -K_HIGHS_INF {
                    self.write_to_file_var(&lp.row_names_[i_row]);
                    self.write_to_file(if boxed { "lo:" } else { ":" }, &[]);
                    self.write_to_file_matrix_row(i_row, &ar_matrix, &lp.col_names_);
                    self.write_to_file(" >=", &[]);
                    self.write_to_file_value(lo, true);
                    self.write_to_file_line_end();
                }
                if up < K_HIGHS_INF {
                    self.write_to_file_var(&lp.row_names_[i_row]);
                    self.write_to_file(if boxed { "up:" } else { ":" }, &[]);
                    self.write_to_file_matrix_row(i_row, &ar_matrix, &lp.col_names_);
                    self.write_to_file(" <=", &[]);
                    self.write_to_file_value(up, true);
                    self.write_to_file_line_end();
                }
            }
        }
        self.write_to_file("bounds", &[]);
        self.write_to_file_line_end();
        for i_col in 0..lp.num_col_.max(0) as usize {
            let (lo, up) = (lp.col_lower_[i_col], lp.col_upper_[i_col]);
            let default_bounds = lo == 0.0 && up == K_HIGHS_INF;
            if default_bounds {
                continue;
            }
            if lo <= -K_HIGHS_INF && up >= K_HIGHS_INF {
                self.write_to_file_var(&lp.col_names_[i_col]);
                self.write_to_file(" free", &[]);
            } else if lo == up {
                self.write_to_file_var(&lp.col_names_[i_col]);
                self.write_to_file(" =", &[]);
                self.write_to_file_value(up, false);
            } else {
                if lo != 0.0 {
                    self.write_to_file_value(lo, false);
                    self.write_to_file(" <=", &[]);
                }
                self.write_to_file_var(&lp.col_names_[i_col]);
                if up < K_HIGHS_INF {
                    self.write_to_file(" <=", &[]);
                    self.write_to_file_value(up, false);
                }
            }
            self.write_to_file_line_end();
        }
        if !lp.integrality_.is_empty() {
            self.write_to_file("bin", &[]);
            self.write_to_file_line_end();
            for i_col in 0..lp.num_col_.max(0) as usize {
                if lp.integrality_[i_col] == HighsVarType::Integer
                    && lp.col_lower_[i_col] == 0.0
                    && lp.col_upper_[i_col] == 1.0
                {
                    self.write_to_file_var(&lp.col_names_[i_col]);
                    self.write_to_file_line_end();
                }
            }
            self.write_to_file("gen", &[]);
            self.write_to_file_line_end();
            for i_col in 0..lp.num_col_.max(0) as usize {
                let t = lp.integrality_[i_col];
                if t == HighsVarType::Integer {
                    if lp.col_lower_[i_col] != 0.0 || lp.col_upper_[i_col] != 1.0 {
                        self.write_to_file_var(&lp.col_names_[i_col]);
                        self.write_to_file_line_end();
                    }
                } else if t == HighsVarType::SemiInteger {
                    self.write_to_file_var(&lp.col_names_[i_col]);
                    self.write_to_file_line_end();
                }
            }
            self.write_to_file("semi", &[]);
            self.write_to_file_line_end();
            for i_col in 0..lp.num_col_.max(0) as usize {
                let t = lp.integrality_[i_col];
                if t == HighsVarType::SemiContinuous || t == HighsVarType::SemiInteger {
                    self.write_to_file_var(&lp.col_names_[i_col]);
                    self.write_to_file_line_end();
                }
            }
        }
        self.write_to_file("end", &[]);
        self.write_to_file_line_end();
        use std::io::Write;
        let _ = file.write_all(&self.out);
        self.out.clear();
        HighsStatus::Ok
    }
}
