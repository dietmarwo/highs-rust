//! Port of `highs/io/HMpsFF.{h,cpp}`: the free-format MPS reader.
//!
//! Lines are read with `std::getline` semantics (split at `\n` only; a read
//! error ends the file, as the stream's fail bit does). Names are byte
//! strings. The name maps are `std::unordered_map` in the original but are
//! only used for lookups and insert-if-absent (`emplace`), so a `HashMap` is
//! equivalent.
//!
//! The original is built here without zlib (`ZLIB=OFF`, see `PLAN.md`), so
//! the plain `std::ifstream` branch is the one ported.

use std::collections::HashMap;

use crate::cxx::cast::f64_to_highs_int;
use crate::cxx::cstdlib::c_atof;
use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HessianFormat, HighsLogType, HighsVarType, MatrixFormat, ObjSense, K_HIGHS_INF};
use crate::lp_data::highs_model_utils::find_model_objective_name;
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::highs_type::HighsBool;
use crate::util::highs_utils::{word_is_finite_double, K_DOUBLE_STATUS_ILLEGAL, K_DOUBLE_STATUS_NAN};
use crate::util::stringutil::{
    first_word, first_word_end, is_empty, is_empty_char, is_end, toupper, trim, K_DEFAULT_NON_CHARS,
};

/// `Triplet`: `std::tuple<HighsInt, HighsInt, double>`.
pub type Triplet = (HighsInt, HighsInt, f64);

/// `mps_comment_chars`.
pub const MPS_COMMENT_CHARS: &[u8] = b"*$";

/// `FreeFormatParserReturnCode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeFormatParserReturnCode {
    Success = 0,
    ParserError,
    FileNotFound,
    FixedFormat,
    Timeout,
}

/// `kNoClockCalls`.
const K_NO_CLOCK_CALLS: bool = false;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}
extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

/// `getWallTime()`: `std::chrono::steady_clock` (`CLOCK_MONOTONIC` in
/// libstdc++) as `duration<double>` seconds, i.e. nanoseconds converted to
/// double and divided by 1e9.
pub fn get_wall_time() -> f64 {
    if K_NO_CLOCK_CALLS {
        return 0.0;
    }
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe {
        clock_gettime(1, &mut ts);
    }
    let ns = ts.tv_sec * 1_000_000_000 + ts.tv_nsec;
    ns as f64 / 1e9
}

/// `HMpsFF::Parsekey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parsekey {
    Name,
    Objsense,
    Max,
    Min,
    Rows,
    Cols,
    Rhs,
    Bounds,
    Ranges,
    Qsection,
    Qmatrix,
    Quadobj,
    Qcmatrix,
    Csection,
    Delayedrows,
    Modelcuts,
    Usercuts,
    Indicators,
    Sets,
    Sos,
    Gencons,
    Pwlobj,
    Pwlnam,
    Pwlcon,
    None,
    End,
    Fail,
    Comment,
    FixedFormat,
    Timeout,
}

/// `HMpsFF::Boundtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundtype {
    Le,
    Eq,
    Ge,
}

/// `HMpsFF::ConeType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConeType {
    Zero,
    Quad,
    RQuad,
    PExp,
    PPow,
    DExp,
    DPow,
}

/// The `std::istream` the parser reads, over the bytes it delivers.
pub struct MpsStream {
    data: Vec<u8>,
    pos: usize,
    /// The stream went bad at the end of `data` (zlib: a zstr exception,
    /// which the stream opened with `open()` swallows).
    error: bool,
}

impl MpsStream {
    /// `std::getline(file, strline)`: false when nothing could be extracted,
    /// and, after an error, for a line the error cut short (the stream is
    /// bad, so the partial line is not returned).
    fn getline(&mut self, strline: &mut Vec<u8>) -> bool {
        strline.clear();
        if self.pos >= self.data.len() {
            return false;
        }
        match self.data[self.pos..].iter().position(|&c| c == b'\n') {
            Some(p) => {
                strline.extend_from_slice(&self.data[self.pos..self.pos + p]);
                self.pos += p + 1;
                true
            }
            None => {
                strline.extend_from_slice(&self.data[self.pos..]);
                self.pos = self.data.len();
                !self.error
            }
        }
    }
}

/// `std::string::substr(pos)` (the readers never pass `pos > size`).
fn substr_from(s: &[u8], pos: usize) -> Vec<u8> {
    s[pos.min(s.len())..].to_vec()
}

/// `std::string::substr(pos, n)`.
fn substr(s: &[u8], pos: usize, n: usize) -> Vec<u8> {
    let begin = pos.min(s.len());
    let end = begin.saturating_add(n).min(s.len());
    s[begin..end].to_vec()
}

/// `trim(str)` returning the trimmed copy (`name = trim(name)`).
fn trimmed(mut s: Vec<u8>) -> Vec<u8> {
    trim(&mut s, K_DEFAULT_NON_CHARS);
    s
}

/// `HMpsFF`.
pub struct HMpsFF {
    pub time_limit_: f64,
    pub warning_issued_: bool,
    log_options_: HighsLogOptions,
    start_time: f64,
    num_row: HighsInt,
    num_col: HighsInt,
    num_nz: HighsInt,
    mps_name: Vec<u8>,
    obj_sense: ObjSense,
    obj_offset: f64,
    a_start: Vec<HighsInt>,
    a_index: Vec<HighsInt>,
    a_value: Vec<f64>,
    col_cost: Vec<f64>,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    row_names: Vec<Vec<u8>>,
    col_names: Vec<Vec<u8>>,
    col_integrality: Vec<HighsVarType>,
    q_dim: HighsInt,
    q_start: Vec<HighsInt>,
    q_index: Vec<HighsInt>,
    q_value: Vec<f64>,
    col_binary: Vec<HighsBool>,
    cost_row_location: HighsInt,
    has_duplicate_row_name_: bool,
    has_duplicate_col_name_: bool,
    duplicate_row_name_: Vec<u8>,
    duplicate_row_name_index0_: HighsInt,
    duplicate_row_name_index1_: HighsInt,
    duplicate_col_name_: Vec<u8>,
    duplicate_col_name_index0_: HighsInt,
    duplicate_col_name_index1_: HighsInt,
    has_obj_entry_: bool,
    has_row_entry_: Vec<HighsBool>,
    k_integer_vars_in_columns_are_binary: bool,
    objective_name: Vec<u8>,
    row_type: Vec<Boundtype>,
    entries: Vec<Triplet>,
    q_format: HessianFormat,
    q_entries: Vec<Triplet>,
    qrows_entries: Vec<Vec<Triplet>>,
    coeffobj: Vec<(HighsInt, f64)>,
    sos_name: Vec<Vec<u8>>,
    sos_type: Vec<i16>,
    sos_entries: Vec<Vec<(HighsInt, f64)>>,
    cone_name: Vec<Vec<u8>>,
    cone_type: Vec<ConeType>,
    cone_param: Vec<f64>,
    cone_entries: Vec<Vec<HighsInt>>,
    rowname2idx: HashMap<Vec<u8>, HighsInt>,
    colname2idx: HashMap<Vec<u8>, HighsInt>,
    section_args: Vec<u8>,
}

/// Which of the two quadratic-entry lists `parseQuadMatrix` fills.
enum QTarget {
    Objective,
    Row(usize),
}

impl HMpsFF {
    /// `HMpsFF(log_options)`: keeps a copy of the log options (sharing the
    /// option fields they point at, as the copied pointers do).
    pub fn new(log_options: &HighsLogOptions) -> Self {
        HMpsFF {
            time_limit_: K_HIGHS_INF,
            warning_issued_: false,
            log_options_: log_options.clone(),
            start_time: 0.0,
            num_row: 0,
            num_col: 0,
            num_nz: 0,
            mps_name: Vec::new(),
            obj_sense: ObjSense::Minimize,
            obj_offset: 0.0,
            a_start: Vec::new(),
            a_index: Vec::new(),
            a_value: Vec::new(),
            col_cost: Vec::new(),
            col_lower: Vec::new(),
            col_upper: Vec::new(),
            row_lower: Vec::new(),
            row_upper: Vec::new(),
            row_names: Vec::new(),
            col_names: Vec::new(),
            col_integrality: Vec::new(),
            q_dim: 0,
            q_start: Vec::new(),
            q_index: Vec::new(),
            q_value: Vec::new(),
            col_binary: Vec::new(),
            cost_row_location: -1,
            has_duplicate_row_name_: false,
            has_duplicate_col_name_: false,
            duplicate_row_name_: Vec::new(),
            duplicate_row_name_index0_: 0,
            duplicate_row_name_index1_: 0,
            duplicate_col_name_: Vec::new(),
            duplicate_col_name_index0_: 0,
            duplicate_col_name_index1_: 0,
            has_obj_entry_: false,
            has_row_entry_: Vec::new(),
            k_integer_vars_in_columns_are_binary: true,
            objective_name: Vec::new(),
            row_type: Vec::new(),
            entries: Vec::new(),
            // Uninitialised in the original; only read after fillHessian sets
            // it (or after the Hessian is cleared).
            q_format: HessianFormat::Triangular,
            q_entries: Vec::new(),
            qrows_entries: Vec::new(),
            coeffobj: Vec::new(),
            sos_name: Vec::new(),
            sos_type: Vec::new(),
            sos_entries: Vec::new(),
            cone_name: Vec::new(),
            cone_type: Vec::new(),
            cone_param: Vec::new(),
            cone_entries: Vec::new(),
            rowname2idx: HashMap::new(),
            colname2idx: HashMap::new(),
            section_args: Vec::new(),
        }
    }

    fn log_user(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        highs_log_user(&self.log_options_, t, format, args);
    }

    fn log_dev(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        highs_log_dev(&self.log_options_, t, format, args);
    }

    /// `loadProblem(filename, model)`.
    pub fn load_problem(&mut self, filename: &[u8], model: &mut HighsModel) -> FreeFormatParserReturnCode {
        self.warning_issued_ = false;
        let result = self.parse(filename);
        if result != FreeFormatParserReturnCode::Success {
            return result;
        }
        if !self.qrows_entries.is_empty() {
            self.log_user(HighsLogType::Error, "Quadratic rows not supported by HiGHS\n", &[]);
            return FreeFormatParserReturnCode::ParserError;
        }
        if !self.sos_entries.is_empty() {
            self.log_user(HighsLogType::Error, "SOS not supported by HiGHS\n", &[]);
            return FreeFormatParserReturnCode::ParserError;
        }
        if !self.cone_entries.is_empty() {
            self.log_user(HighsLogType::Error, "Cones not supported by HiGHS\n", &[]);
            return FreeFormatParserReturnCode::ParserError;
        }
        if self.has_duplicate_row_name_ {
            self.warning_issued_ = true;
            self.log_user(
                HighsLogType::Warning,
                "Linear constraints %d and %d have the same name \"%s\"\n",
                &[
                    Arg::I(self.duplicate_row_name_index0_ as i32 as i64),
                    Arg::I(self.duplicate_row_name_index1_ as i32 as i64),
                    Arg::S(&self.duplicate_row_name_),
                ],
            );
            self.row_names.clear();
        }
        if self.has_duplicate_col_name_ {
            self.warning_issued_ = true;
            self.log_user(
                HighsLogType::Warning,
                "Variables %d and %d have the same name \"%s\"\n",
                &[
                    Arg::I(self.duplicate_col_name_index0_ as i32 as i64),
                    Arg::I(self.duplicate_col_name_index1_ as i32 as i64),
                    Arg::S(&self.duplicate_col_name_),
                ],
            );
            self.col_names.clear();
        }
        self.col_cost = vec![0.0; self.num_col as usize];
        for &(i, v) in &self.coeffobj {
            self.col_cost[i as usize] = v;
        }
        let status = self.fill_matrix();
        if status != 0 {
            return FreeFormatParserReturnCode::ParserError;
        }
        let status = self.fill_hessian();
        if status != 0 {
            return FreeFormatParserReturnCode::ParserError;
        }
        let lp = &mut model.lp_;
        lp.num_row_ = self.num_row;
        lp.num_col_ = self.num_col;
        lp.sense_ = self.obj_sense;
        lp.offset_ = self.obj_offset;
        lp.a_matrix_.format_ = MatrixFormat::Colwise;
        lp.a_matrix_.start_ = std::mem::take(&mut self.a_start);
        lp.a_matrix_.index_ = std::mem::take(&mut self.a_index);
        lp.a_matrix_.value_ = std::mem::take(&mut self.a_value);
        if lp.a_matrix_.start_.is_empty() {
            lp.a_matrix_.clear();
        }
        lp.col_cost_ = std::mem::take(&mut self.col_cost);
        lp.col_lower_ = std::mem::take(&mut self.col_lower);
        lp.col_upper_ = std::mem::take(&mut self.col_upper);
        lp.row_lower_ = std::mem::take(&mut self.row_lower);
        lp.row_upper_ = std::mem::take(&mut self.row_upper);
        lp.objective_name_ = self.objective_name.clone();
        lp.row_names_ = std::mem::take(&mut self.row_names);
        lp.col_names_ = std::mem::take(&mut self.col_names);
        let is_mip = self.col_integrality.iter().any(|&t| t != HighsVarType::Continuous);
        if is_mip {
            lp.integrality_ = std::mem::take(&mut self.col_integrality);
        }
        let hessian = &mut model.hessian_;
        hessian.dim_ = self.q_dim;
        hessian.format_ = self.q_format;
        hessian.start_ = std::mem::take(&mut self.q_start);
        hessian.index_ = std::mem::take(&mut self.q_index);
        hessian.value_ = std::mem::take(&mut self.q_value);
        if hessian.start_.is_empty() {
            hessian.clear();
        }
        model.lp_.objective_name_ = find_model_objective_name(&model.lp_, Some(&model.hessian_));
        model.lp_.cost_row_location_ = self.cost_row_location;
        FreeFormatParserReturnCode::Success
    }

    /// `fillMatrix()`.
    fn fill_matrix(&mut self) -> HighsInt {
        let num_entries = self.entries.len();
        if num_entries != self.num_nz as usize {
            return 1;
        }
        let num_nz = self.num_nz as usize;
        let num_col = self.num_col;
        self.a_value.resize(num_nz, 0.0);
        self.a_index.resize(num_nz, 0);
        self.a_start = vec![0; num_col as usize + 1];
        if num_entries == 0 {
            return 0;
        }
        let mut new_col_index = self.entries[0].0;
        for k in 0..num_nz {
            self.a_value[k] = self.entries[k].2;
            self.a_index[k] = self.entries[k].1;
            if self.entries[k].0 != new_col_index {
                let n_empty_cols = self.entries[k].0 - new_col_index;
                new_col_index = self.entries[k].0;
                if new_col_index >= num_col {
                    return 1;
                }
                self.a_start[new_col_index as usize] = k as HighsInt;
                let mut i: HighsInt = 1;
                while i < n_empty_cols {
                    self.a_start[(new_col_index - i) as usize] = k as HighsInt;
                    i += 1;
                }
            }
        }
        let mut col = new_col_index + 1;
        while col <= num_col {
            self.a_start[col as usize] = self.num_nz;
            col += 1;
        }
        for i in 0..num_col as usize {
            if self.a_start[i] > self.a_start[i + 1] {
                self.log_user(HighsLogType::Error, "Non-monotonic starts in MPS file reader\n", &[]);
                return 1;
            }
        }
        0
    }

    /// `fillHessian()`: square format, by column.
    fn fill_hessian(&mut self) -> HighsInt {
        let num_entries = self.q_entries.len();
        if num_entries == 0 {
            self.q_dim = 0;
            return 0;
        } else {
            self.q_dim = self.num_col;
        }
        let q_dim = self.q_dim as usize;
        self.q_start.resize(q_dim + 1, 0);
        self.q_index.resize(num_entries, 0);
        self.q_value.resize(num_entries, 0.0);
        let mut q_length: Vec<HighsInt> = vec![0; q_dim];
        for &(_, i_col, _) in &self.q_entries {
            q_length[i_col as usize] += 1;
        }
        self.q_start[0] = 0;
        for i_col in 0..self.num_col as usize {
            self.q_start[i_col + 1] = self.q_start[i_col] + q_length[i_col];
            q_length[i_col] = self.q_start[i_col];
        }
        for &(i_row, i_col, value) in &self.q_entries {
            let at = q_length[i_col as usize] as usize;
            self.q_index[at] = i_row;
            self.q_value[at] = value;
            q_length[i_col as usize] += 1;
        }
        self.q_format = HessianFormat::Square;
        0
    }

    /// `timeout()`.
    fn timeout(&self) -> bool {
        self.time_limit_ > 0.0 && get_wall_time() - self.start_time > self.time_limit_
    }

    /// `getMpsLine(file, strline, skip)`.
    fn get_mps_line(&self, file: &mut MpsStream, strline: &mut Vec<u8>, skip: &mut bool) -> bool {
        const REMOVE_TRAILING_COMMENTS: bool = false;
        *skip = false;
        if !file.getline(strline) {
            return false;
        }
        if is_empty(strline, K_DEFAULT_NON_CHARS) || strline[0] == b'*' {
            *skip = true;
        } else {
            if REMOVE_TRAILING_COMMENTS {
                if let Some(p) = strline.iter().position(|c| MPS_COMMENT_CHARS.contains(c)) {
                    strline.truncate(p);
                    *skip = is_empty(strline, K_DEFAULT_NON_CHARS);
                    if *skip {
                        return true;
                    }
                }
            }
            trim(strline, K_DEFAULT_NON_CHARS);
            *skip = is_empty(strline, K_DEFAULT_NON_CHARS);
        }
        true
    }

    /// `parse(filename)`.
    fn parse(&mut self, filename: &[u8]) -> FreeFormatParserReturnCode {
        let mut keyword = Parsekey::None;
        self.log_dev(HighsLogType::Info, "readMPS: Trying to open file %s\n", &[Arg::S(filename)]);
        match crate::io::zstr::open_input(filename, 1 << 20) {
            Ok(input) => {
                let mut f = MpsStream { data: input.data, pos: 0, error: input.error.is_some() };
                self.start_time = get_wall_time();
                self.num_row = 0;
                self.num_col = 0;
                self.num_nz = 0;
                self.cost_row_location = -1;
                self.has_duplicate_row_name_ = false;
                self.has_duplicate_col_name_ = false;
                while keyword != Parsekey::Fail && keyword != Parsekey::End && keyword != Parsekey::Timeout {
                    if self.cannot_parse_section(keyword) {
                        return FreeFormatParserReturnCode::ParserError;
                    }
                    keyword = match keyword {
                        Parsekey::Objsense => self.parse_objsense(&mut f),
                        Parsekey::Rows => self.parse_rows(&mut f),
                        Parsekey::Cols => self.parse_cols(&mut f),
                        Parsekey::Rhs => self.parse_rhs(&mut f),
                        Parsekey::Bounds => self.parse_bounds(&mut f),
                        Parsekey::Ranges => self.parse_ranges(&mut f),
                        Parsekey::Qmatrix | Parsekey::Quadobj => self.parse_hessian(&mut f, keyword),
                        Parsekey::Qsection | Parsekey::Qcmatrix => self.parse_quad_rows(&mut f, keyword),
                        Parsekey::Csection => self.parse_cones(&mut f),
                        Parsekey::Sets | Parsekey::Sos => self.parse_sos(&mut f, keyword),
                        Parsekey::Fail => return FreeFormatParserReturnCode::ParserError,
                        Parsekey::FixedFormat => return FreeFormatParserReturnCode::FixedFormat,
                        _ => self.parse_default(&mut f),
                    };
                }
                for colidx in 0..self.num_col as usize {
                    if self.col_binary[colidx] != 0 {
                        self.col_lower[colidx] = 0.0;
                        self.col_upper[colidx] = 1.0;
                    }
                }
                if keyword == Parsekey::Fail {
                    return FreeFormatParserReturnCode::ParserError;
                }
            }
            Err(crate::io::zstr::OpenError::Plain) => {
                self.log_dev(HighsLogType::Info, "readMPS: Not opened file OK\n", &[]);
                return FreeFormatParserReturnCode::FileNotFound;
            }
            Err(crate::io::zstr::OpenError::Strict(what)) => {
                // zlib: `highsLogDev(log_options_, kInfo, e.what())`, the
                // message used as the format (a `%` in the file name is out
                // of domain).
                self.log_dev(HighsLogType::Info, &String::from_utf8_lossy(&what), &[]);
                return FreeFormatParserReturnCode::FileNotFound;
            }
        }
        if keyword == Parsekey::Timeout {
            return FreeFormatParserReturnCode::Timeout;
        }
        debug_assert!(self.col_lower.len() == self.num_col as usize);
        debug_assert!(self.row_lower.len() == self.num_row as usize);
        FreeFormatParserReturnCode::Success
    }

    /// `cannotParseSection(keyword)`.
    fn cannot_parse_section(&self, keyword: Parsekey) -> bool {
        let section = match keyword {
            Parsekey::Delayedrows => "MPS file reader cannot parse DELAYEDROWS section\n",
            Parsekey::Modelcuts => "MPS file reader cannot parse MODELCUTS section\n",
            Parsekey::Usercuts => "MPS file reader cannot parse USERCUTS section\n",
            Parsekey::Indicators => "MPS file reader cannot parse INDICATORS section\n",
            Parsekey::Gencons => "MPS file reader cannot parse GENCONS section\n",
            Parsekey::Pwlobj => "MPS file reader cannot parse PWLOBJ section\n",
            Parsekey::Pwlnam => "MPS file reader cannot parse PWLNAM section\n",
            Parsekey::Pwlcon => "MPS file reader cannot parse PWLCON section\n",
            _ => return false,
        };
        self.log_user(HighsLogType::Error, section, &[]);
        true
    }

    /// `failureInSection(section)`.
    fn failure_in_section(&self, section: &str) -> Parsekey {
        self.log_user(
            HighsLogType::Error,
            "Anomalous exit when parsing %s section of MPS file\n",
            &[Arg::S(section.as_bytes())],
        );
        Parsekey::Fail
    }

    /// `checkFirstWord(strline, start, end, word)`.
    fn check_first_word(&mut self, strline: &[u8], start: &mut usize, end: &mut usize, word: &mut Vec<u8>) -> Parsekey {
        // Lines reaching here are trimmed and not empty.
        *start = strline.iter().position(|&c| c != b' ').expect("a non-blank line");
        if *start + 1 == strline.len() || is_empty_char(strline[*start + 1], K_DEFAULT_NON_CHARS) {
            *end = *start + 1;
            *word = vec![strline[*start]];
            return Parsekey::None;
        }
        *end = first_word_end(strline, *start + 1);
        *word = strline[*start..*end].to_vec();
        let mut upper_word = word.clone();
        toupper(&mut upper_word);
        let uw: &[u8] = &upper_word;
        if uw == b"QCMATRIX" || uw == b"QSECTION" || uw == b"CSECTION" {
            self.section_args = substr_from(strline, *end);
        }
        let prefix3 = &uw[..uw.len().min(3)];
        let key = if uw == b"NAME" {
            Parsekey::Name
        } else if uw == b"OBJSENSE" {
            Parsekey::Objsense
        } else if prefix3 == b"MAX" {
            Parsekey::Max
        } else if prefix3 == b"MIN" {
            Parsekey::Min
        } else if uw == b"ROWS" {
            Parsekey::Rows
        } else if uw == b"COLUMNS" {
            Parsekey::Cols
        } else if uw == b"RHS" {
            Parsekey::Rhs
        } else if uw == b"BOUNDS" {
            Parsekey::Bounds
        } else if uw == b"RANGES" {
            Parsekey::Ranges
        } else if uw == b"QSECTION" {
            Parsekey::Qsection
        } else if uw == b"QMATRIX" {
            Parsekey::Qmatrix
        } else if uw == b"QUADOBJ" {
            Parsekey::Quadobj
        } else if uw == b"QCMATRIX" {
            Parsekey::Qcmatrix
        } else if uw == b"CSECTION" {
            Parsekey::Csection
        } else if uw == b"DELAYEDROWS" {
            Parsekey::Delayedrows
        } else if uw == b"MODELCUTS" {
            Parsekey::Modelcuts
        } else if uw == b"USERCUTS" {
            Parsekey::Usercuts
        } else if uw == b"INDICATORS" {
            Parsekey::Indicators
        } else if uw == b"SETS" {
            Parsekey::Sets
        } else if uw == b"SOS" {
            Parsekey::Sos
        } else if uw == b"GENCONS" {
            Parsekey::Gencons
        } else if uw == b"PWLOBJ" {
            Parsekey::Pwlobj
        } else if uw == b"PWLNAM" {
            Parsekey::Pwlnam
        } else if uw == b"PWLCON" {
            Parsekey::Pwlcon
        } else if uw == b"ENDATA" {
            Parsekey::End
        } else {
            return Parsekey::None;
        };
        if matches!(key, Parsekey::Name | Parsekey::Objsense | Parsekey::Qcmatrix | Parsekey::Qsection | Parsekey::Csection)
        {
            return key;
        }
        if is_end(strline, *end, K_DEFAULT_NON_CHARS) {
            return key;
        }
        Parsekey::None
    }

    /// `getColIdx(colname, add_if_new)`.
    fn get_col_idx(&mut self, colname: &[u8], add_if_new: bool) -> HighsInt {
        if let Some(&idx) = self.colname2idx.get(colname) {
            return idx;
        }
        if !add_if_new {
            return -1;
        }
        self.colname2idx.insert(colname.to_vec(), self.num_col);
        self.num_col += 1;
        self.col_names.push(colname.to_vec());
        self.col_integrality.push(HighsVarType::Continuous);
        self.col_binary.push(0);
        self.col_lower.push(0.0);
        self.col_upper.push(K_HIGHS_INF);
        self.num_col - 1
    }

    /// `rowname2idx.emplace(name, value)`: true when inserted.
    fn emplace_row(&mut self, name: &[u8], value: HighsInt) -> bool {
        if self.rowname2idx.contains_key(name) {
            return false;
        }
        self.rowname2idx.insert(name.to_vec(), value);
        true
    }

    /// `parseDefault(file)`.
    fn parse_default(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut strline = Vec::new();
        let mut word = Vec::new();
        let mut skip = false;
        if self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                return Parsekey::Comment;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut s, mut e) = (0usize, 0usize);
            let key = self.check_first_word(&strline, &mut s, &mut e, &mut word);
            if key == Parsekey::Name {
                if e < strline.len() {
                    self.mps_name = first_word(&strline, e);
                }
                self.log_dev(HighsLogType::Info, "readMPS: Read NAME    OK\n", &[]);
                return Parsekey::None;
            }
            if key == Parsekey::Objsense && e < strline.len() {
                let mut sense = first_word(&strline, e);
                toupper(&mut sense);
                if sense == b"MAX" {
                    self.obj_sense = ObjSense::Maximize;
                } else if sense == b"MIN" {
                    self.obj_sense = ObjSense::Minimize;
                }
            }
            return key;
        }
        self.failure_in_section("NAME/OBJSENSE")
    }

    /// `parseObjsense(file)`.
    fn parse_objsense(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut strline = Vec::new();
        let mut word = Vec::new();
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut start, mut end) = (0usize, 0usize);
            let key = self.check_first_word(&strline, &mut start, &mut end, &mut word);
            if key == Parsekey::Max {
                self.obj_sense = ObjSense::Maximize;
                continue;
            }
            if key == Parsekey::Min {
                self.obj_sense = ObjSense::Minimize;
                continue;
            }
            self.log_dev(HighsLogType::Info, "readMPS: Read OBJSENSE OK\n", &[]);
            if key != Parsekey::None {
                return key;
            }
        }
        self.failure_in_section("OBJSENSE")
    }

    /// `parseRows(file)`.
    fn parse_rows(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut strline = Vec::new();
        let mut word = Vec::new();
        let mut hasobj = false;
        // Original `assert` that file input can violate; compiled out in the
        // reference (NDEBUG), so not checked here.
        // assert(num_row == 0): a second ROWS section appends.
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let mut isobj = false;
            let mut is_free_row = false;
            let (mut start, mut end) = (0usize, 0usize);
            let key = self.check_first_word(&strline, &mut start, &mut end, &mut word);
            if key != Parsekey::None {
                self.log_dev(HighsLogType::Info, "readMPS: Read ROWS    OK\n", &[]);
                if !hasobj {
                    self.log_user(HighsLogType::Info, "No objective row found\n", &[]);
                    self.emplace_row(b"artificial_empty_objective", -1);
                }
                return key;
            }
            match strline[start] {
                b'G' => {
                    self.row_lower.push(0.0);
                    self.row_upper.push(K_HIGHS_INF);
                    self.row_type.push(Boundtype::Ge);
                }
                b'E' => {
                    self.row_lower.push(0.0);
                    self.row_upper.push(0.0);
                    self.row_type.push(Boundtype::Eq);
                }
                b'L' => {
                    self.row_lower.push(-K_HIGHS_INF);
                    self.row_upper.push(0.0);
                    self.row_type.push(Boundtype::Le);
                }
                b'N' => {
                    if !hasobj {
                        isobj = true;
                        hasobj = true;
                        self.cost_row_location = self.num_row;
                    } else {
                        is_free_row = true;
                    }
                }
                _ => {
                    let unidentified = trimmed(substr_from(&strline, start));
                    self.log_user(
                        HighsLogType::Error,
                        "Entry \"%s\" in ROWS section of MPS file is unidentified\n",
                        &[Arg::S(&unidentified)],
                    );
                    return Parsekey::Fail;
                }
            }
            let rowname = first_word(&strline, start + 1);
            let rowname_end = first_word_end(&strline, start + 1);
            if !is_end(&strline, rowname_end, K_DEFAULT_NON_CHARS) {
                let name = trimmed(substr_from(&strline, start + 1));
                if name.len() > 8 {
                    self.log_user(
                        HighsLogType::Error,
                        "Line \"%s\" of ROWS section contains name \"%s\" with spaces that exceeds fixed format name length of 8\n",
                        &[Arg::S(&strline), Arg::S(&name)],
                    );
                    return Parsekey::Fail;
                }
                self.log_user(
                    HighsLogType::Warning,
                    "Line \"%s\" of ROWS section interpreted as name \"%s\" with spaces\n",
                    &[Arg::S(&strline), Arg::S(&name)],
                );
                self.warning_issued_ = true;
                return Parsekey::FixedFormat;
            }
            if is_free_row {
                self.emplace_row(&rowname, -2);
                continue;
            }
            let value = if isobj {
                -1
            } else {
                let v = self.num_row;
                self.num_row += 1;
                v
            };
            let inserted = self.emplace_row(&rowname, value);
            if !isobj {
                self.row_names.push(rowname.clone());
            } else {
                self.objective_name = rowname.clone();
            }
            if !inserted && !self.has_duplicate_row_name_ {
                self.has_duplicate_row_name_ = true;
                let existing = *self.rowname2idx.get(&rowname).expect("existing row name");
                self.duplicate_row_name_ = rowname.clone();
                self.duplicate_row_name_index0_ = existing;
                self.duplicate_row_name_index1_ = self.num_row - 1;
            }
            if !is_end(&strline, rowname_end, K_DEFAULT_NON_CHARS) {
                let spurious = substr_from(&strline, rowname_end);
                self.log_user(
                    HighsLogType::Error,
                    "Spurious data \"%s\" at the end of line \"%s\" in the ROWS section\n",
                    &[Arg::S(&spurious), Arg::S(&strline)],
                );
                return Parsekey::Fail;
            }
        }
        self.num_row = self.row_lower.len() as HighsInt;
        self.failure_in_section("ROWS")
    }

    /// The logging of one ignored item every time a counter reaches a power
    /// of two (`num % frequency == 0`, then `frequency *= 2`).
    fn report_due(num: usize, frequency: &mut usize) -> bool {
        if num % *frequency == 0 {
            *frequency *= 2;
            true
        } else {
            false
        }
    }

    /// `parseCols(file)`.
    #[allow(unused_assignments)]
    fn parse_cols(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut colname: Vec<u8> = Vec::new();
        let mut strline = Vec::new();
        let mut word = Vec::new();
        let (mut start, mut end) = (0usize, 0usize);
        let mut integral_cols = false;
        // Original `assert` that file input can violate; compiled out in the
        // reference (NDEBUG), so not checked here.
        // assert(num_col == 0): a second COLUMNS section, or columns added
        // by BOUNDS or a quadratic section first.
        let num_row = self.num_row as usize;
        let mut col_value: Vec<f64> = vec![0.0; num_row];
        let mut col_index: Vec<HighsInt> = vec![0; num_row];
        let mut col_count: usize = 0;
        let mut col_cost: f64 = 0.0;
        let mut skip = false;
        let mut num_ignored_row_name: usize = 0;
        let mut report_ignored_row_name_frequency: usize = 1;
        let mut num_ignored_duplicate_cost_nz: usize = 0;
        let mut report_ignored_duplicate_cost_nz_frequency: usize = 1;
        let mut num_ignored_duplicate_matrix_nz: usize = 0;
        let mut report_ignored_duplicate_matrix_nz_frequency: usize = 1;

        // Flush the current column's cost and entries.
        macro_rules! flush_column {
            () => {
                if self.num_col != 0 {
                    if col_cost != 0.0 {
                        self.coeffobj.push((self.num_col - 1, col_cost));
                        col_cost = 0.0;
                    }
                    for i_el in 0..col_count {
                        let i_row = col_index[i_el] as usize;
                        debug_assert!(col_value[i_row] != 0.0);
                        self.entries.push((self.num_col - 1, i_row as HighsInt, col_value[i_row]));
                        col_value[i_row] = 0.0;
                    }
                    col_count = 0;
                }
            };
        }

        // One (row name, value) pair whose row name is known: `parseName`
        // plus the duplicate checks.
        macro_rules! add_entry {
            ($marker:expr, $value:expr, $cost_row_name:expr) => {{
                let value: f64 = $value;
                if value != 0.0 {
                    let rowidx = *self.rowname2idx.get(&$marker[..]).expect("row name");
                    if rowidx >= 0 {
                        self.num_nz += 1;
                    } else {
                        debug_assert!(rowidx == -1 || rowidx == -2);
                    }
                    if rowidx >= 0 {
                        let r = rowidx as usize;
                        if col_value[r] != 0.0 {
                            self.num_nz -= 1;
                            num_ignored_duplicate_matrix_nz += 1;
                            if Self::report_due(
                                num_ignored_duplicate_matrix_nz,
                                &mut report_ignored_duplicate_matrix_nz_frequency,
                            ) {
                                self.log_user(
                                    HighsLogType::Warning,
                                    "Column \"%s\" has duplicate nonzero %g in row \"%s\": ignored\n",
                                    &[Arg::S(&colname), Arg::F(value), Arg::S(&$marker)],
                                );
                            }
                        } else {
                            col_value[r] = value;
                            col_index[col_count] = rowidx;
                            col_count += 1;
                        }
                    } else if rowidx == -1 {
                        if col_cost != 0.0 {
                            num_ignored_duplicate_cost_nz += 1;
                            if Self::report_due(
                                num_ignored_duplicate_cost_nz,
                                &mut report_ignored_duplicate_cost_nz_frequency,
                            ) {
                                let cost_row_name: Vec<u8> = $cost_row_name;
                                self.log_user(
                                    HighsLogType::Warning,
                                    "Column \"%s\" has duplicate nonzero %g in objective row \"%s\": ignored\n",
                                    &[Arg::S(&colname), Arg::F(value), Arg::S(&cost_row_name)],
                                );
                            }
                        } else {
                            col_cost = value;
                        }
                    }
                }
            }};
        }

        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let key = self.check_first_word(&strline, &mut start, &mut end, &mut word);
            if key != Parsekey::None {
                flush_column!();
                let unlogged_warning = num_ignored_row_name > 0
                    || num_ignored_duplicate_cost_nz > 0
                    || num_ignored_duplicate_matrix_nz > 0;
                if unlogged_warning {
                    self.log_user(
                        HighsLogType::Warning,
                        "COLUMNS section: ignored %d undefined rows %d duplicate cost values and %d duplicate matrix values\n",
                        &[
                            Arg::I(num_ignored_row_name as i32 as i64),
                            Arg::I(num_ignored_duplicate_cost_nz as i32 as i64),
                            Arg::I(num_ignored_duplicate_matrix_nz as i32 as i64),
                        ],
                    );
                }
                self.log_dev(HighsLogType::Info, "readMPS: Read COLUMNS OK\n", &[]);
                self.warning_issued_ = self.warning_issued_ || unlogged_warning;
                return key;
            }
            let mut marker = first_word(&strline, end);
            let mut end_marker = first_word_end(&strline, end);
            if marker == b"'MARKER'" {
                marker = first_word(&strline, end_marker);
                if (integral_cols && marker != b"'INTEND'") || (!integral_cols && marker != b"'INTORG'") {
                    self.log_user(
                        HighsLogType::Error,
                        "Integrality marker error in COLUMNS section of MPS file\n",
                        &[],
                    );
                    return Parsekey::Fail;
                }
                integral_cols = !integral_cols;
                continue;
            }
            if end_marker < 9 && !self.rowname2idx.contains_key(&marker) {
                let name = trimmed(substr(&strline, 0, 10));
                if name.len() > 8 {
                    self.log_user(
                        HighsLogType::Error,
                        "Line \"%s\" of COLUMNS section contains name \"%s\" with spaces that exceeds fixed format name length of 8\n",
                        &[Arg::S(&strline), Arg::S(&name)],
                    );
                    return Parsekey::Fail;
                } else {
                    self.log_user(
                        HighsLogType::Warning,
                        "Line \"%s\" of COLUMNS section interprets \"%s\" as row with spaces\n",
                        &[Arg::S(&strline), Arg::S(&name)],
                    );
                    self.warning_issued_ = true;
                    return Parsekey::FixedFormat;
                }
            }
            if word != colname {
                flush_column!();
                debug_assert!(col_cost == 0.0);
                colname = word.clone();
                let idx = self.num_col;
                self.num_col += 1;
                let inserted = if self.colname2idx.contains_key(&colname) {
                    false
                } else {
                    self.colname2idx.insert(colname.clone(), idx);
                    true
                };
                self.col_names.push(colname.clone());
                if !inserted && !self.has_duplicate_col_name_ {
                    self.has_duplicate_col_name_ = true;
                    let existing = *self.colname2idx.get(&colname).expect("existing column name");
                    self.duplicate_col_name_ = colname.clone();
                    self.duplicate_col_name_index0_ = existing;
                    self.duplicate_col_name_index1_ = self.num_col - 1;
                }
                self.col_integrality.push(if integral_cols {
                    HighsVarType::Integer
                } else {
                    HighsVarType::Continuous
                });
                self.col_binary.push((integral_cols && self.k_integer_vars_in_columns_are_binary) as HighsBool);
                self.col_lower.push(0.0);
                self.col_upper.push(K_HIGHS_INF);
            }
            debug_assert!(self.num_col > 0);
            word = first_word(&strline, end_marker);
            end = first_word_end(&strline, end_marker);
            if word.is_empty() {
                let m = trimmed(marker.clone());
                self.log_user(HighsLogType::Error, "No coefficient given for column \"%s\"\n", &[Arg::S(&m)]);
                return Parsekey::Fail;
            }
            if !self.rowname2idx.contains_key(&marker) {
                num_ignored_row_name += 1;
                if Self::report_due(num_ignored_row_name, &mut report_ignored_row_name_frequency) {
                    self.log_user(
                        HighsLogType::Warning,
                        "Row name \"%s\" in COLUMNS section is not defined: ignored\n",
                        &[Arg::S(&marker)],
                    );
                }
            } else {
                let mut value = 0.0;
                let value_status = word_is_finite_double(&word, &mut value);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::Error,
                        "Illegal coefficient (%s) for row \"%s\" in column \"%s\"\n",
                        &[Arg::S(&word), Arg::S(&marker), Arg::S(&colname)],
                    );
                    return Parsekey::Fail;
                }
                add_entry!(marker, value, marker.clone());
            }
            if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                marker = first_word(&strline, end);
                if word.is_empty() {
                    let m = trimmed(marker.clone());
                    self.log_user(HighsLogType::Error, "No coefficient given for column \"%s\"\n", &[Arg::S(&m)]);
                    return Parsekey::Fail;
                }
                end_marker = first_word_end(&strline, end);
                end_marker += 1;
                word = first_word(&strline, end_marker);
                end = first_word_end(&strline, end_marker);
                if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                    let spurious = substr_from(&strline, end);
                    self.log_user(
                        HighsLogType::Error,
                        "Spurious data \"%s\" at the end of line \"%s\" in the COLUMNS section\n",
                        &[Arg::S(&spurious), Arg::S(&strline)],
                    );
                    return Parsekey::Fail;
                }
                if !self.rowname2idx.contains_key(&marker) {
                    num_ignored_row_name += 1;
                    if Self::report_due(num_ignored_row_name, &mut report_ignored_row_name_frequency) {
                        self.log_user(
                            HighsLogType::Warning,
                            "Row name \"%s\" in COLUMNS section is not defined: ignored\n",
                            &[Arg::S(&marker)],
                        );
                    }
                    continue;
                }
                let mut value = 0.0;
                let value_status = word_is_finite_double(&word, &mut value);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::Error,
                        "Illegal coefficient (%s) for row \"%s\" in column \"%s\"\n",
                        &[Arg::S(&word), Arg::S(&marker), Arg::S(&colname)],
                    );
                    return Parsekey::Fail;
                }
                add_entry!(marker, value, self.objective_name.clone());
            }
        }
        self.failure_in_section("COLUMNS")
    }

    /// `parseRhs(file)`.
    fn parse_rhs(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut strline = Vec::new();
        self.has_row_entry_ = vec![0; self.num_row as usize];
        self.has_obj_entry_ = false;
        let mut skip = false;
        let mut num_ignored_row_name: usize = 0;
        let mut report_ignored_row_name_frequency: usize = 1;
        let mut num_ignored_duplicate_rhs: usize = 0;
        let mut report_ignored_duplicate_rhs_frequency: usize = 1;

        // `parseName` then the duplicate check and `addRhs`. Returns false
        // on an illegal value.
        macro_rules! rhs_entry {
            ($marker:expr, $word:expr) => {{
                let rowidx = *self.rowname2idx.get(&$marker[..]).expect("row name");
                debug_assert!(rowidx < self.num_row);
                let has_entry = if rowidx > -1 {
                    self.has_row_entry_[rowidx as usize] != 0
                } else {
                    rowidx == -1 && self.has_obj_entry_
                };
                let mut value = 0.0;
                let value_status = word_is_finite_double(&$word, &mut value);
                if has_entry {
                    num_ignored_duplicate_rhs += 1;
                    if Self::report_due(num_ignored_duplicate_rhs, &mut report_ignored_duplicate_rhs_frequency) {
                        self.log_user(
                            HighsLogType::Warning,
                            "Row name \"%s\" in RHS section has duplicate value %g: ignored\n",
                            &[Arg::S(&$marker), Arg::F(value)],
                        );
                    }
                    true
                } else if value_status == K_DOUBLE_STATUS_NAN || value_status == K_DOUBLE_STATUS_ILLEGAL {
                    self.log_user(
                        HighsLogType::Error,
                        "Illegal RHS (%s) for row \"%s\"\n",
                        &[Arg::S(&$word), Arg::S(&$marker)],
                    );
                    false
                } else {
                    self.add_rhs(value, rowidx);
                    true
                }
            }};
        }

        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut begin, mut end) = (0usize, 0usize);
            let mut word = Vec::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);
            if key != Parsekey::None && key != Parsekey::Rhs {
                self.warning_issued_ = num_ignored_row_name > 0 || num_ignored_duplicate_rhs > 0;
                if self.warning_issued_ {
                    self.log_user(
                        HighsLogType::Warning,
                        "RHS section: ignored %d undefined rows and %d duplicate values\n",
                        &[Arg::I(num_ignored_row_name as i32 as i64), Arg::I(num_ignored_duplicate_rhs as i32 as i64)],
                    );
                }
                self.log_dev(HighsLogType::Info, "readMPS: Read RHS     OK\n", &[]);
                return key;
            }
            if key == Parsekey::None && self.rowname2idx.contains_key(&word) {
                end = begin;
            }
            let mut marker = first_word(&strline, end);
            let mut end_marker = first_word_end(&strline, end);
            word = first_word(&strline, end_marker);
            end = first_word_end(&strline, end_marker);
            if word.is_empty() {
                let m = trimmed(marker.clone());
                self.log_user(HighsLogType::Error, "No bound given for row \"%s\"\n", &[Arg::S(&m)]);
                return Parsekey::Fail;
            }
            let mut found = self.rowname2idx.contains_key(&marker);
            if !found && marker == self.mps_name {
                marker = word.clone();
                end_marker = end;
                word = first_word(&strline, end_marker);
                end = first_word_end(&strline, end_marker);
                if word.is_empty() {
                    let m = trimmed(marker.clone());
                    self.log_user(HighsLogType::Error, "No bound given for SIF row \"%s\"\n", &[Arg::S(&m)]);
                    return Parsekey::Fail;
                }
                found = self.rowname2idx.contains_key(&marker);
            }
            let _ = end_marker;
            if !found {
                num_ignored_row_name += 1;
                if Self::report_due(num_ignored_row_name, &mut report_ignored_row_name_frequency) {
                    self.log_user(
                        HighsLogType::Warning,
                        "Row name \"%s\" in RHS section is not defined: ignored\n",
                        &[Arg::S(&marker)],
                    );
                }
            } else if !rhs_entry!(marker, word) {
                return Parsekey::Fail;
            }
            if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                marker = first_word(&strline, end);
                if word.is_empty() {
                    let m = trimmed(marker.clone());
                    self.log_user(
                        HighsLogType::Error,
                        "No coefficient given for rhs of row \"%s\"\n",
                        &[Arg::S(&m)],
                    );
                    return Parsekey::Fail;
                }
                end_marker = first_word_end(&strline, end);
                end_marker += 1;
                word = first_word(&strline, end_marker);
                end = first_word_end(&strline, end_marker);
                if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                    let spurious = substr_from(&strline, end);
                    self.log_user(
                        HighsLogType::Error,
                        "Spurious data \"%s\" at the end of line \"%s\" in the RHS section\n",
                        &[Arg::S(&spurious), Arg::S(&strline)],
                    );
                    return Parsekey::Fail;
                }
                if !self.rowname2idx.contains_key(&marker) {
                    num_ignored_row_name += 1;
                    if Self::report_due(num_ignored_row_name, &mut report_ignored_row_name_frequency) {
                        self.log_user(
                            HighsLogType::Warning,
                            "Row name \"%s\" in RHS section is not defined: ignored\n",
                            &[Arg::S(&marker)],
                        );
                    }
                    continue;
                }
                if !rhs_entry!(marker, word) {
                    return Parsekey::Fail;
                }
            }
        }
        self.failure_in_section("RHS")
    }

    /// The `addRhs` lambda of `parseRhs`.
    fn add_rhs(&mut self, val: f64, rowidx: HighsInt) {
        if rowidx > -1 {
            let r = rowidx as usize;
            if self.row_type[r] == Boundtype::Eq || self.row_type[r] == Boundtype::Le {
                self.row_upper[r] = val;
            }
            if self.row_type[r] == Boundtype::Eq || self.row_type[r] == Boundtype::Ge {
                self.row_lower[r] = val;
            }
            self.has_row_entry_[r] = 1;
        } else if rowidx == -1 {
            self.obj_offset = -val;
            self.has_obj_entry_ = true;
        }
    }

    /// `parseBounds(file)`.
    fn parse_bounds(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut strline = Vec::new();
        let mut num_mi: HighsInt = 0;
        let mut num_pl: HighsInt = 0;
        let mut num_bv: HighsInt = 0;
        let mut num_li: HighsInt = 0;
        let mut num_ui: HighsInt = 0;
        let mut num_si: HighsInt = 0;
        let mut num_sc: HighsInt = 0;
        let mut has_lower: Vec<HighsBool> = vec![0; self.num_col as usize];
        let mut has_upper: Vec<HighsBool> = vec![0; self.num_col as usize];
        let mut skip = false;
        let mut num_ignored_duplicate_bound: usize = 0;
        let mut report_ignored_duplicate_bound_frequency: usize = 1;
        let mut num_fractional_integer_bound: usize = 0;
        let mut report_fractional_integer_bound_frequency: usize = 1;
        let int_fmt = |section: &str| format!("Number of {section} entries in BOUNDS section is %{HIGHSINT_FORMAT}\n");
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut begin, mut end) = (0usize, 0usize);
            let mut word = Vec::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);
            if key != Parsekey::None {
                for (n, s) in [
                    (num_mi, "MI"),
                    (num_pl, "PL"),
                    (num_bv, "BV"),
                    (num_li, "LI"),
                    (num_ui, "UI"),
                    (num_si, "SI"),
                    (num_sc, "SC"),
                ] {
                    if n != 0 {
                        self.log_user(HighsLogType::Info, &int_fmt(s), &[Arg::I(n as i64)]);
                    }
                }
                self.warning_issued_ = num_ignored_duplicate_bound != 0 || num_fractional_integer_bound > 0;
                if self.warning_issued_ {
                    self.log_user(
                        HighsLogType::Warning,
                        "BOUNDS section: ignored %d duplicate values and %d fractional integer bounds\n",
                        &[
                            Arg::I(num_ignored_duplicate_bound as i32 as i64),
                            Arg::I(num_fractional_integer_bound as i32 as i64),
                        ],
                    );
                }
                self.log_dev(HighsLogType::Info, "readMPS: Read BOUNDS  OK\n", &[]);
                return key;
            }
            let mut is_lb = false;
            let mut is_ub = false;
            let mut is_integral = false;
            let mut is_semi = false;
            let mut is_defaultbound = false;
            let bound_type = word.clone();
            match &word[..] {
                b"UP" => is_ub = true,
                b"LO" => is_lb = true,
                b"FX" => {
                    is_lb = true;
                    is_ub = true;
                }
                b"MI" => {
                    is_lb = true;
                    is_defaultbound = true;
                    num_mi += 1;
                }
                b"PL" => {
                    is_ub = true;
                    is_defaultbound = true;
                    num_pl += 1;
                }
                b"BV" => {
                    is_lb = true;
                    is_ub = true;
                    is_integral = true;
                    is_defaultbound = true;
                    num_bv += 1;
                }
                b"LI" => {
                    is_lb = true;
                    is_integral = true;
                    num_li += 1;
                }
                b"UI" => {
                    is_ub = true;
                    is_integral = true;
                    num_ui += 1;
                }
                b"FR" => {
                    is_lb = true;
                    is_ub = true;
                    is_defaultbound = true;
                }
                b"SI" => {
                    is_ub = true;
                    is_integral = true;
                    is_semi = true;
                    num_si += 1;
                }
                b"SC" => {
                    is_ub = true;
                    is_semi = true;
                    num_sc += 1;
                }
                _ => {
                    trim(&mut word, K_DEFAULT_NON_CHARS);
                    self.log_user(
                        HighsLogType::Error,
                        "Entry in BOUNDS section of MPS file is of type \"%s\"\n",
                        &[Arg::S(&word)],
                    );
                    return Parsekey::Fail;
                }
            }
            let bound_name = first_word(&strline, end);
            let end_bound_name = first_word_end(&strline, end);
            let mut marker;
            let end_marker;
            if self.colname2idx.contains_key(&bound_name) {
                marker = bound_name;
                end_marker = end_bound_name;
            } else {
                marker = first_word(&strline, end_bound_name);
                end_marker = first_word_end(&strline, end_bound_name);
            }
            let mut colidx = self.get_col_idx(&marker, false);
            if colidx < 0 {
                colidx = self.get_col_idx(&marker, true);
                debug_assert!(colidx == self.num_col - 1);
                has_lower.push(0);
                has_upper.push(0);
            }
            let c = colidx as usize;
            if (is_lb && has_lower[c] != 0) || (is_ub && has_upper[c] != 0) {
                num_ignored_duplicate_bound += 1;
                if Self::report_due(num_ignored_duplicate_bound, &mut report_ignored_duplicate_bound_frequency) {
                    self.log_user(
                        HighsLogType::Warning,
                        "Column name \"%s\" in BOUNDS section has duplicate %s bound definition: ignored\n",
                        &[Arg::S(&marker), Arg::S(if is_lb { b"lower" } else { b"upper" })],
                    );
                }
                continue;
            }
            if is_defaultbound {
                if is_integral {
                    if !is_lb || !is_ub {
                        // Unreachable: only BV is a default integral bound.
                        trim(&mut marker, K_DEFAULT_NON_CHARS);
                        let fmt = format!("BV row %s but [is_lb, is_ub] = [%1{HIGHSINT_FORMAT}, %1{HIGHSINT_FORMAT}]\n");
                        self.log_user(
                            HighsLogType::Error,
                            &fmt,
                            &[Arg::S(&marker), Arg::I(is_lb as i64), Arg::I(is_ub as i64)],
                        );
                        return Parsekey::Fail;
                    }
                    self.col_integrality[c] = HighsVarType::Integer;
                    self.col_binary[c] = 1;
                    // assert(col_lower == 0): input-reachable (a second BOUNDS
                    // section resets has_lower); compiled out in the reference.
                    self.col_upper[c] = 1.0;
                } else {
                    self.col_binary[c] = 0;
                    if is_lb {
                        self.col_lower[c] = -K_HIGHS_INF;
                    }
                    if is_ub {
                        self.col_upper[c] = K_HIGHS_INF;
                    }
                }
                if is_lb {
                    has_lower[c] = 1;
                }
                if is_ub {
                    has_upper[c] = 1;
                }
                continue;
            }
            let word = first_word(&strline, end_marker);
            let end = first_word_end(&strline, end_marker);
            if word.is_empty() {
                trim(&mut marker, K_DEFAULT_NON_CHARS);
                self.log_user(
                    HighsLogType::Error,
                    "No bound given for %s row \"%s\"\n",
                    &[Arg::S(&bound_type), Arg::S(&marker)],
                );
                return Parsekey::Fail;
            }
            let mut value = 0.0;
            let value_status = word_is_finite_double(&word, &mut value);
            if value_status == K_DOUBLE_STATUS_NAN || value_status == K_DOUBLE_STATUS_ILLEGAL {
                self.log_user(
                    HighsLogType::Error,
                    "Illegal coefficient (%s) for bound on column \"%s\"\n",
                    &[Arg::S(&word), Arg::S(&marker)],
                );
                return Parsekey::Fail;
            }
            if is_integral {
                debug_assert!(is_lb || is_ub || is_semi);
                // `static_cast<HighsInt>(value)`: x86 truncation, the
                // "integer indefinite" value when out of range.
                let i_value = f64_to_highs_int(value);
                let dl = value - i_value as f64;
                if dl != 0.0 {
                    num_fractional_integer_bound += 1;
                    if Self::report_due(num_fractional_integer_bound, &mut report_fractional_integer_bound_frequency) {
                        self.log_user(
                            HighsLogType::Warning,
                            "Bound for LI/UI/SI column \"%s\" is %g: not integer\n",
                            &[Arg::S(&marker), Arg::F(value)],
                        );
                    }
                }
                self.col_integrality[c] = if is_semi { HighsVarType::SemiInteger } else { HighsVarType::Integer };
            } else if is_semi {
                self.col_integrality[c] = HighsVarType::SemiContinuous;
            }
            if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                let spurious = substr_from(&strline, end);
                self.log_user(
                    HighsLogType::Error,
                    "Spurious data \"%s\" at the end of line \"%s\" in the BOUNDS section\n",
                    &[Arg::S(&spurious), Arg::S(&strline)],
                );
                return Parsekey::Fail;
            }
            if is_lb {
                self.col_lower[c] = value;
                has_lower[c] = 1;
            }
            if is_ub {
                self.col_upper[c] = value;
                has_upper[c] = 1;
            }
            self.col_binary[c] = 0;
        }
        self.failure_in_section("BOUNDS")
    }

    /// `parseRanges(file)`.
    fn parse_ranges(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut strline = Vec::new();
        self.has_row_entry_ = vec![0; self.num_row as usize];
        let mut skip = false;
        let mut num_ignored_row_name: usize = 0;
        let mut report_ignored_row_name_frequency: usize = 1;
        let mut num_ignored_duplicate_range: usize = 0;
        let mut report_ignored_duplicate_range_frequency: usize = 1;

        // One (row name, range) pair. Returns false on an illegal value.
        macro_rules! range_entry {
            ($marker:expr, $word:expr) => {{
                match self.rowname2idx.get(&$marker[..]).copied() {
                    None => {
                        num_ignored_row_name += 1;
                        if Self::report_due(num_ignored_row_name, &mut report_ignored_row_name_frequency) {
                            self.log_user(
                                HighsLogType::Warning,
                                "Row name \"%s\" in RANGES section is not defined: ignored\n",
                                &[Arg::S(&$marker)],
                            );
                        }
                        true
                    }
                    Some(rowidx) => {
                        debug_assert!(rowidx < self.num_row);
                        if rowidx < 0 {
                            num_ignored_row_name += 1;
                            if Self::report_due(num_ignored_row_name, &mut report_ignored_row_name_frequency) {
                                self.log_user(
                                    HighsLogType::Warning,
                                    "Row name \"%s\" in RANGES section is not valid: ignored\n",
                                    &[Arg::S(&$marker)],
                                );
                            }
                            true
                        } else {
                            let mut value = 0.0;
                            let value_status = word_is_finite_double(&$word, &mut value);
                            if self.has_row_entry_[rowidx as usize] != 0 {
                                num_ignored_duplicate_range += 1;
                                if Self::report_due(
                                    num_ignored_duplicate_range,
                                    &mut report_ignored_duplicate_range_frequency,
                                ) {
                                    self.log_user(
                                        HighsLogType::Warning,
                                        "Row name \"%s\" in RANGES section has duplicate value %g: ignored\n",
                                        &[Arg::S(&$marker), Arg::F(value)],
                                    );
                                }
                                true
                            } else if value_status == K_DOUBLE_STATUS_NAN
                                || value_status == K_DOUBLE_STATUS_ILLEGAL
                            {
                                self.log_user(
                                    HighsLogType::Error,
                                    "Illegal range (%s) for row \"%s\"\n",
                                    &[Arg::S(&$word), Arg::S(&$marker)],
                                );
                                false
                            } else {
                                self.add_range(value, rowidx);
                                true
                            }
                        }
                    }
                }
            }};
        }

        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut begin, mut end) = (0usize, 0usize);
            let mut word = Vec::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);
            if key != Parsekey::None {
                self.warning_issued_ = num_ignored_row_name > 0 || num_ignored_duplicate_range > 0;
                if self.warning_issued_ {
                    self.log_user(
                        HighsLogType::Warning,
                        "RANGES section: ignored %d undefined/illegal rows and %d duplicate values\n",
                        &[
                            Arg::I(num_ignored_row_name as i32 as i64),
                            Arg::I(num_ignored_duplicate_range as i32 as i64),
                        ],
                    );
                }
                self.log_dev(HighsLogType::Info, "readMPS: Read RANGES  OK\n", &[]);
                return key;
            }
            let marker = first_word(&strline, end);
            let end_marker = first_word_end(&strline, end);
            word = first_word(&strline, end_marker);
            end = first_word_end(&strline, end_marker);
            if word.is_empty() {
                let m = trimmed(marker.clone());
                self.log_user(HighsLogType::Error, "No range given for row \"%s\"\n", &[Arg::S(&m)]);
                return Parsekey::Fail;
            }
            if !range_entry!(marker, word) {
                return Parsekey::Fail;
            }
            if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                let marker = first_word(&strline, end);
                let end_marker = first_word_end(&strline, end);
                word = first_word(&strline, end_marker);
                end = first_word_end(&strline, end_marker);
                if word.is_empty() {
                    let m = trimmed(marker.clone());
                    self.log_user(HighsLogType::Error, "No range given for row \"%s\"\n", &[Arg::S(&m)]);
                    return Parsekey::Fail;
                }
                if !range_entry!(marker, word) {
                    return Parsekey::Fail;
                }
                if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                    let spurious = substr_from(&strline, end);
                    self.log_user(
                        HighsLogType::Error,
                        "Spurious data \"%s\" at the end of line \"%s\" in the RANGES section\n",
                        &[Arg::S(&spurious), Arg::S(&strline)],
                    );
                    return Parsekey::Fail;
                }
            }
        }
        self.failure_in_section("RANGES")
    }

    /// The `addRhs` lambda of `parseRanges`.
    fn add_range(&mut self, val: f64, rowidx: HighsInt) {
        let r = rowidx as usize;
        let t = self.row_type[r];
        if (t == Boundtype::Eq && val < 0.0) || t == Boundtype::Le {
            // assert(row_upper < inf): input-reachable (an infinite RHS);
            // compiled out in the reference.
            self.row_lower[r] = self.row_upper[r] - val.abs();
        } else if (t == Boundtype::Eq && val > 0.0) || t == Boundtype::Ge {
            // assert(row_lower > -inf): as above.
            self.row_upper[r] = self.row_lower[r] + val.abs();
        }
        self.has_row_entry_[r] = 1;
    }

    /// `parseHessian(file, keyword)`.
    fn parse_hessian(&mut self, file: &mut MpsStream, keyword: Parsekey) -> Parsekey {
        debug_assert!(keyword == Parsekey::Quadobj || keyword == Parsekey::Qmatrix);
        let section_name = if keyword == Parsekey::Quadobj { "QUADOBJ" } else { "QMATRIX" };
        self.parse_quad_matrix(file, section_name, QTarget::Objective)
    }

    /// `parseQuadRows(file, keyword)`.
    fn parse_quad_rows(&mut self, file: &mut MpsStream, keyword: Parsekey) -> Parsekey {
        debug_assert!(keyword == Parsekey::Qsection || keyword == Parsekey::Qcmatrix);
        let section_name = if keyword == Parsekey::Qsection { "QSECTION" } else { "QCMATRIX" };
        let mut strline = Vec::new();
        let mut col_name = Vec::new();
        let rowname = first_word(&self.section_args, 0);
        if rowname.is_empty() {
            self.log_user(
                HighsLogType::Error,
                "No row name given in argument of %s\n",
                &[Arg::S(section_name.as_bytes())],
            );
            return Parsekey::Fail;
        }
        let mit = self.rowname2idx.get(&rowname).copied();
        if mit.is_none() || mit == Some(-2) {
            if mit.is_none() {
                self.warning_issued_ = true;
                self.log_user(
                    HighsLogType::Warning,
                    "Row name \"%s\" in %s section is not defined: ignored\n",
                    &[Arg::S(&rowname), Arg::S(section_name.as_bytes())],
                );
            }
            let mut skip = false;
            while self.get_mps_line(file, &mut strline, &mut skip) {
                if skip {
                    continue;
                }
                if self.timeout() {
                    return Parsekey::Timeout;
                }
                let (mut begin, mut end) = (0usize, 0usize);
                let key = self.check_first_word(&strline, &mut begin, &mut end, &mut col_name);
                if key != Parsekey::None {
                    self.log_dev(HighsLogType::Info, "readMPS: Read %s  OK\n", &[Arg::S(section_name.as_bytes())]);
                    return key;
                }
            }
            return self.failure_in_section("QMATRIX/QCMATRIX/QUADOBJ/QSECTION");
        }
        let rowidx = mit.unwrap();
        debug_assert!(rowidx >= -1);
        debug_assert!(rowidx < self.num_row);
        if rowidx >= 0 {
            self.qrows_entries.resize(self.num_row as usize, Vec::new());
        }
        let target = if rowidx == -1 { QTarget::Objective } else { QTarget::Row(rowidx as usize) };
        self.parse_quad_matrix(file, section_name, target)
    }

    fn push_q_entry(&mut self, target: &QTarget, entry: Triplet) {
        match target {
            QTarget::Objective => self.q_entries.push(entry),
            QTarget::Row(r) => self.qrows_entries[*r].push(entry),
        }
    }

    /// `parseQuadMatrix(file, section_name, q_entries)`.
    fn parse_quad_matrix(&mut self, file: &mut MpsStream, section_name: &str, target: QTarget) -> Parsekey {
        let triangular = section_name == "QUADOBJ" || section_name == "QSECTION";
        let mut strline = Vec::new();
        let mut col_name = Vec::new();
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut begin, mut end) = (0usize, 0usize);
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut col_name);
            if key != Parsekey::None {
                self.log_dev(HighsLogType::Info, "readMPS: Read %s OK\n", &[Arg::S(section_name.as_bytes())]);
                return key;
            }
            let colidx = self.get_col_idx(&col_name.clone(), true);
            debug_assert!(colidx >= 0 && colidx < self.num_col);
            for entry in 0..2 {
                let mut row_name = first_word(&strline, end);
                let end_row_name = first_word_end(&strline, end);
                if row_name.is_empty() {
                    break;
                }
                let coeff_name = first_word(&strline, end_row_name);
                let end_coeff_name = first_word_end(&strline, end_row_name);
                if coeff_name.is_empty() {
                    trim(&mut row_name, K_DEFAULT_NON_CHARS);
                    trim(&mut col_name, K_DEFAULT_NON_CHARS);
                    self.log_user(
                        HighsLogType::Error,
                        "%s has no coefficient for entry \"%s\" in column \"%s\"\n",
                        &[Arg::S(section_name.as_bytes()), Arg::S(&row_name), Arg::S(&col_name)],
                    );
                    return Parsekey::Fail;
                }
                let rowidx = self.get_col_idx(&row_name, true);
                debug_assert!(rowidx >= 0 && rowidx < self.num_col);
                let mut coeff = 0.0;
                let value_status = word_is_finite_double(&coeff_name, &mut coeff);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::Error,
                        "Illegal coefficient (%s) for entry \"%s\" in column \"%s\" of Hessian\n",
                        &[Arg::S(&coeff_name), Arg::S(&row_name), Arg::S(&col_name)],
                    );
                    return Parsekey::Fail;
                }
                if coeff != 0.0 {
                    self.push_q_entry(&target, (rowidx, colidx, coeff));
                    if triangular && rowidx != colidx {
                        self.push_q_entry(&target, (colidx, rowidx, coeff));
                    }
                }
                end = end_coeff_name;
                if end == strline.len() {
                    break;
                }
                if entry == 1 {
                    debug_assert!(end < strline.len());
                    let spurious = substr_from(&strline, end);
                    self.log_user(
                        HighsLogType::Error,
                        "Spurious data \"%s\" at the end of line \"%s\" in the QMATRIX/QCMATRIX/QUADOBJ/QSECTION section\n",
                        &[Arg::S(&spurious), Arg::S(&strline)],
                    );
                    return Parsekey::Fail;
                }
            }
        }
        self.failure_in_section("QMATRIX/QCMATRIX/QUADOBJ/QSECTION")
    }

    /// `parseCones(file)`.
    fn parse_cones(&mut self, file: &mut MpsStream) -> Parsekey {
        let mut end: usize = 0;
        let conename = first_word(&self.section_args, end);
        end = first_word_end(&self.section_args, end);
        if conename.is_empty() {
            self.log_user(HighsLogType::Error, "Cone name missing in CSECTION\n", &[]);
            return Parsekey::Fail;
        }
        let secondarg = first_word(&self.section_args, end);
        end = first_word_end(&self.section_args, end);
        let thirdarg = first_word(&self.section_args, end);
        end = first_word_end(&self.section_args, end);
        let mut coneparam = b"0.0".to_vec();
        let mut conetypestr;
        if thirdarg.is_empty() {
            conetypestr = secondarg;
        } else {
            coneparam = secondarg;
            conetypestr = thirdarg;
        }
        if conetypestr.is_empty() {
            trim(&mut self.section_args, K_DEFAULT_NON_CHARS);
            self.log_user(HighsLogType::Error, "Cone type missing in CSECTION %s\n", &[Arg::S(&self.section_args)]);
            return Parsekey::Fail;
        }
        let conetype = match &conetypestr[..] {
            b"ZERO" => ConeType::Zero,
            b"QUAD" => ConeType::Quad,
            b"RQUAD" => ConeType::RQuad,
            b"PEXP" => ConeType::PExp,
            b"PPOW" => ConeType::PPow,
            b"DEXP" => ConeType::DExp,
            b"DPOW" => ConeType::DPow,
            _ => {
                trim(&mut conetypestr, K_DEFAULT_NON_CHARS);
                self.log_user(HighsLogType::Error, "Unrecognized cone type %s\n", &[Arg::S(&conetypestr)]);
                return Parsekey::Fail;
            }
        };
        self.cone_name.push(conename);
        self.cone_type.push(conetype);
        self.cone_param.push(c_atof(&coneparam));
        self.cone_entries.push(Vec::new());
        let mut strline = Vec::new();
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let mut begin = 0usize;
            let mut colname = Vec::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut colname);
            if key != Parsekey::None {
                self.log_dev(HighsLogType::Info, "readMPS: Read CSECTION OK\n", &[]);
                return key;
            }
            let colidx = self.get_col_idx(&colname, true);
            debug_assert!(colidx >= 0 && colidx < self.num_col);
            self.cone_entries.last_mut().unwrap().push(colidx);
        }
        self.failure_in_section("CONES")
    }

    /// `parseSos(file, keyword)`.
    fn parse_sos(&mut self, file: &mut MpsStream, keyword: Parsekey) -> Parsekey {
        let mut strline = Vec::new();
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::Timeout;
            }
            let (mut begin, mut end) = (0usize, 0usize);
            let mut word = Vec::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);
            if key != Parsekey::None {
                self.log_dev(HighsLogType::Info, "readMPS: Read SETS    OK\n", &[]);
                return key;
            }
            if word == b"S1" || word == b"S2" {
                let sosname = first_word(&strline, end);
                if sosname.is_empty() {
                    self.log_user(HighsLogType::Error, "No name given for SOS\n", &[]);
                    return Parsekey::Fail;
                }
                self.sos_type.push(if word[1] == b'1' { 1 } else { 2 });
                self.sos_name.push(sosname);
                self.sos_entries.push(Vec::new());
                continue;
            }
            if self.sos_entries.is_empty() {
                trim(&mut strline, K_DEFAULT_NON_CHARS);
                self.log_user(
                    HighsLogType::Error,
                    "SOS type specification missing before %s.\n",
                    &[Arg::S(&strline)],
                );
                return Parsekey::Fail;
            }
            let colname;
            if keyword == Parsekey::Sos {
                colname = word.clone();
            } else {
                if word != *self.sos_name.last().unwrap() {
                    trim(&mut word, K_DEFAULT_NON_CHARS);
                    let last = self.sos_name.last().unwrap().clone();
                    self.log_user(
                        HighsLogType::Error,
                        "SOS specification for SOS %s mixed with SOS %s. This is currently not supported.\n",
                        &[Arg::S(&last), Arg::S(&word)],
                    );
                    return Parsekey::Fail;
                }
                if is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                    trim(&mut strline, K_DEFAULT_NON_CHARS);
                    self.log_user(
                        HighsLogType::Error,
                        "Missing variable in SOS specification line %s.\n",
                        &[Arg::S(&strline)],
                    );
                    return Parsekey::Fail;
                }
                colname = first_word(&strline, end);
                end = first_word_end(&strline, end);
            }
            let colidx = self.get_col_idx(&colname, true);
            debug_assert!(colidx >= 0 && colidx < self.num_col);
            let mut weight = 0.0;
            if !is_end(&strline, end, K_DEFAULT_NON_CHARS) {
                word = first_word(&strline, end);
                let value_status = word_is_finite_double(&word, &mut weight);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::Error,
                        "Illegal SOS weight (%s) for column \"%s\"\n",
                        &[Arg::S(&word), Arg::S(&colname)],
                    );
                    return Parsekey::Fail;
                }
            }
            self.sos_entries.last_mut().unwrap().push((colidx, weight));
        }
        self.failure_in_section("SOS")
    }

    /// `allZeroed(value)`.
    pub fn all_zeroed(&self, value: &[f64]) -> bool {
        for i_row in 0..self.num_row.max(0) as usize {
            if value[i_row] != 0.0 {
                return false;
            }
        }
        true
    }
}
