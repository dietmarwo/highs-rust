//! Port of `highs/io/HMPSIO.{h,cpp}`: the fixed-format MPS reader
//! (`readMps`, `load_mpsLine`, `failureInSection`) and the MPS writer
//! (`writeModelAsMps`, `writeMps`).
//!
//! The reader works on a 128-byte line buffer that persists across lines and
//! is filled by `std::istream::get(char*, 128)` and `getline(char*, 1)`;
//! `CStream` reproduces libstdc++'s semantics of those two calls (state
//! bits, the 127-character split of long lines). Names are 8-byte fields
//! reinterpreted as doubles and kept in `std::map<double, int>`.
//!
//! Domain (hazard H21 in PLAN.md): the original reads bytes beyond the
//! current line in three cases: a data line whose padded length is 40–48
//! (the second name/value pair), a `'MARKER` field whose scan start (the
//! character value at column 22) has no closing quote after it, and NUL
//! bytes in the input (which can also make it loop forever). Those bytes
//! are left over from earlier lines or are uninitialised stack memory, so
//! the original's result is not defined by the file. The port starts from a
//! zeroed buffer; it matches the original on every file in the domain, and
//! the gate checks only such files (`tests/phase4.rs`, `fixed_in_domain`).

use std::collections::BTreeMap;
use std::os::unix::ffi::OsStrExt;

use crate::cxx::cast::f64_to_highs_int;
use crate::cxx::cstdlib::c_atof;
use crate::cxx::printf::{format_bytes, Arg};
use crate::io::highs_io::highs_bool_to_string;
use crate::lp_data::highs_model_utils::{find_model_objective_name, max_name_length, max_name_length_of};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;
use crate::util::highs_utils::highs_is_infinity;
use crate::io::filereader::FilereaderRetcode;
use crate::io::highs_io::{highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HighsLogType, HighsVarType, ObjSense, K_HIGHS_INF};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::{K_KEEP_N_ROWS_DELETE_ENTRIES, K_KEEP_N_ROWS_DELETE_ROWS};
use crate::model::highs_hessian::HighsHessian;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::stringutil::{trim, K_DEFAULT_NON_CHARS};

pub const MPS_ROW_TY_N: HighsInt = 0;
pub const MPS_ROW_TY_E: HighsInt = 1;
pub const MPS_ROW_TY_L: HighsInt = 2;
pub const MPS_ROW_TY_G: HighsInt = 3;
pub const FIELD_1_START: usize = 1;
pub const FIELD_1_WIDTH: usize = 2;
pub const FIELD_2_START: usize = 4;
pub const FIELD_2_WIDTH: usize = 8;
pub const FIELD_3_START: usize = 14;
pub const FIELD_3_WIDTH: usize = 8;
pub const FIELD_4_START: usize = 24;
pub const FIELD_4_WIDTH: usize = 12;
pub const FIELD_5_START: usize = 39;
pub const FIELD_5_WIDTH: usize = 8;
pub const FIELD_6_START: usize = 49;
pub const FIELD_6_WIDTH: usize = 12;

const LMAX: usize = 128;

/// An `std::ifstream` read through `get(char*, n)` and `getline(char*, n)`
/// with libstdc++'s state bits (the file is read whole first; the byte
/// sequence seen is the same).
pub struct CStream {
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    fail: bool,
    /// zlib: delivery stopped at the end of `buf` with a zstr exception.
    error: bool,
}

impl CStream {
    pub fn new(buf: Vec<u8>) -> Self {
        CStream { buf, pos: 0, eof: false, fail: false, error: false }
    }

    fn good(&self) -> bool {
        !self.eof && !self.fail
    }

    /// `sgetc()`: the next byte, or `None` at the end.
    ///
    /// Hazard H26: when zstr throws there, the stream (opened with `open()`,
    /// so without exceptions) goes bad, `load_mpsLine` clears it, and the
    /// next read throws again: the original loops forever. Corrupt
    /// compressed input is outside the fixed-format reader's domain.
    fn peek(&self) -> Option<u8> {
        if self.pos >= self.buf.len() && self.error {
            panic!("corrupt compressed input reached by the fixed-format MPS reader: the original loops forever (H26)");
        }
        self.buf.get(self.pos).copied()
    }

    /// `get(s, n)` (delimiter `'\n'`): at most `n - 1` bytes, stopping
    /// before the delimiter, then a NUL. Sets eofbit when the end is seen,
    /// failbit when nothing was extracted or the stream was not good.
    fn get(&mut self, s: &mut [u8; LMAX], n: usize) {
        let mut gcount = 0usize;
        let (mut err_eof, mut err_fail) = (false, false);
        if self.good() {
            let mut c = self.peek();
            while gcount + 1 < n && c.is_some() && c != Some(b'\n') {
                s[gcount] = c.unwrap();
                gcount += 1;
                self.pos += 1;
                c = self.peek();
            }
            if c.is_none() {
                err_eof = true;
            }
        } else {
            err_fail = true; // the sentry fails
        }
        if n > 0 {
            s[gcount] = 0;
        }
        if gcount == 0 {
            err_fail = true;
        }
        self.eof |= err_eof;
        self.fail |= err_fail;
    }

    /// `getline(s, 1)`: consumes a `'\n'` if it is next; otherwise sets
    /// eofbit (at the end) or failbit.
    fn getline1(&mut self) {
        let mut gcount = 0usize;
        let (mut err_eof, mut err_fail) = (false, false);
        if self.good() {
            match self.peek() {
                None => err_eof = true,
                Some(b'\n') => {
                    self.pos += 1;
                    gcount += 1;
                }
                Some(_) => err_fail = true,
            }
        } else {
            err_fail = true;
        }
        if gcount == 0 {
            err_fail = true;
        }
        self.eof |= err_eof;
        self.fail |= err_fail;
    }

    /// `clear()`.
    fn clear(&mut self) {
        self.eof = false;
        self.fail = false;
    }
}

/// C `isspace` in the "C" locale (bytes above 127 are not spaces).
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `memcpy(&d, p, 8)`: eight name bytes as a double.
fn name_as_double(b: &[u8]) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    f64::from_ne_bytes(a)
}

/// The text of the buffer up to its first NUL (`%s` of `line`).
fn c_str(b: &[u8]) -> &[u8] {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    &b[..end]
}

/// A `std::map<double, int>` key: ordered by `<` on doubles. Keys from
/// in-domain files are never NaN.
#[derive(Clone, Copy, Debug)]
struct Key(f64);
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).expect("a name that is not a NaN pattern")
    }
}

/// `map[key]`: the value, inserting 0 when absent.
fn map_index(map: &mut BTreeMap<Key, i32>, key: f64) -> i32 {
    *map.entry(Key(key)).or_insert(0)
}

/// `load_mpsLine(file, integerVar, lmax, line, flag, data)`.
pub fn load_mps_line(
    file: &mut CStream,
    integer_var: &mut HighsVarType,
    lmax: usize,
    line: &mut [u8; LMAX],
    flag: &mut [u8; 2],
    data: &mut [f64; 3],
) -> bool {
    const F1: usize = 1;
    const F2: usize = 4;
    const F3: usize = 14;
    const F4: usize = 24;
    const F5: usize = 39;
    const F6: usize = 49;
    if flag[1] != 0 {
        flag[1] = 0;
        data[2] = name_as_double(&line[F5..]);
        data[0] = c_atof(&line[F6..]);
        return true;
    }
    loop {
        line[0] = 0;
        file.get(line, lmax);
        if line[0] == 0 {
            if file.eof {
                return false;
            }
            file.clear();
        }
        let mut lcnt: i64 = c_str(&line[..]).len() as i64 - 1;
        if lcnt + 1 < lmax as i64 - 1 {
            file.getline1();
        }
        while lcnt >= 0 && c_isspace(line[lcnt as usize]) {
            lcnt -= 1;
        }
        if lcnt <= 0 || line[0] == b'*' {
            continue;
        }
        let mut l = (lcnt + 1) as usize;
        while l < F4 {
            line[l] = b' ';
            l += 1;
        }
        if l == F4 {
            line[l] = b'0';
            l += 1;
        }
        line[l] = 0;
        if line[0] != b' ' {
            flag[0] = line[0];
            return false;
        }
        if line[F3] == b'\''
            && line[F3 + 1] == b'M'
            && line[F3 + 2] == b'A'
            && line[F3 + 3] == b'R'
            && line[F3 + 4] == b'K'
            && line[F3 + 5] == b'E'
            && line[F3 + 6] == b'R'
        {
            // `HighsInt cnter = line[F3 + 8];`: the scan starts at the
            // character *value* found at column 22 (a blank gives 32).
            let mut cnter = line[F3 + 8] as i8 as i64 as usize;
            while line[cnter] != b'\'' {
                cnter += 1;
            }
            if line[cnter + 1] == b'I'
                && line[cnter + 2] == b'N'
                && line[cnter + 3] == b'T'
                && line[cnter + 4] == b'O'
                && line[cnter + 5] == b'R'
                && line[cnter + 6] == b'G'
            {
                *integer_var = HighsVarType::Integer;
            } else if line[cnter + 1] == b'I'
                && line[cnter + 2] == b'N'
                && line[cnter + 3] == b'T'
                && line[cnter + 4] == b'E'
                && line[cnter + 5] == b'N'
                && line[cnter + 6] == b'D'
            {
                *integer_var = HighsVarType::Continuous;
            }
            continue;
        }
        flag[0] = if line[F1 + 1] == b' ' { line[F1] } else { line[F1 + 1] };
        data[1] = name_as_double(&line[F2..]);
        data[2] = name_as_double(&line[F3..]);
        data[0] = c_atof(&line[F4..]);
        if l > F5 {
            flag[1] = 1;
        }
        break;
    }
    true
}

/// `failureInSection(log_options, section)`.
pub fn failure_in_section(log_options: &HighsLogOptions, section: &[u8]) -> FilereaderRetcode {
    highs_log_user(
        log_options,
        HighsLogType::Error,
        "Anomalous exit when parsing %s section of fixed format MPS file\n",
        &[Arg::S(section)],
    );
    FilereaderRetcode::ParserError
}

/// `std::string(&line[start], &line[start] + width)`.
fn field(line: &[u8; LMAX], start: usize, width: usize) -> Vec<u8> {
    line[start..start + width].to_vec()
}

/// `readMps(...)`. The original takes references to the fields of `lp`
/// and of the Hessian; here they are reached through `lp` and `hessian`,
/// which are written in the same order. As in the original, the matrix
/// index and value vectors, the integrality vector and the Hessian index and
/// value vectors are appended to, not cleared first.
#[allow(clippy::too_many_arguments)]
pub fn read_mps(
    log_options: &HighsLogOptions,
    filename: &[u8],
    mx_num_row: HighsInt,
    mx_num_col: HighsInt,
    lp: &mut HighsLp,
    hessian: &mut HighsHessian,
    warning_issued: &mut bool,
    keep_n_rows: HighsInt,
) -> FilereaderRetcode {
    *warning_issued = false;
    lp.num_row_ = 0;
    lp.num_col_ = 0;
    hessian.dim_ = 0;
    lp.cost_row_location_ = -1;
    lp.offset_ = 0.0;
    lp.sense_ = ObjSense::Minimize;
    lp.objective_name_.clear();
    lp.a_matrix_.start_.clear();
    highs_log_dev(log_options, HighsLogType::Info, "readMPS: Trying to open file %s\n", &[Arg::S(filename)]);
    let mut file = match crate::io::zstr::open_input(filename, 1 << 20) {
        Ok(input) => {
            let mut f = CStream::new(input.data);
            f.error = input.error.is_some();
            f
        }
        Err(crate::io::zstr::OpenError::Plain) => {
            highs_log_dev(log_options, HighsLogType::Info, "readMPS: Not opened file OK\n", &[]);
            return FilereaderRetcode::FileNotFound;
        }
        Err(crate::io::zstr::OpenError::Strict(what)) => {
            highs_log_dev(log_options, HighsLogType::Info, &String::from_utf8_lossy(&what), &[]);
            return FilereaderRetcode::FileNotFound;
        }
    };
    highs_log_dev(log_options, HighsLogType::Info, "readMPS: Opened file  OK\n", &[]);
    let mut line = [0u8; LMAX];
    let mut flag = [0u8; 2];
    let mut data = [0f64; 3];
    let mut num_alien_entries: HighsInt = 0;
    let mut integer_col = HighsVarType::Continuous;
    let lmax = LMAX;
    load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data);
    highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read NAME    OK\n", &[]);
    load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data);
    if flag[0] == b'O' {
        load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data);
        let sense = &line[2..5];
        if sense == b"MAX" {
            lp.sense_ = ObjSense::Maximize;
        } else if sense == b"MIN" {
            lp.sense_ = ObjSense::Minimize;
        } else {
            return failure_in_section(log_options, b"OBJSENSE");
        }
        highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read OBJSENSE OK\n", &[]);
        load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data);
    }
    lp.row_names_.clear();
    lp.col_names_.clear();
    let mut row_type: Vec<u8> = Vec::new();
    let mut row_index: BTreeMap<Key, i32> = BTreeMap::new();
    let mut obj_name: f64 = 0.0;
    while load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data) {
        if flag[0] == b'N' && (obj_name == 0.0 || keep_n_rows == K_KEEP_N_ROWS_DELETE_ROWS) {
            if obj_name == 0.0 {
                obj_name = data[1];
                let mut name = field(&line, 4, 8);
                trim(&mut name, K_DEFAULT_NON_CHARS);
                lp.objective_name_ = name;
                lp.cost_row_location_ = lp.num_row_;
            }
        } else {
            if mx_num_row > 0 && lp.num_row_ >= mx_num_row {
                return failure_in_section(log_options, b"ROWS");
            }
            row_type.push(flag[0]);
            lp.num_row_ += 1;
            row_index.insert(Key(data[1]), lp.num_row_ as i32);
            let mut name = field(&line, 4, 8);
            trim(&mut name, K_DEFAULT_NON_CHARS);
            lp.row_names_.push(name);
        }
    }
    highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read ROWS    OK\n", &[]);
    if obj_name == 0.0 {
        highs_log_user(log_options, HighsLogType::Info, "No objective row found\n", &[]);
    }

    let mut col_index: BTreeMap<Key, i32> = BTreeMap::new();
    let mut last_name: f64 = 0.0;
    let mut save_flag1: HighsInt = 0;
    let alien_name = |line: &[u8; LMAX], save_flag1: HighsInt| -> Vec<u8> {
        if save_flag1 == 0 {
            field(line, FIELD_3_START, FIELD_3_WIDTH)
        } else {
            field(line, FIELD_5_START, FIELD_5_WIDTH)
        }
    };
    while load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data) {
        let _ = map_index(&mut row_index, data[2]);
        if last_name != data[1] {
            if mx_num_col > 0 && lp.num_col_ >= mx_num_col {
                return failure_in_section(log_options, b"COLUMNS");
            }
            last_name = data[1];
            lp.num_col_ += 1;
            col_index.insert(Key(data[1]), lp.num_col_ as i32);
            lp.col_cost_.push(0.0);
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
            lp.integrality_.push(integer_col);
            let mut name = field(&line, FIELD_2_START, FIELD_2_WIDTH);
            trim(&mut name, K_DEFAULT_NON_CHARS);
            lp.col_names_.push(name);
        }
        if data[2] == obj_name {
            *lp.col_cost_.last_mut().unwrap() = data[0];
        } else if data[0] != 0.0 {
            let i_row = map_index(&mut row_index, data[2]) - 1;
            if i_row >= 0 {
                if row_type[i_row as usize] != b'N' || keep_n_rows != K_KEEP_N_ROWS_DELETE_ENTRIES {
                    lp.a_matrix_.index_.push(i_row as HighsInt);
                    lp.a_matrix_.value_.push(data[0]);
                }
            } else {
                let name = alien_name(&line, save_flag1);
                num_alien_entries += 1;
                highs_log_dev(
                    log_options,
                    HighsLogType::Info,
                    "COLUMNS section contains row %-8s not in ROWS    section, line: %s\n",
                    &[Arg::S(&name), Arg::S(c_str(&line))],
                );
            }
        } else {
            highs_log_user(log_options, HighsLogType::Error, "COLUMNS section line contains no row name\n", &[]);
            return failure_in_section(log_options, b"COLUMNS");
        }
        save_flag1 = flag[1] as HighsInt;
    }
    lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    // The original's literals, with `HIGHSINT_FORMAT` spliced in.
    let alien_rows = |section: &str| {
        format!("{section} section entries contain %8{HIGHSINT_FORMAT} with row not in ROWS    section: ignored\n")
    };
    if num_alien_entries != 0 {
        *warning_issued = true;
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            &alien_rows("COLUMNS"),
            &[Arg::I(num_alien_entries as i64)],
        );
    }
    highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read COLUMNS OK\n", &[]);
    let mut last_section_read: &[u8] = b"COLUMNS";
    num_alien_entries = 0;
    let num_row = lp.num_row_ as usize;
    let mut rhs: Vec<f64> = vec![0.0; num_row];
    save_flag1 = 0;
    let mut num_rhs_read: HighsInt = 0;
    while load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data) {
        num_rhs_read += 1;
        if data[2] != obj_name {
            let i_row = map_index(&mut row_index, data[2]) - 1;
            if i_row >= 0 {
                rhs[i_row as usize] = data[0];
            } else {
                let name = alien_name(&line, save_flag1);
                num_alien_entries += 1;
                highs_log_user(
                    log_options,
                    HighsLogType::Info,
                    "RHS     section contains row %-8s not in ROWS    section, line: %s\n",
                    &[Arg::S(&name), Arg::S(c_str(&line))],
                );
            }
        } else {
            highs_log_dev(
                log_options,
                HighsLogType::Info,
                "Using RHS value of %g for N-row in MPS file as negated objective offset\n",
                &[Arg::F(data[0])],
            );
            lp.offset_ = -data[0];
        }
        save_flag1 = flag[1] as HighsInt;
    }
    if num_alien_entries != 0 {
        *warning_issued = true;
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            &alien_rows("RHS    "),
            &[Arg::I(num_alien_entries as i64)],
        );
    }
    if num_rhs_read != 0 {
        highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read RHS     OK\n", &[]);
        last_section_read = b"RHS";
    }
    lp.row_lower_.resize(num_row, 0.0);
    lp.row_upper_.resize(num_row, 0.0);
    for i_row in 0..num_row {
        match row_type[i_row] {
            b'L' => {
                lp.row_lower_[i_row] = -K_HIGHS_INF;
                lp.row_upper_[i_row] = rhs[i_row];
            }
            b'G' => {
                lp.row_lower_[i_row] = rhs[i_row];
                lp.row_upper_[i_row] = K_HIGHS_INF;
            }
            b'E' => {
                lp.row_lower_[i_row] = rhs[i_row];
                lp.row_upper_[i_row] = rhs[i_row];
            }
            b'N' => {
                lp.row_lower_[i_row] = -K_HIGHS_INF;
                lp.row_upper_[i_row] = K_HIGHS_INF;
            }
            _ => {}
        }
    }
    if flag[0] == b'R' {
        num_alien_entries = 0;
        save_flag1 = 0;
        let mut num_ranges_read: HighsInt = 0;
        while load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data) {
            num_ranges_read += 1;
            let i_row = map_index(&mut row_index, data[2]) - 1;
            if i_row >= 0 {
                let r = i_row as usize;
                if row_type[r] == b'L' || (row_type[r] == b'E' && data[0] < 0.0) {
                    lp.row_lower_[r] = rhs[r] - data[0].abs();
                    lp.row_upper_[r] = rhs[r];
                } else {
                    lp.row_upper_[r] = rhs[r] + data[0].abs();
                    lp.row_lower_[r] = rhs[r];
                }
                row_type[r] = b'X';
            } else {
                let name = alien_name(&line, save_flag1);
                num_alien_entries += 1;
                highs_log_dev(
                    log_options,
                    HighsLogType::Info,
                    "RANGES  section contains row %-8s not in ROWS    section, line: %s\n",
                    &[Arg::S(&name), Arg::S(c_str(&line))],
                );
            }
            save_flag1 = flag[1] as HighsInt;
        }
        if num_alien_entries != 0 {
            *warning_issued = true;
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                &alien_rows("RANGES "),
                &[Arg::I(num_alien_entries as i64)],
            );
        }
        if num_ranges_read != 0 {
            highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read RANGES  OK\n", &[]);
            last_section_read = b"RANGES";
        }
    }
    let num_col = lp.num_col_ as usize;
    lp.col_lower_ = vec![0.0; num_col];
    lp.col_upper_ = vec![K_HIGHS_INF; num_col];
    if flag[0] == b'B' {
        last_section_read = b"BOUNDS";
        let mut num_bounds_read: HighsInt = 0;
        num_alien_entries = 0;
        while load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data) {
            num_bounds_read += 1;
            let i_col = map_index(&mut col_index, data[2]) - 1;
            if i_col >= 0 {
                let c = i_col as usize;
                match flag[0] {
                    b'O' => lp.col_lower_[c] = data[0],
                    b'I' => lp.col_lower_[c] = -K_HIGHS_INF,
                    b'L' => lp.col_upper_[c] = K_HIGHS_INF,
                    b'X' => {
                        lp.col_lower_[c] = data[0];
                        lp.col_upper_[c] = data[0];
                    }
                    b'R' => {
                        lp.col_lower_[c] = -K_HIGHS_INF;
                        lp.col_upper_[c] = K_HIGHS_INF;
                    }
                    b'P' => {
                        lp.col_upper_[c] = data[0];
                        if lp.col_lower_[c] == 0.0 && data[0] < 0.0 {
                            lp.col_lower_[c] = -K_HIGHS_INF;
                        }
                    }
                    _ => {}
                }
            } else {
                let name = field(&line, FIELD_3_START, FIELD_3_WIDTH);
                num_alien_entries += 1;
                highs_log_dev(
                    log_options,
                    HighsLogType::Info,
                    "BOUNDS  section contains col %-8s not in COLUMNS section, line: %s\n",
                    &[Arg::S(&name), Arg::S(c_str(&line))],
                );
            }
        }
        if num_alien_entries != 0 {
            *warning_issued = true;
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                &format!("BOUNDS  section entries contain %8{HIGHSINT_FORMAT} with col not in COLUMNS section: ignored\n"),
                &[Arg::I(num_alien_entries as i64)],
            );
        }
        if num_bounds_read != 0 {
            highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read BOUNDS  OK\n", &[]);
        }
    }
    if flag[0] == b'Q' {
        last_section_read = b"QUADOBJ/QSECTION";
        *warning_issued = true;
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "Quadratic section: under development. Assumes QUADOBJ/QSECTION section\n",
            &[],
        );
        hessian.dim_ = lp.num_col_;
        let mut hessian_nz: HighsInt = 0;
        let mut previous_col: HighsInt = -1;
        let mut has_diagonal = false;
        hessian.start_.clear();
        while load_mps_line(&mut file, &mut integer_col, lmax, &mut line, &mut flag, &mut data) {
            let i_col0 = (map_index(&mut col_index, data[1]) - 1) as HighsInt;
            let i_col1 = (map_index(&mut col_index, data[2]) - 1) as HighsInt;
            let value = data[0];
            if i_col0 != previous_col {
                if i_col0 < previous_col {
                    return failure_in_section(log_options, last_section_read);
                } else if i_col0 > previous_col {
                    if previous_col >= 0 && !has_diagonal {
                        return failure_in_section(log_options, last_section_read);
                    }
                    let mut i_col = previous_col + 1;
                    while i_col < i_col0 {
                        hessian.start_.push(hessian_nz);
                        i_col += 1;
                    }
                    hessian.start_.push(hessian_nz);
                    previous_col = i_col0;
                    has_diagonal = false;
                }
            }
            if i_col1 < i_col0 {
                return failure_in_section(log_options, last_section_read);
            }
            if i_col1 == i_col0 {
                has_diagonal = true;
            }
            if value != 0.0 {
                hessian.index_.push(i_col1);
                hessian.value_.push(value);
                hessian_nz += 1;
            }
        }
        let mut i_col = previous_col + 1;
        while i_col < lp.num_col_ {
            hessian.start_.push(hessian_nz);
            i_col += 1;
        }
        hessian.start_.push(hessian_nz);
    }
    let mut num_int: HighsInt = 0;
    for i_col in 0..num_col {
        if lp.integrality_[i_col] == HighsVarType::Integer {
            num_int += 1;
            if lp.col_upper_[i_col] >= K_HIGHS_INF {
                lp.col_upper_[i_col] = 1.0;
            }
        }
    }
    let read_endata = flag[0] == b'E';
    if num_int == 0 {
        lp.integrality_.clear();
    }
    if read_endata {
        highs_log_dev(log_options, HighsLogType::Info, "readMPS: Read ENDATA  OK\n", &[]);
        let fmt = format!(
            "readMPS: Model has %{HIGHSINT_FORMAT} rows and %{HIGHSINT_FORMAT} columns with %{HIGHSINT_FORMAT} integer\n"
        );
        highs_log_dev(
            log_options,
            HighsLogType::Info,
            &fmt,
            &[Arg::I(lp.num_row_ as i64), Arg::I(lp.num_col_ as i64), Arg::I(num_int as i64)],
        );
    } else {
        return failure_in_section(log_options, last_section_read);
    }
    FilereaderRetcode::Ok
}

// ------------------------------------------------------------------ writer --

/// `writeModelAsMps(options, filename, model, free_format)`.
pub fn write_model_as_mps(options: &HighsOptions, filename: &[u8], model: &HighsModel, free_format: bool) -> HighsStatus {
    let mut warning_found = false;
    let lp = &model.lp_;
    // `assert(ok_names)` is input-reachable (R10); the check that follows
    // it is what the reference executes.
    if !lp.ok_names() {
        return HighsStatus::Error;
    }
    let hessian = &model.hessian_;
    let max_len = max_name_length(lp);
    let mut use_free_format = free_format;
    if !free_format && max_len > 8 {
        let fmt = format!("Maximum name length is %{HIGHSINT_FORMAT} so using free format rather than fixed format\n");
        highs_log_user(&options.log_options, HighsLogType::Warning, &fmt, &[Arg::I(max_len as i64)]);
        use_free_format = true;
        warning_found = true;
    }
    let local_objective_name = find_model_objective_name(lp, Some(hessian));
    let write_status = write_mps(&options.log_options, filename, model, &local_objective_name, use_free_format);
    if write_status == HighsStatus::Ok && warning_found {
        return HighsStatus::Warning;
    }
    write_status
}

/// `writeMps(log_options, filename, ...)`, with the LP and Hessian fields
/// taken from `model` and the objective name given.
///
/// Hazard H24: `noCostZeroColumn` reads `q_value[q_start[c_n]]` for a
/// zero-cost column without matrix entries in a QP; for a trailing column
/// with no Hessian entries that index is one past the end (undefined in
/// the original). The port reads it as 0.
pub fn write_mps(
    log_options: &HighsLogOptions,
    filename: &[u8],
    model: &HighsModel,
    objective_name: &[u8],
    use_free_format: bool,
) -> HighsStatus {
    let lp = &model.lp_;
    let h = &model.hessian_;
    let (num_row, num_col, q_dim) = (lp.num_row_, lp.num_col_, h.dim_);
    let sense = lp.sense_;
    let offset = lp.offset_;
    let (col_cost, col_lower, col_upper) = (&lp.col_cost_, &lp.col_lower_, &lp.col_upper_);
    let (row_lower, row_upper) = (&lp.row_lower_, &lp.row_upper_);
    let (a_start, a_index, a_value) = (&lp.a_matrix_.start_, &lp.a_matrix_.index_, &lp.a_matrix_.value_);
    let (q_start, q_index, q_value) = (&h.start_, &h.index_, &h.value_);
    let integrality = &lp.integrality_;
    let (col_names, row_names) = (&lp.col_names_, &lp.row_names_);
    let mut num_no_cost_zero_columns: HighsInt = 0;
    let mut num_no_cost_zero_columns_in_bounds_section: HighsInt = 0;
    highs_log_dev(log_options, HighsLogType::Info, "writeMPS: Trying to open file %s\n", &[Arg::S(filename)]);
    let name_len = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
    let path = std::ffi::OsStr::from_bytes(&filename[..name_len]);
    let mut file = match std::fs::File::create(path) {
        Ok(f) => f,
        Err(_) => {
            highs_log_user(log_options, HighsLogType::Error, "Cannot open file %s\n", &[Arg::S(filename)]);
            return HighsStatus::Error;
        }
    };
    highs_log_dev(log_options, HighsLogType::Info, "writeMPS: Opened file  OK\n", &[]);
    let max_len = crate::cxx::max(max_name_length_of(col_names), max_name_length_of(row_names));
    if !use_free_format && max_len > 8 {
        let fmt = format!("Cannot write fixed MPS with names of length (up to) %{HIGHSINT_FORMAT}\n");
        highs_log_user(log_options, HighsLogType::Error, &fmt, &[Arg::I(max_len as i64)]);
        return HighsStatus::Error;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut put = |fmt: &str, args: &[Arg]| out.extend_from_slice(&format_bytes(fmt, args));
    let nr = num_row.max(0) as usize;
    let nc = num_col.max(0) as usize;
    let mut r_ty: Vec<HighsInt> = vec![0; nr];
    let mut rhs: Vec<f64> = vec![0.0; nr];
    let mut ranges: Vec<f64> = vec![0.0; nr];
    let mut have_rhs = false;
    let mut have_ranges = false;
    let mut have_bounds = false;
    for r in 0..nr {
        if row_lower[r] == row_upper[r] {
            r_ty[r] = MPS_ROW_TY_E;
            rhs[r] = row_lower[r];
        } else if !highs_is_infinity(row_upper[r]) {
            r_ty[r] = MPS_ROW_TY_L;
            rhs[r] = row_upper[r];
            if !highs_is_infinity(-row_lower[r]) {
                ranges[r] = row_upper[r] - row_lower[r];
            }
        } else if !highs_is_infinity(-row_lower[r]) {
            r_ty[r] = MPS_ROW_TY_G;
            rhs[r] = row_lower[r];
        } else {
            r_ty[r] = MPS_ROW_TY_N;
            rhs[r] = 0.0;
        }
    }
    if rhs.iter().any(|&v| v != 0.0) {
        have_rhs = true;
    }
    if offset != 0.0 {
        have_rhs = true;
    }
    if ranges.iter().any(|&v| v != 0.0) {
        have_ranges = true;
    }
    let is_discrete = |t: HighsVarType| {
        t == HighsVarType::Integer || t == HighsVarType::SemiContinuous || t == HighsVarType::SemiInteger
    };
    let mut have_int = false;
    if !integrality.is_empty() {
        for c in 0..nc {
            if is_discrete(integrality[c]) {
                have_int = true;
                break;
            }
        }
    }
    for c in 0..nc {
        if col_lower[c] != 0.0 {
            have_bounds = true;
            break;
        }
        let discrete = have_int && is_discrete(integrality[c]);
        if !highs_is_infinity(col_upper[c]) || discrete {
            have_bounds = true;
            break;
        }
    }
    highs_log_dev(
        log_options,
        HighsLogType::Info,
        "Model: RHS =     %s\n       RANGES =  %s\n       BOUNDS =  %s\n",
        &[
            Arg::S(highs_bool_to_string(have_rhs, 2).as_bytes()),
            Arg::S(highs_bool_to_string(have_ranges, 2).as_bytes()),
            Arg::S(highs_bool_to_string(have_bounds, 2).as_bytes()),
        ],
    );
    put("NAME        %s\n", &[Arg::S(&lp.model_name_)]);
    const USE_OBJSENSE: bool = true;
    let use_sense: HighsInt = if USE_OBJSENSE { 1 } else { sense as i32 as HighsInt };
    if sense == ObjSense::Maximize {
        put("OBJSENSE\n  MAX\n", &[]);
    }
    put("ROWS\n", &[]);
    put(" N  %-8s\n", &[Arg::S(objective_name)]);
    for r in 0..nr {
        let fmt = match r_ty[r] {
            MPS_ROW_TY_E => " E  %-8s\n",
            MPS_ROW_TY_G => " G  %-8s\n",
            MPS_ROW_TY_L => " L  %-8s\n",
            _ => " N  %-8s\n",
        };
        put(fmt, &[Arg::S(&row_names[r])]);
    }
    let mut integer_fg = false;
    let mut n_integer_mk: HighsInt = 0;
    put("COLUMNS\n", &[]);
    let no_cost_zero_column = |c: usize| -> bool {
        if col_cost[c] != 0.0 {
            return false;
        }
        if a_start[c] < a_start[c + 1] {
            return false;
        }
        if q_dim > 0 {
            let q = match q_start.get(c).and_then(|&k| q_value.get(k as usize)) {
                Some(&v) => v,
                None => {
                    crate::cxx::ub::note("H24: writeMps reads past the Hessian values or starts (noCostZeroColumn)");
                    0.0
                }
            };
            if q != 0.0 {
                return false;
            }
        }
        true
    };
    let marker = |tag: &str| format!("    MARK%04{HIGHSINT_FORMAT}  'MARKER'                 '{tag}'\n");
    for c in 0..nc {
        if have_int {
            if integrality[c] == HighsVarType::Integer && !integer_fg {
                put(&marker("INTORG"), &[Arg::I(n_integer_mk as i64)]);
                n_integer_mk += 1;
                integer_fg = true;
            } else if integrality[c] != HighsVarType::Integer && integer_fg {
                put(&marker("INTEND"), &[Arg::I(n_integer_mk as i64)]);
                n_integer_mk += 1;
                integer_fg = false;
            }
        }
        if no_cost_zero_column(c) {
            num_no_cost_zero_columns += 1;
            put("    %-8s  %-8s  %.17g\n", &[Arg::S(&col_names[c]), Arg::S(objective_name), Arg::F(0.0)]);
            continue;
        }
        if col_cost[c] != 0.0 {
            let v = use_sense as f64 * col_cost[c];
            put("    %-8s  %-8s  %.17g\n", &[Arg::S(&col_names[c]), Arg::S(objective_name), Arg::F(v)]);
        }
        for el in a_start[c] as usize..a_start[c + 1] as usize {
            let v = a_value[el];
            let r = a_index[el] as usize;
            put("    %-8s  %-8s  %.17g\n", &[Arg::S(&col_names[c]), Arg::S(&row_names[r]), Arg::F(v)]);
        }
    }
    if integer_fg {
        put(&marker("INTEND"), &[Arg::I(n_integer_mk as i64)]);
        n_integer_mk += 1;
    }
    let _ = n_integer_mk;
    have_rhs = true;
    if have_rhs {
        put("RHS\n", &[]);
        if offset != 0.0 {
            let v = (-use_sense) as f64 * offset;
            put("    RHS_V     %-8s  %.17g\n", &[Arg::S(objective_name), Arg::F(v)]);
        }
        for r in 0..nr {
            let v = rhs[r];
            if v != 0.0 {
                put("    RHS_V     %-8s  %.17g\n", &[Arg::S(&row_names[r]), Arg::F(v)]);
            }
        }
    }
    if have_ranges {
        put("RANGES\n", &[]);
        for r in 0..nr {
            let v = ranges[r];
            if v != 0.0 {
                put("    RANGE     %-8s  %.17g\n", &[Arg::S(&row_names[r]), Arg::F(v)]);
            }
        }
    }
    if have_bounds {
        put("BOUNDS\n", &[]);
        for c in 0..nc {
            let lb = col_lower[c];
            let ub = col_upper[c];
            let name = &col_names[c];
            let mut discrete = false;
            let mut semi = false;
            if have_int {
                semi = integrality[c] == HighsVarType::SemiContinuous || integrality[c] == HighsVarType::SemiInteger;
                discrete = integrality[c] == HighsVarType::Integer || semi;
            }
            if no_cost_zero_column(c) && (!highs_is_infinity(ub) || lb != 0.0) {
                num_no_cost_zero_columns_in_bounds_section += 1;
            }
            if lb == ub && !semi {
                put(" FX BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(lb)]);
            } else if highs_is_infinity(-lb) && highs_is_infinity(ub) && !semi {
                put(" FR BOUND     %-8s\n", &[Arg::S(name)]);
            } else if discrete {
                if integrality[c] == HighsVarType::Integer || integrality[c] == HighsVarType::SemiInteger {
                    if lb > -K_HIGHS_INF {
                        let i_lb = f64_to_highs_int(lb);
                        let dl = lb - i_lb as f64;
                        if dl != 0.0 {
                            highs_log_user(
                                log_options,
                                HighsLogType::Warning,
                                "Lower bound for integer or semi-integer column \"%s\" is %g: not integer\n",
                                &[Arg::S(name), Arg::F(lb)],
                            );
                        }
                    }
                    if ub < K_HIGHS_INF {
                        let i_ub = f64_to_highs_int(ub);
                        let dl = ub - i_ub as f64;
                        if dl != 0.0 {
                            highs_log_user(
                                log_options,
                                HighsLogType::Warning,
                                "Upper bound for integer or semi-integer column \"%s\" is %g: not integer\n",
                                &[Arg::S(name), Arg::F(ub)],
                            );
                        }
                    }
                }
                if integrality[c] == HighsVarType::Integer {
                    if lb == 0.0 && ub == 1.0 {
                        put(" BV BOUND     %-8s\n", &[Arg::S(name)]);
                    } else {
                        if !highs_is_infinity(-lb) {
                            if lb != 0.0 || highs_is_infinity(ub) {
                                put(" LI BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(lb)]);
                            }
                        } else {
                            put(" MI BOUND     %-8s\n", &[Arg::S(name)]);
                        }
                        if !highs_is_infinity(ub) {
                            put(" UI BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(ub)]);
                        }
                    }
                } else if integrality[c] == HighsVarType::SemiInteger
                    || integrality[c] == HighsVarType::SemiContinuous
                {
                    const INFINITE_BOUND: f64 = 1e30;
                    let inf_lb = lb <= -K_HIGHS_INF;
                    let use_lb = if inf_lb { -INFINITE_BOUND } else { lb };
                    let inf_ub = ub >= K_HIGHS_INF;
                    let use_ub = if inf_ub { INFINITE_BOUND } else { ub };
                    if inf_lb {
                        highs_log_user(
                            log_options,
                            HighsLogType::Warning,
                            "Lower bound for semi-variable \"%s\" is %g but writing %g\n",
                            &[Arg::S(name), Arg::F(lb), Arg::F(use_lb)],
                        );
                    }
                    if inf_ub {
                        highs_log_user(
                            log_options,
                            HighsLogType::Warning,
                            "Upper bound for semi-variable \"%s\" is %g but writing %g\n",
                            &[Arg::S(name), Arg::F(ub), Arg::F(use_ub)],
                        );
                    }
                    put(" LO BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(use_lb)]);
                    if integrality[c] == HighsVarType::SemiInteger {
                        put(" SI BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(use_ub)]);
                    } else {
                        put(" SC BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(use_ub)]);
                    }
                }
            } else {
                if !highs_is_infinity(-lb) {
                    if lb != 0.0 {
                        put(" LO BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(lb)]);
                    }
                } else {
                    put(" MI BOUND     %-8s\n", &[Arg::S(name)]);
                }
                if !highs_is_infinity(ub) {
                    put(" UP BOUND     %-8s  %.17g\n", &[Arg::S(name), Arg::F(ub)]);
                }
            }
        }
    }
    if q_dim != 0 {
        put("QUADOBJ\n", &[]);
        for col in 0..q_dim.max(0) as usize {
            for el in q_start[col] as usize..q_start[col + 1] as usize {
                let row = q_index[el] as usize;
                if q_value[el] != 0.0 {
                    put(
                        "    %-8s  %-8s  %.17g\n",
                        &[Arg::S(&col_names[col]), Arg::S(&col_names[row]), Arg::F(use_sense as f64 * q_value[el])],
                    );
                }
            }
        }
    }
    put("ENDATA\n", &[]);
    if num_no_cost_zero_columns != 0 {
        let fmt = format!("Model has %{HIGHSINT_FORMAT} zero columns with no costs: %{HIGHSINT_FORMAT} have finite upper bounds or nonzero lower bounds and are written in MPS file\n");
        highs_log_user(
            log_options,
            HighsLogType::Info,
            &fmt,
            &[Arg::I(num_no_cost_zero_columns as i64), Arg::I(num_no_cost_zero_columns_in_bounds_section as i64)],
        );
    }
    use std::io::Write;
    let _ = file.write_all(&out);
    HighsStatus::Ok
}
