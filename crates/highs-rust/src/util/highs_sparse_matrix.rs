//! Port of `highs/util/HighsSparseMatrix.{h,cpp}`.
//!
//! The format layer (Phase 3) and, in Phase 5, the rest of the class:
//! equality, add, get and delete of vectors, assessment, scaling, slices,
//! products, the row-wise partitioned format and pricing with `HVector`.
//!
//! LP-IP-craft API: this struct is public and crosses the crate boundary
//! unchanged (PLAN.md §10).

use crate::lp_data::hconst::MatrixFormat;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::highs_sparse_transpose;

pub const K_HYPER_PRICE_DENSITY: f64 = 0.1;
pub const K_DEBUG_REPORT_OFF: HighsInt = -2;
pub const K_DEBUG_REPORT_ALL: HighsInt = -1;

/// `HighsSparseMatrix`. Equality is the original's `operator==`: format,
/// dimensions, starts, indices and values (not the name or `p_end_`).
#[derive(Clone, Debug)]
pub struct HighsSparseMatrix {
    pub name_: Vec<u8>,
    pub format_: MatrixFormat,
    pub num_col_: HighsInt,
    pub num_row_: HighsInt,
    pub start_: Vec<HighsInt>,
    pub p_end_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
}

impl Default for HighsSparseMatrix {
    fn default() -> Self {
        Self::new()
    }
}

impl HighsSparseMatrix {
    /// `HighsSparseMatrix() { clear(); }`.
    pub fn new() -> Self {
        let mut m = HighsSparseMatrix {
            name_: Vec::new(),
            format_: MatrixFormat::Colwise,
            num_col_: 0,
            num_row_: 0,
            start_: Vec::new(),
            p_end_: Vec::new(),
            index_: Vec::new(),
            value_: Vec::new(),
        };
        m.clear();
        m
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.name_.clear();
        self.num_col_ = 0;
        self.num_row_ = 0;
        self.start_.clear();
        self.p_end_.clear();
        self.index_.clear();
        self.value_.clear();
        self.format_ = MatrixFormat::Colwise;
        self.start_.clear();
        self.start_.push(0);
    }

    /// `exactResize()`.
    pub fn exact_resize(&mut self) {
        if self.is_colwise() {
            self.start_.resize(self.num_col_ as usize + 1, 0);
        } else {
            self.start_.resize(self.num_row_ as usize + 1, 0);
        }
        let num_nz =
            if self.is_colwise() { self.start_[self.num_col_ as usize] } else { self.start_[self.num_row_ as usize] };
        if self.format_ == MatrixFormat::RowwisePartitioned {
            self.p_end_.resize(self.num_row_ as usize, 0);
        } else {
            debug_assert!(self.p_end_.is_empty());
            self.p_end_.clear();
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
    }

    /// `formatOk()`.
    pub fn format_ok(&self) -> bool {
        self.is_colwise() || self.is_rowwise()
    }

    /// `isRowwise()`.
    pub fn is_rowwise(&self) -> bool {
        self.format_ == MatrixFormat::Rowwise || self.format_ == MatrixFormat::RowwisePartitioned
    }

    /// `isColwise()`.
    pub fn is_colwise(&self) -> bool {
        self.format_ == MatrixFormat::Colwise
    }

    /// `numNz()`.
    pub fn num_nz(&self) -> HighsInt {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            debug_assert!(self.start_.len() as HighsInt >= self.num_col_ + 1);
            self.start_[self.num_col_ as usize]
        } else {
            debug_assert!(self.start_.len() as HighsInt >= self.num_row_ + 1);
            self.start_[self.num_row_ as usize]
        }
    }

    /// `range(min_value, max_value)`: folds `fabs` of every value into the
    /// running extremes with `std::min`/`std::max` (first argument kept on a
    /// tie or NaN comparison).
    pub fn range(&self, min_value: &mut f64, max_value: &mut f64) {
        debug_assert!(self.format_ok());
        let mut i_el = 0;
        while i_el < self.num_nz() {
            let value = self.value_[i_el as usize].abs();
            *min_value = crate::cxx::min(*min_value, value);
            *max_value = crate::cxx::max(*max_value, value);
            i_el += 1;
        }
    }

    /// `setFormat(desired_format)`.
    pub fn set_format(&mut self, desired_format: MatrixFormat) {
        debug_assert!(self.format_ok());
        if desired_format == MatrixFormat::Colwise {
            self.ensure_colwise();
        } else {
            self.ensure_rowwise();
        }
        debug_assert!(self.format_ == desired_format);
    }

    /// `ensureColwise()`: `*this = oppositeFormat()` when row-wise, which also
    /// resets `name_` to the empty name of the temporary.
    pub fn ensure_colwise(&mut self) {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            return;
        }
        *self = self.opposite_format();
        debug_assert!(self.is_colwise());
    }

    /// `ensureRowwise()`.
    pub fn ensure_rowwise(&mut self) {
        debug_assert!(self.format_ok());
        if self.is_rowwise() {
            return;
        }
        *self = self.opposite_format();
        debug_assert!(self.is_rowwise());
    }

    /// `setEmptyColwise(num_col)`.
    pub fn set_empty_colwise(&mut self, num_col: HighsInt) {
        self.clear();
        debug_assert!(self.is_colwise());
        self.start_ = vec![0; num_col as usize + 1];
        self.num_col_ = num_col;
        self.num_row_ = 0;
    }

    /// `createRowwise(matrix)`: this becomes the row-wise copy of the
    /// column-wise `matrix`. `p_end_` and `name_` are left as they were.
    pub fn create_rowwise(&mut self, matrix: &HighsSparseMatrix) {
        debug_assert!(matrix.format_ok());
        debug_assert!(matrix.is_colwise());
        debug_assert!(self.format_ok());
        let num_col = matrix.num_col_;
        let num_row = matrix.num_row_;
        let num_nz = matrix.num_nz();
        let a_start = &matrix.start_;
        let a_index = &matrix.index_;
        let a_value = &matrix.value_;
        let mut ar_end: Vec<HighsInt> = vec![0; num_row as usize];
        self.start_.resize(num_row as usize + 1, 0);
        for i_col in 0..num_col as usize {
            for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                ar_end[a_index[i_el] as usize] += 1;
            }
        }
        self.start_[0] = 0;
        for i_row in 0..num_row as usize {
            self.start_[i_row + 1] = self.start_[i_row] + ar_end[i_row];
            ar_end[i_row] = self.start_[i_row];
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
        for i_col in 0..num_col as usize {
            for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[i_el] as usize;
                let i_to_el = ar_end[i_row] as usize;
                ar_end[i_row] += 1;
                self.index_[i_to_el] = i_col as HighsInt;
                self.value_[i_to_el] = a_value[i_el];
            }
        }
        self.format_ = MatrixFormat::Rowwise;
        self.num_col_ = num_col;
        self.num_row_ = num_row;
    }

    /// `createColwise(matrix)`: this becomes the column-wise copy of the
    /// row-wise `matrix`.
    pub fn create_colwise(&mut self, matrix: &HighsSparseMatrix) {
        debug_assert!(matrix.format_ok());
        debug_assert!(matrix.is_rowwise());
        debug_assert!(self.format_ok());
        let num_col = matrix.num_col_;
        let num_row = matrix.num_row_;
        let num_nz = matrix.num_nz();
        let ar_start = &matrix.start_;
        let ar_index = &matrix.index_;
        let ar_value = &matrix.value_;
        let mut a_end: Vec<HighsInt> = vec![0; num_col as usize];
        self.start_.resize(num_col as usize + 1, 0);
        for i_row in 0..num_row as usize {
            for i_el in ar_start[i_row] as usize..ar_start[i_row + 1] as usize {
                a_end[ar_index[i_el] as usize] += 1;
            }
        }
        self.start_[0] = 0;
        for i_col in 0..num_col as usize {
            self.start_[i_col + 1] = self.start_[i_col] + a_end[i_col];
            a_end[i_col] = self.start_[i_col];
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
        for i_row in 0..num_row as usize {
            for i_el in ar_start[i_row] as usize..ar_start[i_row + 1] as usize {
                let i_col = ar_index[i_el] as usize;
                let i_to_el = a_end[i_col] as usize;
                a_end[i_col] += 1;
                self.index_[i_to_el] = i_row as HighsInt;
                self.value_[i_to_el] = ar_value[i_el];
            }
        }
        self.format_ = MatrixFormat::Colwise;
        self.num_col_ = num_col;
        self.num_row_ = num_row;
    }

    /// `oppositeFormat()`: a new matrix (empty name) in the other format,
    /// built by `highsSparseTranspose`. `p_end_` is copied as it is.
    pub fn opposite_format(&self) -> HighsSparseMatrix {
        let mut t = HighsSparseMatrix::new();
        let colwise = self.is_colwise();
        let num_major = if colwise { self.num_col_ } else { self.num_row_ };
        let num_minor = if colwise { self.num_row_ } else { self.num_col_ };
        t.format_ = if colwise { MatrixFormat::Rowwise } else { MatrixFormat::Colwise };
        t.num_row_ = self.num_row_;
        t.num_col_ = self.num_col_;
        t.p_end_ = self.p_end_.clone();
        highs_sparse_transpose(
            num_minor,
            num_major,
            &self.start_,
            &self.index_,
            &self.value_,
            &mut t.start_,
            &mut t.index_,
            &mut t.value_,
        );
        t
    }

    /// `getRowwise()`.
    pub fn get_rowwise(&self) -> HighsSparseMatrix {
        if self.is_rowwise() {
            return self.clone();
        }
        self.opposite_format()
    }

    /// `getColwise()`.
    pub fn get_colwise(&self) -> HighsSparseMatrix {
        if self.is_colwise() {
            return self.clone();
        }
        self.opposite_format()
    }
}

// ------------------------------------------------------------- Phase 5 --

use crate::cxx::libm;
use crate::cxx::printf::{printf, Arg};
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HighsLogType, K_HIGHS_INF, K_HIGHS_TINY, K_HIGHS_ZERO};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsScale;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_matrix_utils::{assess_matrix_partitioned, legal_matrix_dimensions, trim_matrix_dimensions};
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::{analyse_vector_values, limits, update_out_in_index, HighsIndexCollection};
use crate::util::hvector::HVector;

impl PartialEq for HighsSparseMatrix {
    /// `operator==`.
    fn eq(&self, matrix: &HighsSparseMatrix) -> bool {
        let mut equal = true;
        equal = self.format_ == matrix.format_ && equal;
        equal = self.num_col_ == matrix.num_col_ && equal;
        equal = self.num_row_ == matrix.num_row_ && equal;
        equal = self.start_ == matrix.start_ && equal;
        equal = self.index_ == matrix.index_ && equal;
        equal = self.value_ == matrix.value_ && equal;
        equal
    }
}

/// `int(x)` for a `%d` argument.
fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

/// `fabs(value1) < kHighsTiny ? kHighsZero : value1`.
#[inline(always)]
fn tiny_to_zero(value1: f64) -> f64 {
    if value1.abs() < K_HIGHS_TINY {
        K_HIGHS_ZERO
    } else {
        value1
    }
}

impl HighsSparseMatrix {
    /// `equivalent(matrix)`: equal after bringing `matrix` to this format.
    pub fn equivalent(&self, matrix: &HighsSparseMatrix) -> bool {
        if self == matrix {
            return true;
        }
        let lc_matrix = if self.is_colwise() { matrix.get_colwise() } else { matrix.get_rowwise() };
        *self == lc_matrix
    }

    /// `numVec()`.
    pub fn num_vec(&self) -> HighsInt {
        if self.is_colwise() {
            self.num_col_
        } else {
            self.num_row_
        }
    }

    /// `vecDim()`.
    pub fn vec_dim(&self) -> HighsInt {
        if self.is_colwise() {
            self.num_row_
        } else {
            self.num_col_
        }
    }

    /// `addVec(num_nz, index, value, multiple)`: append one vector in the
    /// current orientation.
    pub fn add_vec(&mut self, num_nz: HighsInt, index: &[HighsInt], value: &[f64], multiple: f64) {
        let num_vec = if self.is_colwise() { self.num_col_ } else { self.num_row_ };
        for i_el in 0..num_nz.max(0) as usize {
            self.index_.push(index[i_el]);
            self.value_.push(multiple * value[i_el]);
        }
        let last = self.start_[num_vec as usize];
        self.start_.push(last + num_nz);
        if self.is_colwise() {
            self.num_col_ += 1;
        } else {
            self.num_row_ += 1;
        }
    }

    /// `addCols(new_cols, in_partition)`. A row-wise matrix becomes
    /// column-wise if more nonzeros are added than it has. Domain: not
    /// partitioned (asserted in the original).
    pub fn add_cols(&mut self, new_cols: &HighsSparseMatrix, _in_partition: Option<&[i8]>) {
        debug_assert!(new_cols.is_colwise());
        let num_new_col = new_cols.num_col_;
        let num_new_nz = new_cols.num_nz();
        let new_matrix_start = &new_cols.start_;
        let new_matrix_index = &new_cols.index_;
        let new_matrix_value = &new_cols.value_;
        debug_assert!(self.format_ != MatrixFormat::RowwisePartitioned);
        if num_new_col == 0 {
            return;
        }
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        let num_nz = self.num_nz();
        if self.format_ == MatrixFormat::Rowwise && num_new_nz > num_nz {
            self.ensure_colwise();
        }
        let new_num_col = num_col + num_new_col;
        let new_num_nz = num_nz + num_new_nz;
        if self.is_colwise() {
            self.start_.resize((new_num_col + 1) as usize, 0);
            for i_new_col in 0..num_new_col {
                self.start_[(num_col + i_new_col) as usize] =
                    if num_new_nz != 0 { num_nz + new_matrix_start[i_new_col as usize] } else { num_nz };
            }
            self.start_[(num_col + num_new_col) as usize] = new_num_nz;
            self.num_col_ += num_new_col;
            if num_new_nz <= 0 {
                return;
            }
            self.index_.resize(new_num_nz as usize, 0);
            self.value_.resize(new_num_nz as usize, 0.0);
            for i_el in 0..num_new_nz as usize {
                self.index_[num_nz as usize + i_el] = new_matrix_index[i_el];
                self.value_[num_nz as usize + i_el] = new_matrix_value[i_el];
            }
        } else {
            if num_new_nz != 0 {
                self.index_.resize(new_num_nz as usize, 0);
                self.value_.resize(new_num_nz as usize, 0.0);
                let mut new_row_length: Vec<HighsInt> = vec![0; num_row as usize];
                for i_el in 0..num_new_nz as usize {
                    new_row_length[new_matrix_index[i_el] as usize] += 1;
                }
                let mut entry_offset = num_new_nz;
                let mut to_original_el = self.start_[num_row as usize];
                self.start_[num_row as usize] = new_num_nz;
                let mut i_row = num_row - 1;
                while i_row >= 0 {
                    let r = i_row as usize;
                    entry_offset -= new_row_length[r];
                    let from_original_el = self.start_[r];
                    new_row_length[r] = to_original_el + entry_offset;
                    let mut i_el = to_original_el - 1;
                    while i_el >= from_original_el {
                        self.index_[(i_el + entry_offset) as usize] = self.index_[i_el as usize];
                        self.value_[(i_el + entry_offset) as usize] = self.value_[i_el as usize];
                        i_el -= 1;
                    }
                    to_original_el = from_original_el;
                    self.start_[r] = entry_offset + from_original_el;
                    i_row -= 1;
                }
                for i_col in 0..num_new_col {
                    for i_el in new_matrix_start[i_col as usize]..new_matrix_start[i_col as usize + 1] {
                        let r = new_matrix_index[i_el as usize] as usize;
                        let to = new_row_length[r] as usize;
                        self.index_[to] = num_col + i_col;
                        self.value_[to] = new_matrix_value[i_el as usize];
                        new_row_length[r] += 1;
                    }
                }
            }
            self.num_col_ += num_new_col;
        }
    }

    /// `addRows(new_rows, in_partition)`. A column-wise matrix becomes
    /// row-wise if more nonzeros are added than it has. The partitioned
    /// branch is unreachable in the original (`assert(1 == 0)`) and out of
    /// domain here.
    pub fn add_rows(&mut self, new_rows: &HighsSparseMatrix, _in_partition: Option<&[i8]>) {
        debug_assert!(new_rows.is_rowwise());
        let num_new_row = new_rows.num_row_;
        let num_new_nz = new_rows.num_nz();
        let new_matrix_start = &new_rows.start_;
        let new_matrix_index = &new_rows.index_;
        let new_matrix_value = &new_rows.value_;
        assert!(self.format_ != MatrixFormat::RowwisePartitioned, "addRows to a partitioned matrix is not supported");
        if num_new_row == 0 {
            return;
        }
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        let num_nz = self.num_nz();
        if self.is_colwise() && num_new_nz > num_nz {
            self.ensure_rowwise();
        }
        let new_num_nz = num_nz + num_new_nz;
        let new_num_row = num_row + num_new_row;
        if self.is_rowwise() {
            self.start_.resize((new_num_row + 1) as usize, 0);
            for i_new_row in 0..num_new_row {
                self.start_[(num_row + i_new_row) as usize] =
                    if num_new_nz != 0 { num_nz + new_matrix_start[i_new_row as usize] } else { num_nz };
            }
            self.start_[new_num_row as usize] = new_num_nz;
            if num_new_nz > 0 {
                self.index_.resize(new_num_nz as usize, 0);
                self.value_.resize(new_num_nz as usize, 0.0);
                for i_new_el in 0..num_new_nz as usize {
                    self.index_[num_nz as usize + i_new_el] = new_matrix_index[i_new_el];
                    self.value_[num_nz as usize + i_new_el] = new_matrix_value[i_new_el];
                }
            }
        } else if num_new_nz != 0 {
            let mut length: Vec<HighsInt> = vec![0; num_col as usize];
            for i_el in 0..num_new_nz as usize {
                length[new_matrix_index[i_el] as usize] += 1;
            }
            self.index_.resize(new_num_nz as usize, 0);
            self.value_.resize(new_num_nz as usize, 0.0);
            let mut new_i_el = new_num_nz;
            let mut i_col = num_col - 1;
            while i_col >= 0 {
                let c = i_col as usize;
                let start_col_plus_1 = new_i_el;
                new_i_el -= length[c];
                let mut i_el = self.start_[c + 1] - 1;
                while i_el >= self.start_[c] {
                    new_i_el -= 1;
                    self.index_[new_i_el as usize] = self.index_[i_el as usize];
                    self.value_[new_i_el as usize] = self.value_[i_el as usize];
                    i_el -= 1;
                }
                self.start_[c + 1] = start_col_plus_1;
                i_col -= 1;
            }
            for i_new_row in 0..num_new_row {
                let first_el = new_matrix_start[i_new_row as usize];
                let last_el =
                    if i_new_row < num_new_row - 1 { new_matrix_start[i_new_row as usize + 1] } else { num_new_nz };
                for i_el in first_el..last_el {
                    let c = new_matrix_index[i_el as usize] as usize;
                    new_i_el = self.start_[c + 1] - length[c];
                    length[c] -= 1;
                    self.index_[new_i_el as usize] = num_row + i_new_row;
                    self.value_[new_i_el as usize] = new_matrix_value[i_el as usize];
                }
            }
        }
        self.num_row_ += num_new_row;
    }

    /// `getCol(iCol, num_nz, index, value)`. For a row-wise matrix the first
    /// entry of the column in each row is taken.
    pub fn get_col(&self, i_col: HighsInt, num_nz: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        *num_nz = 0;
        if self.is_colwise() {
            for i_el in self.start_[i_col as usize]..self.start_[i_col as usize + 1] {
                index[*num_nz as usize] = self.index_[i_el as usize];
                value[*num_nz as usize] = self.value_[i_el as usize];
                *num_nz += 1;
            }
        } else {
            for i_row in 0..self.num_row_ {
                for i_el in self.start_[i_row as usize]..self.start_[i_row as usize + 1] {
                    if self.index_[i_el as usize] == i_col {
                        index[*num_nz as usize] = i_row;
                        value[*num_nz as usize] = self.value_[i_el as usize];
                        *num_nz += 1;
                        break;
                    }
                }
            }
        }
    }

    /// `getRow(iRow, num_nz, index, value)`.
    pub fn get_row(&self, i_row: HighsInt, num_nz: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        *num_nz = 0;
        if self.is_rowwise() {
            for i_el in self.start_[i_row as usize]..self.start_[i_row as usize + 1] {
                index[*num_nz as usize] = self.index_[i_el as usize];
                value[*num_nz as usize] = self.value_[i_el as usize];
                *num_nz += 1;
            }
        } else {
            for i_col in 0..self.num_col_ {
                for i_el in self.start_[i_col as usize]..self.start_[i_col as usize + 1] {
                    if self.index_[i_el as usize] == i_row {
                        index[*num_nz as usize] = i_col;
                        value[*num_nz as usize] = self.value_[i_el as usize];
                        *num_nz += 1;
                        break;
                    }
                }
            }
        }
    }

    /// `deleteCols(index_collection)`. Domain: column-wise, and a collection
    /// that passes `ok` (both asserted in the original). The starts of the
    /// deleted columns are zeroed on the way, as in the original.
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        debug_assert!(!self.is_rowwise());
        let (from_k, to_k) = limits(index_collection);
        if from_k > to_k {
            return;
        }
        let mut delete_from_col: HighsInt = 0;
        let mut delete_to_col: HighsInt = 0;
        let mut keep_from_col: HighsInt = 0;
        let mut keep_to_col: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;
        let col_dim = self.num_col_;
        let mut new_num_col: HighsInt = 0;
        let mut new_num_nz: HighsInt = 0;
        for k in from_k..=to_k {
            update_out_in_index(
                index_collection,
                &mut delete_from_col,
                &mut delete_to_col,
                &mut keep_from_col,
                &mut keep_to_col,
                &mut current_set_entry,
            );
            if k == from_k {
                new_num_col = delete_from_col;
                new_num_nz = self.start_[delete_from_col as usize];
            }
            for col in delete_from_col..=delete_to_col {
                self.start_[col as usize] = 0;
            }
            let keep_from_el = self.start_[keep_from_col as usize];
            for col in keep_from_col..=keep_to_col {
                self.start_[new_num_col as usize] = new_num_nz + self.start_[col as usize] - keep_from_el;
                new_num_col += 1;
            }
            for el in keep_from_el..self.start_[(keep_to_col + 1) as usize] {
                self.index_[new_num_nz as usize] = self.index_[el as usize];
                self.value_[new_num_nz as usize] = self.value_[el as usize];
                new_num_nz += 1;
            }
            if keep_to_col >= col_dim - 1 {
                break;
            }
        }
        self.start_[self.num_col_ as usize] = 0;
        self.start_[new_num_col as usize] = new_num_nz;
        self.start_.resize((new_num_col + 1) as usize, 0);
        self.index_.resize(new_num_nz as usize, 0);
        self.value_.resize(new_num_nz as usize, 0.0);
        self.num_col_ = new_num_col;
    }

    /// `deleteRows(index_collection)`. Domain: column-wise (the original
    /// does not check), and a collection that passes `ok`.
    pub fn delete_rows(&mut self, index_collection: &HighsIndexCollection) {
        debug_assert!(self.is_colwise());
        let (from_k, to_k) = limits(index_collection);
        if from_k > to_k {
            return;
        }
        let mut delete_from_row: HighsInt = 0;
        let mut delete_to_row: HighsInt = 0;
        let mut keep_from_row: HighsInt = 0;
        let row_dim = self.num_row_;
        let mut keep_to_row: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;
        let mut new_index: Vec<HighsInt> = vec![0; self.num_row_ as usize];
        let mut new_num_row: HighsInt = 0;
        if !index_collection.is_mask_ {
            for k in from_k..=to_k {
                update_out_in_index(
                    index_collection,
                    &mut delete_from_row,
                    &mut delete_to_row,
                    &mut keep_from_row,
                    &mut keep_to_row,
                    &mut current_set_entry,
                );
                if k == from_k {
                    for row in 0..delete_from_row {
                        new_index[row as usize] = new_num_row;
                        new_num_row += 1;
                    }
                }
                for row in delete_from_row..=delete_to_row {
                    new_index[row as usize] = -1;
                }
                for row in keep_from_row..=keep_to_row {
                    new_index[row as usize] = new_num_row;
                    new_num_row += 1;
                }
                if keep_to_row >= row_dim - 1 {
                    break;
                }
            }
        } else {
            let row_mask = &index_collection.mask_;
            for row in 0..self.num_row_ {
                if row_mask[row as usize] != 0 {
                    new_index[row as usize] = -1;
                } else {
                    new_index[row as usize] = new_num_row;
                    new_num_row += 1;
                }
            }
        }
        let mut new_num_nz: HighsInt = 0;
        for col in 0..self.num_col_ as usize {
            let from_el = self.start_[col];
            self.start_[col] = new_num_nz;
            for el in from_el..self.start_[col + 1] {
                let row = self.index_[el as usize];
                let new_row = new_index[row as usize];
                if new_row >= 0 {
                    self.index_[new_num_nz as usize] = new_row;
                    self.value_[new_num_nz as usize] = self.value_[el as usize];
                    new_num_nz += 1;
                }
            }
        }
        self.start_[self.num_col_ as usize] = new_num_nz;
        self.start_.resize((self.num_col_ + 1) as usize, 0);
        self.index_.resize(new_num_nz as usize, 0);
        self.value_.resize(new_num_nz as usize, 0.0);
        self.num_row_ = new_num_row;
    }

    /// `assessStart(log_options)`.
    pub fn assess_start(&self, log_options: &HighsLogOptions) -> HighsStatus {
        let num_vec = self.num_vec();
        if self.start_[0] != 0 {
            highs_log_user(log_options, HighsLogType::Error, "Matrix start[0] = %d, not 0\n", &[int(self.start_[0])]);
            return HighsStatus::Error;
        }
        let num_nz = self.num_nz();
        for i_vec in 1..num_vec {
            let s = self.start_[i_vec as usize];
            let s0 = self.start_[i_vec as usize - 1];
            if s < s0 {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "Matrix start[%d] = %d > %d = start[%d]\n",
                    &[int(i_vec), int(s), int(s0), int(i_vec - 1)],
                );
                return HighsStatus::Error;
            }
            if s > num_nz {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "Matrix start[%d] = %d > %d = number of nonzeros\n",
                    &[int(i_vec), int(s), int(num_nz)],
                );
                return HighsStatus::Error;
            }
        }
        HighsStatus::Ok
    }

    /// `assessIndexBounds(log_options)`. The vector dimension is passed to
    /// `%d` uncast, so a 64-bit build prints its low 32 bits (H28).
    pub fn assess_index_bounds(&self, log_options: &HighsLogOptions) -> HighsStatus {
        let vec_dim = self.vec_dim();
        for i_el in 0..self.num_nz() {
            let index = self.index_[i_el as usize];
            if index < 0 || index >= vec_dim {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "Matrix index[%d] = %d is not in legal range of [0, %d)\n",
                    &[int(i_el), int(index), int(vec_dim)],
                );
                return HighsStatus::Error;
            }
        }
        HighsStatus::Ok
    }

    /// `assess(options, structure_only)`.
    pub fn assess_with_options(&mut self, options: &HighsOptions, structure_only: bool) -> HighsStatus {
        let small_matrix_value = if structure_only { 0.0 } else { options.small_matrix_value };
        let large_matrix_value = if structure_only { K_HIGHS_INF } else { options.large_matrix_value };
        self.assess(&options.log_options, small_matrix_value, large_matrix_value, false, None, None)
    }

    /// `assessStructure(options)`.
    pub fn assess_structure(&mut self, options: &HighsOptions) -> HighsStatus {
        self.assess_with_options(options, true)
    }

    /// `assess(log_options, small_matrix_value, large_matrix_value,
    /// sum_duplicates, col_names, row_names)`.
    pub fn assess(
        &mut self,
        log_options: &HighsLogOptions,
        small_matrix_value: f64,
        large_matrix_value: f64,
        sum_duplicates: bool,
        col_names: Option<&[Vec<u8>]>,
        row_names: Option<&[Vec<u8>]>,
    ) -> HighsStatus {
        let vec_dim = self.vec_dim();
        let num_vec = self.num_vec();
        let partitioned = self.format_ == MatrixFormat::RowwisePartitioned;
        let name = self.name_.clone();
        assess_matrix_partitioned(
            log_options,
            b"HighsSparseMatrix",
            &name,
            vec_dim,
            num_vec,
            partitioned,
            &mut self.start_,
            &mut self.p_end_,
            &mut self.index_,
            &mut self.value_,
            small_matrix_value,
            large_matrix_value,
            sum_duplicates,
            col_names,
            row_names,
        )
    }

    /// `assessExtremeValues(name, options)`.
    pub fn assess_extreme_values(&self, name: &[u8], options: &HighsOptions) -> HighsStatus {
        let mut min_abs_value = 0.0;
        let mut max_abs_value = 0.0;
        if !self.has_extreme_values(
            options.small_matrix_value,
            options.large_matrix_value,
            &mut min_abs_value,
            &mut max_abs_value,
        ) {
            return HighsStatus::Ok;
        }
        let mut error_found = false;
        if min_abs_value <= options.small_matrix_value {
            error_found = min_abs_value == 0.0;
            highs_log_user(
                &options.log_options,
                if error_found { HighsLogType::Error } else { HighsLogType::Warning },
                "Matrix %shas smallest |value| of %.2g at/below tolerance of %g\n",
                &[Arg::S(name), Arg::F(min_abs_value), Arg::F(options.small_matrix_value)],
            );
        }
        if max_abs_value >= options.large_matrix_value {
            error_found = true;
            highs_log_user(
                &options.log_options,
                HighsLogType::Error,
                "Matrix %shas largest |value| of %.2g at/above tolerance of %g\n",
                &[Arg::S(name), Arg::F(max_abs_value), Arg::F(options.large_matrix_value)],
            );
        }
        let num_values = self.value_.len() as HighsInt;
        analyse_vector_values(
            Some(&options.log_options),
            b"Extreme values in matrix",
            num_values,
            &self.value_,
            false,
            b"",
        );
        if error_found {
            HighsStatus::Error
        } else {
            HighsStatus::Warning
        }
    }

    /// `hasExtremeValues(small, large, min_abs_value, max_abs_value)`.
    pub fn has_extreme_values(
        &self,
        small_matrix_value: f64,
        large_matrix_value: f64,
        min_abs_value: &mut f64,
        max_abs_value: &mut f64,
    ) -> bool {
        *min_abs_value = K_HIGHS_INF;
        *max_abs_value = 0.0;
        for v in &self.value_ {
            *min_abs_value = crate::cxx::min(v.abs(), *min_abs_value);
            *max_abs_value = crate::cxx::max(v.abs(), *max_abs_value);
        }
        !(*min_abs_value > small_matrix_value && *max_abs_value < large_matrix_value)
    }

    fn consider_scaling(&mut self, max_scale_factor_exponent: HighsInt, scale: &mut [f64], num: HighsInt) {
        let log2 = libm::log(2.0);
        let max_allow_scale = libm::pow(2.0, max_scale_factor_exponent as f64);
        let min_allow_scale = 1.0 / max_allow_scale;
        for i in 0..num as usize {
            let mut max_value = 0.0;
            for i_el in self.start_[i]..self.start_[i + 1] {
                max_value = crate::cxx::max(self.value_[i_el as usize].abs(), max_value);
            }
            if max_value != 0.0 {
                let mut scale_value = 1.0 / max_value;
                scale_value = libm::pow(2.0, (libm::log(scale_value) / log2 + 0.5).floor());
                scale_value = crate::cxx::min(crate::cxx::max(min_allow_scale, scale_value), max_allow_scale);
                scale[i] = scale_value;
                for i_el in self.start_[i]..self.start_[i + 1] {
                    self.value_[i_el as usize] *= scale[i];
                }
            } else {
                scale[i] = 1.0;
            }
        }
    }

    /// `considerColScaling(max_scale_factor_exponent, col_scale)`: scale
    /// each column by the power of two nearest to the inverse of its largest
    /// magnitude. Domain: column-wise (the original does nothing otherwise
    /// in a release build).
    pub fn consider_col_scaling(&mut self, max_scale_factor_exponent: HighsInt, col_scale: &mut [f64]) {
        if self.is_colwise() {
            let n = self.num_col_;
            self.consider_scaling(max_scale_factor_exponent, col_scale, n);
        }
    }

    /// `considerRowScaling(max_scale_factor_exponent, row_scale)`.
    pub fn consider_row_scaling(&mut self, max_scale_factor_exponent: HighsInt, row_scale: &mut [f64]) {
        if self.is_rowwise() {
            let n = self.num_row_;
            self.consider_scaling(max_scale_factor_exponent, row_scale, n);
        }
    }

    /// `scaleCol(col, colScale)`.
    pub fn scale_col(&mut self, col: HighsInt, col_scale: f64) {
        if self.is_colwise() {
            for i_el in self.start_[col as usize]..self.start_[col as usize + 1] {
                self.value_[i_el as usize] *= col_scale;
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row]..self.start_[i_row + 1] {
                    if self.index_[i_el as usize] == col {
                        self.value_[i_el as usize] *= col_scale;
                    }
                }
            }
        }
    }

    /// `scaleRow(row, rowScale)`.
    pub fn scale_row(&mut self, row: HighsInt, row_scale: f64) {
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                    if self.index_[i_el as usize] == row {
                        self.value_[i_el as usize] *= row_scale;
                    }
                }
            }
        } else {
            for i_el in self.start_[row as usize]..self.start_[row as usize + 1] {
                self.value_[i_el as usize] *= row_scale;
            }
        }
    }

    /// Calls `f(vec, el, other)` for each entry in storage order.
    fn for_each_entry<F: FnMut(&mut f64, usize, usize)>(&mut self, mut f: F) {
        let num = self.num_vec() as usize;
        for i in 0..num {
            for i_el in self.start_[i]..self.start_[i + 1] {
                let other = self.index_[i_el as usize] as usize;
                f(&mut self.value_[i_el as usize], i, other);
            }
        }
    }

    /// `applyScale(scale)`: `value *= col * row`.
    pub fn apply_scale(&mut self, scale: &HighsScale) {
        let colwise = self.is_colwise();
        self.for_each_entry(|v, i, other| {
            let (c, r) = if colwise { (i, other) } else { (other, i) };
            *v *= scale.col[c] * scale.row[r];
        });
    }

    /// `applyColScale(scale)`.
    pub fn apply_col_scale(&mut self, scale: &HighsScale) {
        let colwise = self.is_colwise();
        self.for_each_entry(|v, i, other| *v *= scale.col[if colwise { i } else { other }]);
    }

    /// `applyRowScale(scale)`.
    pub fn apply_row_scale(&mut self, scale: &HighsScale) {
        let colwise = self.is_colwise();
        self.for_each_entry(|v, i, other| *v *= scale.row[if colwise { other } else { i }]);
    }

    /// `unapplyScale(scale)`: `value /= col * row`.
    pub fn unapply_scale(&mut self, scale: &HighsScale) {
        let colwise = self.is_colwise();
        self.for_each_entry(|v, i, other| {
            let (c, r) = if colwise { (i, other) } else { (other, i) };
            *v /= scale.col[c] * scale.row[r];
        });
    }

    /// `createSlice(matrix, from_col, to_col)`: columns `from_col..=to_col`
    /// of a column-wise matrix. The name and `p_end_` are kept.
    pub fn create_slice(&mut self, matrix: &HighsSparseMatrix, from_col: HighsInt, to_col: HighsInt) {
        debug_assert!(matrix.is_colwise());
        let num_row = matrix.num_row_;
        let a_start = &matrix.start_;
        let slice_num_col = to_col + 1 - from_col;
        let slice_num_nz = a_start[(to_col + 1) as usize] - a_start[from_col as usize];
        self.start_.resize((slice_num_col + 1) as usize, 0);
        self.index_.resize(slice_num_nz as usize, 0);
        self.value_.resize(slice_num_nz as usize, 0.0);
        let from_col_start = a_start[from_col as usize];
        for i_col in from_col..to_col + 1 {
            self.start_[(i_col - from_col) as usize] = a_start[i_col as usize] - from_col_start;
        }
        self.start_[slice_num_col as usize] = slice_num_nz;
        for i_el in a_start[from_col as usize]..a_start[(to_col + 1) as usize] {
            self.index_[(i_el - from_col_start) as usize] = matrix.index_[i_el as usize];
            self.value_[(i_el - from_col_start) as usize] = matrix.value_[i_el as usize];
        }
        self.num_col_ = slice_num_col;
        self.num_row_ = num_row;
        self.format_ = MatrixFormat::Colwise;
    }

    /// `alphaProductPlusY(alpha, x, y, transpose)`: `y += alpha * A x` (or
    /// `A^T x`), each term as `(alpha * value) * x`.
    pub fn alpha_product_plus_y(&self, alpha: f64, x: &[f64], y: &mut [f64], transpose: bool) {
        let num = self.num_vec() as usize;
        let colwise = self.is_colwise();
        for i in 0..num {
            for i_el in self.start_[i]..self.start_[i + 1] {
                let other = self.index_[i_el as usize] as usize;
                let v = self.value_[i_el as usize];
                // Column-wise: i is the column; row-wise: i is the row.
                let (to, from) = if colwise == transpose { (i, other) } else { (other, i) };
                y[to] += alpha * v * x[from];
            }
        }
    }

    /// `product(result, row)`: `result = A row`.
    pub fn product(&self, result: &mut Vec<f64>, row: &[f64]) {
        *result = vec![0.0; self.num_row_ as usize];
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                    result[self.index_[i_el as usize] as usize] += row[i_col] * self.value_[i_el as usize];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row]..self.start_[i_row + 1] {
                    result[i_row] += row[self.index_[i_el as usize] as usize] * self.value_[i_el as usize];
                }
            }
        }
    }

    /// `productTranspose(result, col)`: `result = A^T col`.
    pub fn product_transpose(&self, result: &mut Vec<f64>, col: &[f64]) {
        *result = vec![0.0; self.num_col_ as usize];
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                    result[i_col] += col[self.index_[i_el as usize] as usize] * self.value_[i_el as usize];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row]..self.start_[i_row + 1] {
                    result[self.index_[i_el as usize] as usize] += col[i_row] * self.value_[i_el as usize];
                }
            }
        }
    }

    /// `productQuad(result, row, debug_report)`: `A row` accumulated in
    /// `HighsCDouble`, each product exact (`HighsCDouble(x) * value`).
    pub fn product_quad(&self, result: &mut Vec<f64>, row: &[f64], _debug_report: HighsInt) {
        *result = vec![0.0; self.num_row_ as usize];
        if self.is_colwise() {
            let mut value = vec![HighsCDouble::new(0.0); self.num_row_ as usize];
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                    let r = self.index_[i_el as usize] as usize;
                    value[r].add_assign_cd(HighsCDouble::new(row[i_col]).mul_f64(self.value_[i_el as usize]));
                }
            }
            for i_row in 0..self.num_row_ as usize {
                result[i_row] = value[i_row].to_f64();
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                let mut value = HighsCDouble::new(0.0);
                for i_el in self.start_[i_row]..self.start_[i_row + 1] {
                    let c = self.index_[i_el as usize] as usize;
                    value.add_assign_cd(HighsCDouble::new(row[c]).mul_f64(self.value_[i_el as usize]));
                }
                result[i_row] = value.to_f64();
            }
        }
    }

    /// `productTransposeQuad(result, row, debug_report)`: `A^T row` with
    /// double products accumulated in `HighsCDouble`.
    pub fn product_transpose_quad(&self, result: &mut Vec<f64>, row: &[f64], _debug_report: HighsInt) {
        *result = vec![0.0; self.num_col_ as usize];
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                let mut value = HighsCDouble::new(0.0);
                for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                    value.add_assign_f64(row[self.index_[i_el as usize] as usize] * self.value_[i_el as usize]);
                }
                result[i_col] = value.to_f64();
            }
        } else {
            let mut value = vec![HighsCDouble::new(0.0); self.num_col_ as usize];
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row]..self.start_[i_row + 1] {
                    let c = self.index_[i_el as usize] as usize;
                    value[c].add_assign_f64(row[i_row] * self.value_[i_el as usize]);
                }
            }
            for i_col in 0..self.num_col_ as usize {
                result[i_col] = value[i_col].to_f64();
            }
        }
    }

    /// `productTransposeQuad(result_value, result_index, column,
    /// debug_report)`: the sparse `A^T column`, entries above `kHighsTiny`
    /// in magnitude. Appends to the result vectors (column-wise) or replaces
    /// the index (row-wise), as the original does.
    pub fn product_transpose_quad_sparse(
        &self,
        result_value: &mut Vec<f64>,
        result_index: &mut Vec<HighsInt>,
        column: &HVector,
        debug_report: HighsInt,
    ) {
        if debug_report >= K_DEBUG_REPORT_ALL {
            printf("\nHighsSparseMatrix::productTranspose:\n", &[]);
        }
        if self.is_colwise() {
            for i_col in 0..self.num_col_ {
                let mut value = HighsCDouble::new(0.0);
                for i_el in self.start_[i_col as usize]..self.start_[i_col as usize + 1] {
                    value.add_assign_f64(
                        column.array[self.index_[i_el as usize] as usize] * self.value_[i_el as usize],
                    );
                }
                if value.abs().sub_f64(K_HIGHS_TINY).to_f64() > 0.0 {
                    result_value.push(value.to_f64());
                    result_index.push(i_col);
                }
            }
        } else {
            let mut sum = HighsSparseVectorSum::new(self.num_col_);
            for i_row in 0..self.num_row_ as usize {
                let multiplier = column.array[i_row];
                for i_el in self.start_[i_row]..self.start_[i_row + 1] {
                    sum.add(self.index_[i_el as usize], multiplier * self.value_[i_el as usize]);
                }
            }
            if debug_report >= K_DEBUG_REPORT_ALL {
                let mut report_sum = HighsSparseVectorSum::new(self.num_col_);
                for i_row in 0..self.num_row_ {
                    let multiplier = column.array[i_row as usize];
                    if debug_report == K_DEBUG_REPORT_ALL || debug_report == i_row {
                        self.debug_report_row_price_sum(i_row, multiplier, self.start_[i_row as usize + 1], &mut report_sum);
                    }
                }
            }
            sum.cleanup(|_, x| x.abs() <= K_HIGHS_TINY);
            *result_index = std::mem::take(&mut sum.nonzeroinds);
            let result_num_nz = result_index.len();
            result_value.reserve(result_num_nz);
            for i in 0..result_num_nz {
                result_value.push(sum.get_value(result_index[i]));
            }
        }
    }

    /// `createRowwisePartitioned(matrix, in_partition)`: the row-wise copy
    /// of a column-wise matrix with, in each row, the entries of columns in
    /// the partition first (all columns when `in_partition` is `None`).
    pub fn create_rowwise_partitioned(&mut self, matrix: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        debug_assert!(matrix.is_colwise());
        let in_part = |i_col: usize| match in_partition {
            None => true,
            Some(p) => p[i_col] != 0,
        };
        let num_col = matrix.num_col_;
        let num_row = matrix.num_row_;
        let num_nz = matrix.num_nz();
        let a_start = &matrix.start_;
        let a_index = &matrix.index_;
        let a_value = &matrix.value_;
        let nr = num_row as usize;
        let mut ar_end: Vec<HighsInt> = vec![0; nr];
        self.start_.resize(nr + 1, 0);
        self.p_end_ = vec![0; nr];
        for i_col in 0..num_col as usize {
            for i_el in a_start[i_col]..a_start[i_col + 1] {
                let i_row = a_index[i_el as usize] as usize;
                if in_part(i_col) {
                    self.p_end_[i_row] += 1;
                } else {
                    ar_end[i_row] += 1;
                }
            }
        }
        self.start_[0] = 0;
        for i_row in 0..nr {
            self.start_[i_row + 1] = self.start_[i_row] + self.p_end_[i_row] + ar_end[i_row];
        }
        for i_row in 0..nr {
            ar_end[i_row] = self.start_[i_row] + self.p_end_[i_row];
            self.p_end_[i_row] = self.start_[i_row];
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
        for i_col in 0..num_col as usize {
            let in_p = in_part(i_col);
            for i_el in a_start[i_col]..a_start[i_col + 1] {
                let i_row = a_index[i_el as usize] as usize;
                let i_to_el = if in_p {
                    let e = self.p_end_[i_row];
                    self.p_end_[i_row] += 1;
                    e
                } else {
                    let e = ar_end[i_row];
                    ar_end[i_row] += 1;
                    e
                };
                self.index_[i_to_el as usize] = i_col as HighsInt;
                self.value_[i_to_el as usize] = a_value[i_el as usize];
            }
        }
        self.format_ = MatrixFormat::RowwisePartitioned;
        self.num_col_ = num_col;
        self.num_row_ = num_row;
    }

    /// `debugPartitionOk(in_partition)`.
    pub fn debug_partition_ok(&self, in_partition: &[i8]) -> bool {
        for i_row in 0..self.num_row_ as usize {
            for i_el in self.start_[i_row]..self.p_end_[i_row] {
                if in_partition[self.index_[i_el as usize] as usize] == 0 {
                    return false;
                }
            }
            for i_el in self.p_end_[i_row]..self.start_[i_row + 1] {
                if in_partition[self.index_[i_el as usize] as usize] != 0 {
                    return false;
                }
            }
        }
        true
    }

    /// `priceByColumn(quad_precision, result, column, debug_report)`.
    pub fn price_by_column(&self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        if debug_report >= K_DEBUG_REPORT_ALL {
            printf("\nHighsSparseMatrix::priceByColumn:\n", &[]);
        }
        result.count = 0;
        for i_col in 0..self.num_col_ {
            let c = i_col as usize;
            let mut value = 0.0;
            if quad_precision {
                let mut quad_value = HighsCDouble::new(0.0);
                for i_el in self.start_[c]..self.start_[c + 1] {
                    quad_value
                        .add_assign_f64(column.array[self.index_[i_el as usize] as usize] * self.value_[i_el as usize]);
                }
                value = quad_value.to_f64();
            } else {
                for i_el in self.start_[c]..self.start_[c + 1] {
                    value += column.array[self.index_[i_el as usize] as usize] * self.value_[i_el as usize];
                }
            }
            if value.abs() > K_HIGHS_TINY {
                result.array[c] = value;
                result.index[result.count as usize] = i_col;
                result.count += 1;
            }
        }
    }

    /// `priceByRow(quad_precision, result, column, debug_report)`: always
    /// hyper-sparse, never switching. The debug report level is not passed
    /// on, as in the original.
    pub fn price_by_row(&self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        if debug_report >= K_DEBUG_REPORT_ALL {
            printf("\nHighsSparseMatrix::priceByRow:\n", &[]);
        }
        self.price_by_row_with_switch(quad_precision, result, column, -K_HIGHS_INF, 0, K_HIGHS_INF, K_DEBUG_REPORT_OFF);
    }

    /// `to_iEl` of a row: the partition end or the row end.
    #[inline(always)]
    fn row_end_for_price(&self, i_row: usize) -> HighsInt {
        if self.format_ == MatrixFormat::RowwisePartitioned {
            self.p_end_[i_row]
        } else {
            self.start_[i_row + 1]
        }
    }

    /// `priceByRowWithSwitch(quad_precision, result, column,
    /// expected_density, from_index, switch_density, debug_report)`:
    /// hyper-sparse row pricing that switches to a dense result when the
    /// result fills up.
    #[allow(clippy::too_many_arguments)]
    pub fn price_by_row_with_switch(
        &self,
        quad_precision: bool,
        result: &mut HVector,
        column: &HVector,
        expected_density: f64,
        from_index: HighsInt,
        switch_density: f64,
        debug_report: HighsInt,
    ) {
        let mut sum = HighsSparseVectorSum::default();
        if quad_precision {
            sum.set_dimension(self.num_col_);
        }
        if debug_report >= K_DEBUG_REPORT_ALL {
            printf("\nHighsSparseMatrix::priceByRowWithSwitch\n", &[]);
        }
        let mut next_index = from_index;
        if expected_density <= K_HYPER_PRICE_DENSITY {
            let inv_num_col = 1.0 / self.num_col_ as f64;
            for ix in next_index..column.count {
                let i_row = column.index[ix as usize];
                let r = i_row as usize;
                let to_i_el = self.row_end_for_price(r);
                let row_num_nz = to_i_el - self.start_[r];
                let local_density = (1.0 * result.count as f64) * inv_num_col;
                let switch_to_dense = result.count + row_num_nz >= self.num_col_ || local_density > switch_density;
                if switch_to_dense {
                    break;
                }
                let multiplier = column.array[r];
                if debug_report == K_DEBUG_REPORT_ALL || debug_report == i_row {
                    self.debug_report_row_price(i_row, multiplier, to_i_el, &result.array);
                }
                if multiplier != 0.0 {
                    if quad_precision {
                        for i_el in self.start_[r]..to_i_el {
                            sum.add(self.index_[i_el as usize], multiplier * self.value_[i_el as usize]);
                        }
                    } else {
                        for i_el in self.start_[r]..to_i_el {
                            let i_col = self.index_[i_el as usize];
                            let c = i_col as usize;
                            let value0 = result.array[c];
                            let value1 = value0 + multiplier * self.value_[i_el as usize];
                            if value0 == 0.0 {
                                result.index[result.count as usize] = i_col;
                                result.count += 1;
                            }
                            result.array[c] = tiny_to_zero(value1);
                        }
                    }
                }
                next_index = ix + 1;
            }
        }
        if quad_precision {
            sum.cleanup(|_, x| x.abs() <= K_HIGHS_TINY);
        }
        if next_index < column.count {
            if quad_precision {
                let mut result_array = std::mem::take(&mut sum.values);
                self.price_by_row_dense_result_quad(&mut result_array, column, next_index, K_DEBUG_REPORT_OFF);
                result.count = 0;
                for i_col in 0..self.num_col_ {
                    let c = i_col as usize;
                    let value1 = result_array[c].to_f64();
                    if value1.abs() < K_HIGHS_TINY {
                        result.array[c] = 0.0;
                    } else {
                        result.array[c] = value1;
                        result.index[result.count as usize] = i_col;
                        result.count += 1;
                    }
                }
            } else {
                self.price_by_row_dense_result(&mut result.array, column, next_index, K_DEBUG_REPORT_OFF);
                result.count = 0;
                for i_col in 0..self.num_col_ {
                    let c = i_col as usize;
                    let value1 = result.array[c];
                    if value1.abs() < K_HIGHS_TINY {
                        result.array[c] = 0.0;
                    } else {
                        result.index[result.count as usize] = i_col;
                        result.count += 1;
                    }
                }
            }
        } else if quad_precision {
            result.index = std::mem::take(&mut sum.nonzeroinds);
            let result_num_nz = result.index.len() as HighsInt;
            result.index.resize(self.num_col_ as usize, 0);
            result.count = result_num_nz;
            for i in 0..result_num_nz as usize {
                let i_row = result.index[i];
                result.array[i_row as usize] = sum.get_value(i_row);
            }
        } else {
            result.tight();
        }
    }

    /// `update(var_in, var_out, matrix)`: move the entering column out of
    /// and the leaving column into the partition of each of its rows.
    pub fn update(&mut self, var_in: HighsInt, var_out: HighsInt, matrix: &HighsSparseMatrix) {
        if var_in < self.num_col_ {
            for i_el in matrix.start_[var_in as usize]..matrix.start_[var_in as usize + 1] {
                let r = matrix.index_[i_el as usize] as usize;
                let mut i_find = self.start_[r];
                self.p_end_[r] -= 1;
                let i_swap = self.p_end_[r];
                while self.index_[i_find as usize] != var_in {
                    i_find += 1;
                }
                self.index_.swap(i_find as usize, i_swap as usize);
                self.value_.swap(i_find as usize, i_swap as usize);
            }
        }
        if var_out < self.num_col_ {
            for i_el in matrix.start_[var_out as usize]..matrix.start_[var_out as usize + 1] {
                let r = matrix.index_[i_el as usize] as usize;
                let mut i_find = self.p_end_[r];
                let i_swap = self.p_end_[r];
                self.p_end_[r] += 1;
                while self.index_[i_find as usize] != var_out {
                    i_find += 1;
                }
                self.index_.swap(i_find as usize, i_swap as usize);
                self.value_.swap(i_find as usize, i_swap as usize);
            }
        }
    }

    /// `computeDot(array, use_col)`: a structural column or a slack.
    pub fn compute_dot(&self, array: &[f64], use_col: HighsInt) -> f64 {
        let mut result = 0.0;
        if use_col < self.num_col_ {
            for i_el in self.start_[use_col as usize]..self.start_[use_col as usize + 1] {
                result += array[self.index_[i_el as usize] as usize] * self.value_[i_el as usize];
            }
        } else {
            result = array[(use_col - self.num_col_) as usize];
        }
        result
    }

    /// `computeDot(column, use_col)`.
    pub fn compute_dot_hvector(&self, column: &HVector, use_col: HighsInt) -> f64 {
        self.compute_dot(&column.array, use_col)
    }

    /// `collectAj(column, use_col, multiplier)`: add a multiple of a
    /// structural column or a slack to `column`.
    pub fn collect_aj(&self, column: &mut HVector, use_col: HighsInt, multiplier: f64) {
        let mut add = |i_row: HighsInt, term: f64| {
            let r = i_row as usize;
            let value0 = column.array[r];
            let value1 = value0 + term;
            if value0 == 0.0 {
                column.index[column.count as usize] = i_row;
                column.count += 1;
            }
            column.array[r] = tiny_to_zero(value1);
        };
        if use_col < self.num_col_ {
            for i_el in self.start_[use_col as usize]..self.start_[use_col as usize + 1] {
                add(self.index_[i_el as usize], multiplier * self.value_[i_el as usize]);
            }
        } else {
            add(use_col - self.num_col_, multiplier);
        }
    }

    /// `priceByRowDenseResult(result, column, from_index, debug_report)`.
    pub fn price_by_row_dense_result(&self, result: &mut [f64], column: &HVector, from_index: HighsInt, debug_report: HighsInt) {
        for ix in from_index..column.count {
            let i_row = column.index[ix as usize];
            let r = i_row as usize;
            let multiplier = column.array[r];
            let to_i_el = self.row_end_for_price(r);
            if debug_report == K_DEBUG_REPORT_ALL || debug_report == i_row {
                self.debug_report_row_price(i_row, multiplier, to_i_el, result);
            }
            for i_el in self.start_[r]..to_i_el {
                let c = self.index_[i_el as usize] as usize;
                let value0 = result[c];
                let value1 = value0 + multiplier * self.value_[i_el as usize];
                result[c] = tiny_to_zero(value1);
            }
        }
    }

    /// `priceByRowDenseResult(result, column, from_index, debug_report)`
    /// for a `HighsCDouble` result. The debug level is unused here, as in
    /// the original.
    pub fn price_by_row_dense_result_quad(
        &self,
        result: &mut [HighsCDouble],
        column: &HVector,
        from_index: HighsInt,
        _debug_report: HighsInt,
    ) {
        for ix in from_index..column.count {
            let r = column.index[ix as usize] as usize;
            let multiplier = column.array[r];
            let to_i_el = self.row_end_for_price(r);
            for i_el in self.start_[r]..to_i_el {
                let c = self.index_[i_el as usize] as usize;
                let value0 = result[c];
                let value1 = value0.add_f64(multiplier * self.value_[i_el as usize]);
                result[c] =
                    if value1.to_f64().abs() < K_HIGHS_TINY { HighsCDouble::new(K_HIGHS_ZERO) } else { value1 };
            }
        }
    }

    fn debug_report_row_price_with<F: FnMut(HighsInt, f64) -> f64>(
        &self,
        i_row: HighsInt,
        multiplier: f64,
        to_i_el: HighsInt,
        mut entry_value: F,
    ) {
        printf("Row %d: value = %11.4g", &[int(i_row), Arg::F(multiplier)]);
        let mut num_print: HighsInt = 0;
        for i_el in self.start_[i_row as usize]..to_i_el {
            let i_col = self.index_[i_el as usize];
            let v = entry_value(i_col, multiplier * self.value_[i_el as usize]);
            if num_print % 5 == 0 {
                printf("\n", &[]);
            }
            printf("[%4d %11.4g] ", &[int(i_col), Arg::F(v)]);
            num_print += 1;
        }
        printf("\n", &[]);
    }

    /// `debugReportRowPrice(iRow, multiplier, to_iEl, result)`.
    pub fn debug_report_row_price(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, result: &[f64]) {
        if self.start_[i_row as usize] >= to_i_el {
            return;
        }
        self.debug_report_row_price_with(i_row, multiplier, to_i_el, |i_col, term| {
            tiny_to_zero(result[i_col as usize] + term)
        });
    }

    /// `debugReportRowPrice(iRow, multiplier, to_iEl, result)` for a
    /// `HighsCDouble` result.
    pub fn debug_report_row_price_quad(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, result: &[HighsCDouble]) {
        if self.start_[i_row as usize] >= to_i_el {
            return;
        }
        self.debug_report_row_price_with(i_row, multiplier, to_i_el, |i_col, term| {
            tiny_to_zero(result[i_col as usize].to_f64() + term)
        });
    }

    /// `debugReportRowPrice(iRow, multiplier, to_iEl, sum)`: adds into `sum`.
    pub fn debug_report_row_price_sum(
        &self,
        i_row: HighsInt,
        multiplier: f64,
        to_i_el: HighsInt,
        sum: &mut HighsSparseVectorSum,
    ) {
        if self.start_[i_row as usize] >= to_i_el {
            return;
        }
        if multiplier == 0.0 {
            return;
        }
        self.debug_report_row_price_with(i_row, multiplier, to_i_el, |i_col, term| {
            sum.add(i_col, term);
            sum.get_value(i_col)
        });
    }

    /// `legalDimensions(log_options)`.
    pub fn legal_dimensions(&self, log_options: &HighsLogOptions) -> bool {
        legal_matrix_dimensions(
            log_options,
            b"HighsSparseMatrix",
            &self.name_,
            self.num_vec(),
            self.format_ == MatrixFormat::RowwisePartitioned,
            &self.start_,
            &self.p_end_,
            &self.index_,
            &self.value_,
        )
    }

    /// `trimDimensions(log_options)`.
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        let num_vec = self.num_vec();
        let partitioned = self.format_ == MatrixFormat::RowwisePartitioned;
        let name = self.name_.clone();
        trim_matrix_dimensions(
            log_options,
            b"HighsSparseMatrix",
            &name,
            num_vec,
            partitioned,
            &mut self.start_,
            &mut self.p_end_,
            &mut self.index_,
            &mut self.value_,
        )
    }
}
