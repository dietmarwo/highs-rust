//! Port of `highs/model/HighsHessian.{h,cpp}`: the struct, `clear` and the
//! queries (Phase 3); deletion, products, objective values, the square
//! form, dimension checks, assessment and the oracle check (Phase 5).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::lp_data::hconst::HessianFormat;
use crate::lp_data::hstruct::HessianOracle;
use crate::util::highs_int::HighsInt;

/// `HighsHessian`.
#[derive(Clone, Debug)]
pub struct HighsHessian {
    pub name_: Vec<u8>,
    pub dim_: HighsInt,
    pub format_: HessianFormat,
    pub start_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
    pub oracle_: HessianOracle,
}

impl Default for HighsHessian {
    fn default() -> Self {
        Self::new()
    }
}

impl HighsHessian {
    /// `HighsHessian() { clear(); }`.
    pub fn new() -> Self {
        let mut h = HighsHessian {
            name_: Vec::new(),
            dim_: 0,
            format_: HessianFormat::Triangular,
            start_: Vec::new(),
            index_: Vec::new(),
            value_: Vec::new(),
            oracle_: HessianOracle::default(),
        };
        h.clear();
        h
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.name_ = b"Hessian".to_vec();
        self.dim_ = 0;
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
        self.format_ = HessianFormat::Triangular;
        self.start_.push(0);
        self.oracle_.clear();
    }

    /// `isOracle()`.
    pub fn is_oracle(&self) -> bool {
        self.oracle_.call_.is_some()
    }

    /// `formatOk()`.
    pub fn format_ok(&self) -> bool {
        self.format_ == HessianFormat::Triangular || self.format_ == HessianFormat::Square
    }
}

// ------------------------------------------------------------- Phase 5 --

use crate::cxx::printf::{printf, Arg};
use crate::io::highs_io::{highs_format_to_string, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HighsLogType, K_HIGHS_INF, K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HIGHSINT_FORMAT;
use crate::util::highs_matrix_utils::{legal_matrix_dimensions, trim_matrix_dimensions};
use crate::util::highs_random::HighsRandom;
use crate::util::highs_utils::{limits, update_out_in_index, HighsIndexCollection};

impl PartialEq for HighsHessian {
    /// `operator==`: dimension, starts, indices and values.
    fn eq(&self, hessian: &HighsHessian) -> bool {
        let mut equal = true;
        equal = self.dim_ == hessian.dim_ && equal;
        equal = self.start_ == hessian.start_ && equal;
        equal = self.index_ == hessian.index_ && equal;
        equal = self.value_ == hessian.value_ && equal;
        equal
    }
}

fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

impl HighsHessian {
    /// `exactResize()`.
    pub fn exact_resize(&mut self) {
        if self.dim_ != 0 {
            self.start_.resize((self.dim_ + 1) as usize, 0);
            let num_nz = self.start_[self.dim_ as usize];
            self.index_.resize(num_nz as usize, 0);
            self.value_.resize(num_nz as usize, 0.0);
        } else if !self.is_oracle() {
            self.clear();
        }
    }

    /// `deleteCols(index_collection)`: removes the rows and columns of a
    /// triangular Hessian; a Hessian left without nonzeros is cleared.
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        if self.dim_ == 0 || self.is_oracle() {
            return;
        }
        let (from_k, to_k) = limits(index_collection);
        if from_k > to_k {
            return;
        }
        let (mut delete_from_col, mut delete_to_col, mut keep_from_col, mut keep_to_col) = (0, 0, 0, -1);
        let mut current_set_entry: HighsInt = 0;
        let mut new_index: Vec<HighsInt> = vec![-1; self.dim_ as usize];
        let mut new_dim: HighsInt = 0;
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
                for i_col in 0..delete_from_col {
                    new_index[i_col as usize] = new_dim;
                    new_dim += 1;
                }
            }
            for i_col in keep_from_col..=keep_to_col {
                new_index[i_col as usize] = new_dim;
                new_dim += 1;
            }
            if keep_to_col >= self.dim_ - 1 {
                break;
            }
        }
        keep_to_col = -1;
        current_set_entry = 0;
        new_dim = 0;
        let mut new_num_nz: HighsInt = 0;
        let mut new_num_entries: HighsInt = 0;
        let save_start = self.start_.clone();
        let mut copy_col = |h: &mut HighsHessian, i_col: HighsInt, new_dim: &mut HighsInt| {
            for i_el in save_start[i_col as usize]..save_start[i_col as usize + 1] {
                let i_row = new_index[h.index_[i_el as usize] as usize];
                if i_row < 0 {
                    continue;
                }
                let e = new_num_entries as usize;
                h.index_[e] = i_row;
                h.value_[e] = h.value_[i_el as usize];
                if h.value_[e] != 0.0 {
                    new_num_nz += 1;
                }
                new_num_entries += 1;
            }
            *new_dim += 1;
            h.start_[*new_dim as usize] = new_num_entries;
        };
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
                for i_col in 0..delete_from_col {
                    copy_col(self, i_col, &mut new_dim);
                }
            }
            for i_col in keep_from_col..=keep_to_col {
                copy_col(self, i_col, &mut new_dim);
            }
            if keep_to_col >= self.dim_ - 1 {
                break;
            }
        }
        self.dim_ = new_dim;
        if new_num_nz == 0 {
            self.clear();
        } else {
            self.exact_resize();
        }
    }

    /// `scaleOk(hessian_scale, small_matrix_value, large_matrix_value)`.
    pub fn scale_ok(&self, hessian_scale: HighsInt, small_matrix_value: f64, large_matrix_value: f64) -> bool {
        if self.dim_ == 0 {
            return true;
        }
        if self.is_oracle() {
            return false;
        }
        let hessian_scale_value = crate::cxx::libm::pow(2.0, hessian_scale as f64);
        for i_el in 0..self.start_[self.dim_ as usize] as usize {
            let abs_new_value = (self.value_[i_el] * hessian_scale_value).abs();
            if abs_new_value >= large_matrix_value {
                return false;
            }
            if abs_new_value <= small_matrix_value {
                return false;
            }
        }
        true
    }

    /// `dim()`: the oracle's dimension for an oracle.
    pub fn dim(&self) -> HighsInt {
        if self.is_oracle() {
            self.oracle_.dim_
        } else {
            self.dim_
        }
    }

    /// `numNz()`: 0 for an oracle.
    pub fn num_nz(&self) -> HighsInt {
        if self.is_oracle() {
            return 0;
        }
        self.start_[self.dim_ as usize]
    }

    /// `print(message)`: to standard output.
    pub fn print(&self, message: &[u8]) {
        if self.is_oracle() {
            printf("Hessian is represented via an oracle\n", &[]);
            return;
        }
        let num_nz = self.num_nz();
        let f = HIGHSINT_FORMAT;
        printf(
            &format!("%s Hessian of dimension %{f} and %{f} entries: %s\n"),
            &[
                Arg::S(if self.format_ == HessianFormat::Triangular { b"Triangular" } else { b"Square" }),
                Arg::I(self.dim_ as i64),
                Arg::I(num_nz as i64),
                Arg::S(message),
            ],
        );
        printf(
            "Start; Index; Value of sizes %d; %d; %d\n",
            &[
                Arg::I(self.start_.len() as i32 as i64),
                Arg::I(self.index_.len() as i32 as i64),
                Arg::I(self.value_.len() as i32 as i64),
            ],
        );
        if self.dim_ <= 0 {
            return;
        }
        printf(" Row|", &[]);
        for i_col in 0..self.dim_ as i32 {
            printf(" %4d", &[Arg::I(i_col as i64)]);
        }
        printf("\n", &[]);
        printf("-----", &[]);
        for _ in 0..self.dim_ as i32 {
            printf("-----", &[]);
        }
        printf("\n", &[]);
        let mut col: Vec<Vec<u8>> = vec![Vec::new(); self.dim_ as usize];
        for i_col in 0..self.dim_ as usize {
            for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                col[self.index_[i_el as usize] as usize] =
                    highs_format_to_string("%4g", &[Arg::F(self.value_[i_el as usize])]);
            }
            printf("%4d|", &[int(i_col as HighsInt)]);
            for i_row in 0..self.dim_ as usize {
                printf(" %4s", &[Arg::S(&col[i_row])]);
            }
            printf("\n", &[]);
            for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                col[self.index_[i_el as usize] as usize] = Vec::new();
            }
        }
    }

    /// `formFromOracle()`: the triangular Hessian of the oracle's packed
    /// columns, with an explicit (possibly zero) diagonal entry first.
    pub fn form_from_oracle(&mut self) {
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
        let mut col_nnz: HighsInt = 0;
        let dim = self.oracle_.dim_;
        let mut index: Vec<HighsInt> = vec![0; dim as usize];
        let mut value: Vec<f64> = vec![0.0; dim as usize];
        let mut hessian_nnz: HighsInt = 0;
        self.dim_ = dim;
        self.format_ = HessianFormat::Triangular;
        self.start_.push(hessian_nnz);
        for i_col in 0..dim {
            self.oracle_.get_packed_column(i_col, &mut col_nnz, &mut index, &mut value);
            let diag_el = hessian_nnz as usize;
            hessian_nnz += 1;
            self.index_.push(i_col);
            self.value_.push(0.0);
            for i_x in 0..col_nnz as usize {
                let i_row = index[i_x];
                let entry = value[i_x];
                value[i_x] = 0.0;
                if i_row == i_col {
                    self.value_[diag_el] = entry;
                } else if i_row > i_col {
                    self.index_.push(i_row);
                    self.value_.push(entry);
                    hessian_nnz += 1;
                }
            }
            self.start_.push(hessian_nnz);
        }
    }

    /// `product(solution, product)`: `Q x`; a triangular Hessian counts its
    /// off-diagonal entries twice.
    pub fn product(&self, solution: &[f64], product: &mut Vec<f64>) {
        let dim = self.dim();
        if dim <= 0 {
            return;
        }
        *product = vec![0.0; dim as usize];
        if self.is_oracle() {
            self.oracle_.product_dense(solution, product);
            return;
        }
        let triangular = self.format_ == HessianFormat::Triangular;
        for i_col in 0..dim as usize {
            for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                let i_row = self.index_[i_el as usize] as usize;
                let v = self.value_[i_el as usize];
                product[i_row] += v * solution[i_col];
                if triangular && i_row != i_col {
                    product[i_col] += v * solution[i_row];
                }
            }
        }
    }

    /// `alphaProductPlusY(alpha, x, y)`: `y += alpha Q x`, each term as
    /// `(alpha * value) * x`. Domain: not an oracle.
    pub fn alpha_product_plus_y(&self, alpha: f64, x: &[f64], y: &mut [f64]) {
        if self.dim_ <= 0 {
            return;
        }
        let triangular = self.format_ == HessianFormat::Triangular;
        for i_col in 0..self.dim_ as usize {
            for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                let i_row = self.index_[i_el as usize] as usize;
                let v = self.value_[i_el as usize];
                y[i_row] += alpha * v * x[i_col];
                if triangular && i_row != i_col {
                    y[i_col] += alpha * v * x[i_row];
                }
            }
        }
    }

    /// `objectiveValue(solution)`: `0.5 x'Qx`.
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        let dim = self.dim();
        let mut q_solution = vec![0.0; dim.max(0) as usize];
        self.product(solution, &mut q_solution);
        let mut objective_function_value = 0.0;
        for i_col in 0..dim.max(0) as usize {
            objective_function_value += solution[i_col] * q_solution[i_col];
        }
        objective_function_value *= 0.5;
        objective_function_value
    }

    /// `objectiveCDoubleValue(solution)`: `0.5 x'Qx` of a triangular Hessian
    /// whose columns start with the diagonal, accumulated in `HighsCDouble`.
    pub fn objective_cdouble_value(&self, solution: &[f64]) -> HighsCDouble {
        if self.is_oracle() {
            return HighsCDouble::new(self.objective_value(solution));
        }
        // The original assumes that each column starts with its diagonal
        // (assessHessian ensures it). A trailing empty column makes it read
        // `value_[num_nz]`, past the end: undefined behaviour, recorded.
        if self.dim_ > 0 && self.start_[self.dim_ as usize - 1] as usize >= self.value_.len() {
            crate::cxx::ub::note("objectiveCDoubleValue reads past the Hessian values (empty last column)");
            return HighsCDouble::new(0.0);
        }
        let mut v = HighsCDouble::new(0.0);
        for i_col in 0..self.dim_ as usize {
            let i_el = self.start_[i_col] as usize;
            v.add_assign_f64(0.5 * solution[i_col] * self.value_[i_el] * solution[i_col]);
            for i_el in self.start_[i_col] + 1..self.start_[i_col + 1] {
                v.add_assign_f64(
                    solution[i_col] * self.value_[i_el as usize] * solution[self.index_[i_el as usize] as usize],
                );
            }
        }
        v
    }

    /// `isDiagonal()`: false for an oracle.
    pub fn is_diagonal(&self) -> bool {
        if self.is_oracle() {
            return false;
        }
        for i_col in 0..self.dim_ as usize {
            for i_el in self.start_[i_col]..self.start_[i_col + 1] {
                if self.index_[i_el as usize] != i_col as HighsInt {
                    return false;
                }
            }
        }
        true
    }

    /// `diag(i)`.
    pub fn diag(&self, i: HighsInt) -> f64 {
        self.diagonal(i)
    }

    /// `diagonal(i)`: the first entry of column `i` (the diagonal of a
    /// normalised Hessian). The original only asserts that the column
    /// starts with its diagonal entry; a column without entries (left by
    /// `assess` removing small values, H65) gives the next column's first
    /// value, or a read past the values for the last column: noted, and
    /// zero here.
    pub fn diagonal(&self, i: HighsInt) -> f64 {
        if self.is_oracle() {
            return self.oracle_.diagonal(i);
        }
        match self.value_.get(self.start_[i as usize] as usize) {
            Some(&v) => v,
            None => {
                crate::cxx::ub::note("H65: HighsHessian::diagonal reads past the Hessian's values");
                0.0
            }
        }
    }

    /// `toSquare()`: the square form of a triangular Hessian whose columns
    /// start with the diagonal. The result has the default name.
    pub fn to_square(&self) -> HighsHessian {
        if self.is_oracle() || self.format_ == HessianFormat::Square {
            return self.clone();
        }
        let dim = self.dim_ as usize;
        let mut iwork: Vec<HighsInt> = vec![0; dim];
        for i_col in 0..dim {
            for i_el in self.start_[i_col] + 1..self.start_[i_col + 1] {
                iwork[self.index_[i_el as usize] as usize] += 1;
            }
        }
        let mut sq = HighsHessian::new();
        sq.format_ = HessianFormat::Square;
        sq.dim_ = self.dim_;
        sq.start_[0] = 0;
        for i_col in 0..dim {
            let col_nnz = iwork[i_col] + self.start_[i_col + 1] - self.start_[i_col];
            let s = sq.start_[i_col] + col_nnz;
            sq.start_.push(s);
            iwork[i_col] = sq.start_[i_col] + 1;
        }
        let nnz = sq.num_nz() as usize;
        sq.index_.resize(nnz, 0);
        sq.value_.resize(nnz, 0.0);
        for i_col in 0..dim {
            let mut i_el = self.start_[i_col] as usize;
            let square_i_el = sq.start_[i_col] as usize;
            sq.index_[square_i_el] = i_col as HighsInt;
            sq.value_[square_i_el] = self.value_[i_el];
            i_el += 1;
            while i_el < self.start_[i_col + 1] as usize {
                let i_row = self.index_[i_el] as usize;
                let value = self.value_[i_el];
                let e = iwork[i_col] as usize;
                sq.index_[e] = i_row as HighsInt;
                sq.value_[e] = value;
                iwork[i_col] += 1;
                let e = iwork[i_row] as usize;
                sq.index_[e] = i_col as HighsInt;
                sq.value_[e] = value;
                iwork[i_row] += 1;
                i_el += 1;
            }
        }
        sq
    }

    /// `legalDimensions(log_options)`.
    pub fn legal_dimensions(&self, log_options: &HighsLogOptions) -> bool {
        legal_matrix_dimensions(
            log_options,
            b"HighsHessian",
            &self.name_,
            self.dim_,
            false,
            &self.start_,
            &[],
            &self.index_,
            &self.value_,
        )
    }

    /// `trimDimensions(log_options)`.
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        let mut p_end: Vec<HighsInt> = Vec::new();
        let name = self.name_.clone();
        trim_matrix_dimensions(
            log_options,
            b"HighsHessian",
            &name,
            self.dim_,
            false,
            &mut self.start_,
            &mut p_end,
            &mut self.index_,
            &mut self.value_,
        )
    }

    /// `assess(options, col_names)`.
    pub fn assess(&mut self, options: &HighsOptions, col_names: Option<&[Vec<u8>]>) -> HighsStatus {
        crate::model::highs_hessian_utils::assess_hessian(self, options, col_names)
    }

    /// `negate()`.
    pub fn negate(&mut self) {
        if self.is_oracle() {
            self.oracle_.multiplier_ *= -1.0;
        }
        for i_el in 0..self.num_nz() as usize {
            self.value_[i_el] *= -1.0;
        }
    }

    /// `checkOracle(log_options, exit_on_first_error)`: compares the
    /// oracle's entries, columns and products with the square Hessian built
    /// from its entries.
    pub fn check_oracle(&self, log_options: &HighsLogOptions, exit_on_first_error: bool) -> HighsStatus {
        if !self.is_oracle() {
            highs_log_user(log_options, HighsLogType::Error, "Hessian oracle is not defined\n", &[]);
            return HighsStatus::Error;
        }
        let oracle = &self.oracle_;
        let dim = oracle.dim_;
        let d = dim.max(0) as usize;
        let mut index: Vec<HighsInt> = vec![0; d];
        let mut value: Vec<f64> = vec![0.0; d];
        let mut oracle_value: Vec<f64> = vec![0.0; d];
        if !oracle.has_product_call() {
            highs_log_user(log_options, HighsLogType::Error, "Hessian oracle has no product call\n", &[]);
            return HighsStatus::Error;
        }
        let mut warning_found = false;
        let mut error_found = false;
        let mut hessian = HighsHessian::new();
        hessian.dim_ = dim;
        hessian.format_ = HessianFormat::Square;
        for i_col in 0..dim {
            for i_row in 0..dim {
                let v = oracle.entry(i_col, i_row);
                if v != 0.0 {
                    hessian.index_.push(i_row);
                    hessian.value_.push(v);
                }
            }
            hessian.start_.push(hessian.index_.len() as HighsInt);
        }
        let mut num_illegal_asymmetry: HighsInt = 0;
        let mut min_illegal_asymmetry = K_HIGHS_INF;
        let mut max_illegal_asymmetry = 0.0;
        let mut num_ok_asymmetry: HighsInt = 0;
        let mut min_ok_asymmetry = K_HIGHS_INF;
        let mut max_ok_asymmetry = 0.0;
        let mut asymmetry_check = |asymmetry: f64| {
            if asymmetry > K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE {
                num_illegal_asymmetry += 1;
                min_illegal_asymmetry = crate::cxx::min(asymmetry, min_illegal_asymmetry);
                max_illegal_asymmetry = crate::cxx::max(asymmetry, max_illegal_asymmetry);
            } else if asymmetry != 0.0 {
                num_ok_asymmetry += 1;
                min_ok_asymmetry = crate::cxx::min(asymmetry, min_ok_asymmetry);
                max_ok_asymmetry = crate::cxx::max(asymmetry, max_ok_asymmetry);
            }
        };
        let column_values_equal = |i_col: HighsInt, i_row: HighsInt, oracle_v: f64, true_v: f64| -> bool {
            if oracle_v == true_v {
                return true;
            }
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "Hessian oracle yields column %d value %d of %g, not %g\n",
                &[int(i_col), int(i_row), Arg::F(oracle_v), Arg::F(true_v)],
            );
            false
        };
        let product_values_close = |i_col: HighsInt, i_row: HighsInt, oracle_v: f64, true_v: f64, tolerance: f64| -> bool {
            let delta = (oracle_v - true_v).abs() / (1.0 + true_v.abs());
            if delta <= tolerance {
                return true;
            }
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "Hessian oracle product %d yields value %d of %g, not %g, a relative difference of %g\n",
                &[int(i_col), int(i_row), Arg::F(oracle_v), Arg::F(true_v), Arg::F(delta)],
            );
            false
        };
        let hs = &hessian.start_;
        let hi = &hessian.index_;
        let hv = &hessian.value_;
        let mut column: Vec<f64> = vec![0.0; d];
        for i_col in 0..d {
            for i_el in hs[i_col]..hs[i_col + 1] {
                let i_row = hi[i_el as usize] as usize;
                if i_row > i_col {
                    column[i_row] = hv[i_el as usize];
                }
            }
            for i_x in i_col + 1..d {
                for i_el in hs[i_x]..hs[i_x + 1] {
                    if hi[i_el as usize] as usize == i_col {
                        asymmetry_check((column[i_x] - hv[i_el as usize]).abs());
                        column[i_x] = 0.0;
                        break;
                    }
                }
            }
            for i_el in hs[i_col]..hs[i_col + 1] {
                let i_row = hi[i_el as usize] as usize;
                if i_row <= i_col {
                    continue;
                }
                asymmetry_check(column[i_row].abs());
            }
        }
        let tol = Arg::F(K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE);
        let plural = |n: HighsInt| Arg::S(if n == 1 { b"y" } else { b"ies" });
        if num_ok_asymmetry != 0 {
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "Hessian oracle contains %d non-symmetr%s in [%.2g, %.2g] within tolerance of %.1g\n",
                &[int(num_ok_asymmetry), plural(num_ok_asymmetry), Arg::F(min_ok_asymmetry), Arg::F(max_ok_asymmetry), tol],
            );
            warning_found = true;
        }
        if num_illegal_asymmetry != 0 {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "Hessian oracle contains %d non-symmetr%s in [%.2g, %.2g] exceeding tolerance of %.1g\n",
                &[
                    int(num_illegal_asymmetry),
                    plural(num_illegal_asymmetry),
                    Arg::F(min_illegal_asymmetry),
                    Arg::F(max_illegal_asymmetry),
                    tol,
                ],
            );
            if exit_on_first_error {
                return HighsStatus::Error;
            }
            error_found = true;
        }
        let mut check: Vec<f64> = vec![0.0; d];
        let mut random = HighsRandom::new(0);
        for i_col in 0..d {
            value[i_col] = random.fraction();
            for i_el in hs[i_col]..hs[i_col + 1] {
                check[hi[i_el as usize] as usize] += hv[i_el as usize] * value[i_col];
            }
        }
        oracle.product_sparse(dim, None, &value, &mut oracle_value);
        for i_col in 0..d {
            if !product_values_close(-1, i_col as HighsInt, oracle_value[i_col], check[i_col], 0.0) {
                if exit_on_first_error {
                    return HighsStatus::Error;
                }
                error_found = true;
            }
            oracle_value[i_col] = 0.0;
        }
        oracle.product_dense(&value, &mut oracle_value);
        for i_col in 0..d {
            if !product_values_close(-1, i_col as HighsInt, oracle_value[i_col], check[i_col], 0.0) {
                if exit_on_first_error {
                    return HighsStatus::Error;
                }
                error_found = true;
            }
            check[i_col] = 0.0;
            value[i_col] = 0.0;
            oracle_value[i_col] = 0.0;
        }
        let mut oracle_num_el: HighsInt = 0;
        let mut oracle_index: Vec<HighsInt> = vec![0; d];
        for i_col in 0..dim {
            let c = i_col as usize;
            let mut column_error_found = false;
            let mut num_nz = 0usize;
            for i_el in hs[c]..hs[c + 1] {
                let i_row = hi[i_el as usize];
                index[num_nz] = i_row;
                value[i_row as usize] = hv[i_el as usize];
                num_nz += 1;
            }
            oracle.get_scattered_column(i_col, &mut oracle_num_el, &mut oracle_index, &mut oracle_value);
            for i_x in 0..oracle_num_el as usize {
                let i_row = oracle_index[i_x];
                if !column_values_equal(i_col, i_row, oracle_value[i_row as usize], value[i_row as usize]) {
                    if exit_on_first_error {
                        return HighsStatus::Error;
                    }
                    error_found = true;
                    column_error_found = true;
                }
            }
            for i_x in 0..num_nz {
                let i_row = index[i_x];
                if !column_values_equal(i_col, i_row, oracle_value[i_row as usize], value[i_row as usize]) {
                    if exit_on_first_error {
                        return HighsStatus::Error;
                    }
                    error_found = true;
                    column_error_found = true;
                }
                oracle_value[i_row as usize] = 0.0;
            }
            for i_row in 0..dim {
                if !column_values_equal(i_col, i_row, oracle_value[i_row as usize], 0.0) {
                    if exit_on_first_error {
                        return HighsStatus::Error;
                    }
                    error_found = true;
                    column_error_found = true;
                }
            }
            for i_x in 0..num_nz {
                let i_row = index[i_x] as usize;
                oracle_value[i_row] = value[i_row] * random.fraction();
                value[i_row] = 0.0;
            }
            if !column_error_found {
                for i_x in 0..num_nz {
                    let i_col1 = index[i_x] as usize;
                    for i_el in hs[i_col1]..hs[i_col1 + 1] {
                        check[hi[i_el as usize] as usize] += hv[i_el as usize] * oracle_value[i_col1];
                    }
                }
                oracle.product_sparse(oracle_num_el, Some(&oracle_index), &oracle_value, &mut value);
                for i_row in 0..dim {
                    let r = i_row as usize;
                    if !product_values_close(i_col, i_row, value[r], check[r], 1e-12) {
                        if exit_on_first_error {
                            return HighsStatus::Error;
                        }
                        error_found = true;
                    }
                }
                for r in 0..d {
                    value[r] = 0.0;
                    check[r] = 0.0;
                }
            }
            for i_x in 0..num_nz {
                oracle_value[index[i_x] as usize] = 0.0;
            }
        }
        if error_found {
            return HighsStatus::Error;
        }
        if warning_found {
            return HighsStatus::Warning;
        }
        HighsStatus::Ok
    }
}
