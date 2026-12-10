//! Port of `highs/lp_data/HighsLp.{h,cpp}`: the `HighsLp` struct, its
//! constructor and `clear`, the format delegates and queries (Phase 3);
//! equality, objective values, scaling, deletion, dimension checks and
//! mods (Phase 5). `assess` calls `assessLp` and is ported with
//! `HighsLpUtils`.
//!
//! LP-IP-craft API: public struct; names are `Vec<u8>` (PLAN.md §10).

use crate::lp_data::hconst::{HighsVarType, MatrixFormat, ObjSense, K_SIMPLEX_SCALE_STRATEGY_OFF};
use crate::lp_data::hstruct::{HighsLpMods, HighsNameHash, HighsScale};
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

/// `HighsLp`. Equality is the original's `operator==` (see `eq`).
#[derive(Clone, Debug)]
pub struct HighsLp {
    pub num_col_: HighsInt,
    pub num_row_: HighsInt,
    pub col_cost_: Vec<f64>,
    pub col_lower_: Vec<f64>,
    pub col_upper_: Vec<f64>,
    pub row_lower_: Vec<f64>,
    pub row_upper_: Vec<f64>,
    pub a_matrix_: HighsSparseMatrix,
    pub sense_: ObjSense,
    pub offset_: f64,
    pub model_name_: Vec<u8>,
    pub origin_name_: Vec<u8>,
    pub objective_name_: Vec<u8>,
    pub col_name_prefix_: Vec<u8>,
    pub row_name_prefix_: Vec<u8>,
    pub col_name_suffix_: HighsInt,
    pub row_name_suffix_: HighsInt,
    pub col_names_: Vec<Vec<u8>>,
    pub row_names_: Vec<Vec<u8>>,
    pub integrality_: Vec<HighsVarType>,
    pub col_hash_: HighsNameHash,
    pub row_hash_: HighsNameHash,
    pub scale_: HighsScale,
    pub is_scaled_: bool,
    pub is_moved_: bool,
    pub cost_row_location_: HighsInt,
    pub has_infinite_cost_: bool,
    pub fme_obj_col_: HighsInt,
    pub mods_: HighsLpMods,
}

impl Default for HighsLp {
    fn default() -> Self {
        Self::new()
    }
}

impl HighsLp {
    /// `HighsLp() { clear(); a_matrix_.name_ = "HighsLp::a_matrix_"; }`.
    pub fn new() -> Self {
        let mut lp = HighsLp {
            num_col_: 0,
            num_row_: 0,
            col_cost_: Vec::new(),
            col_lower_: Vec::new(),
            col_upper_: Vec::new(),
            row_lower_: Vec::new(),
            row_upper_: Vec::new(),
            a_matrix_: HighsSparseMatrix::new(),
            sense_: ObjSense::Minimize,
            offset_: 0.0,
            model_name_: Vec::new(),
            origin_name_: Vec::new(),
            objective_name_: Vec::new(),
            col_name_prefix_: Vec::new(),
            row_name_prefix_: Vec::new(),
            col_name_suffix_: 0,
            row_name_suffix_: 0,
            col_names_: Vec::new(),
            row_names_: Vec::new(),
            integrality_: Vec::new(),
            col_hash_: HighsNameHash::default(),
            row_hash_: HighsNameHash::default(),
            scale_: HighsScale::default(),
            is_scaled_: false,
            is_moved_: false,
            cost_row_location_: -1,
            has_infinite_cost_: false,
            fme_obj_col_: -1,
            mods_: HighsLpMods::default(),
        };
        lp.clear();
        lp.a_matrix_.name_ = b"HighsLp::a_matrix_".to_vec();
        lp
    }

    /// `clear()`. Note that `a_matrix_.clear()` empties the matrix name.
    pub fn clear(&mut self) {
        self.num_col_ = 0;
        self.num_row_ = 0;
        self.col_cost_.clear();
        self.col_lower_.clear();
        self.col_upper_.clear();
        self.row_lower_.clear();
        self.row_upper_.clear();
        self.a_matrix_.clear();
        self.sense_ = ObjSense::Minimize;
        self.offset_ = 0.0;
        self.model_name_.clear();
        self.origin_name_.clear();
        self.objective_name_.clear();
        self.col_name_prefix_.clear();
        self.row_name_prefix_.clear();
        self.col_name_suffix_ = 0;
        self.row_name_suffix_ = 0;
        self.col_names_.clear();
        self.row_names_.clear();
        self.integrality_.clear();
        self.col_hash_.clear();
        self.row_hash_.clear();
        self.clear_scale();
        self.is_scaled_ = false;
        self.is_moved_ = false;
        self.cost_row_location_ = -1;
        self.has_infinite_cost_ = false;
        self.fme_obj_col_ = -1;
        self.mods_.clear();
    }

    /// `clearScale()`.
    pub fn clear_scale(&mut self) {
        self.scale_.strategy = K_SIMPLEX_SCALE_STRATEGY_OFF as HighsInt;
        self.scale_.has_scaling = false;
        self.scale_.num_col = 0;
        self.scale_.num_row = 0;
        self.scale_.cost = 0.0;
        self.scale_.col.clear();
        self.scale_.row.clear();
    }

    /// `isMip()`.
    pub fn is_mip(&self) -> bool {
        if !self.integrality_.is_empty() {
            // The original asserts integrality_.size() == num_col_; a failed
            // read can leave them different (R10: a comment, not an assert).
            for i_col in 0..self.num_col_.max(0) as usize {
                if self.integrality_[i_col] != HighsVarType::Continuous {
                    return true;
                }
            }
        }
        false
    }

    /// `numNz()`.
    pub fn num_nz(&self) -> HighsInt {
        self.a_matrix_.num_nz()
    }

    /// `isEmpty()`.
    pub fn is_empty(&self) -> bool {
        self.num_col_ <= 0 && self.num_row_ <= 0
    }

    /// `setEmptyColwise(num_col)`.
    pub fn set_empty_colwise(&mut self, num_col: HighsInt) {
        self.a_matrix_.set_empty_colwise(num_col);
    }

    /// `isColwise()`.
    pub fn is_colwise(&self) -> bool {
        self.a_matrix_.is_colwise()
    }

    /// `isRowwise()`.
    pub fn is_rowwise(&self) -> bool {
        self.a_matrix_.is_rowwise()
    }

    /// `ensureColwise()`.
    pub fn ensure_colwise(&mut self) {
        self.a_matrix_.ensure_colwise();
    }

    /// `ensureRowwise()`.
    pub fn ensure_rowwise(&mut self) {
        self.a_matrix_.ensure_rowwise();
    }

    /// `okNames()`: as many names as columns and rows, none empty and none
    /// with a blank.
    pub fn ok_names(&self) -> bool {
        if self.col_names_.len() != self.num_col_ as usize || self.row_names_.len() != self.num_row_ as usize {
            return false;
        }
        for name in self.col_names_.iter().chain(self.row_names_.iter()) {
            if name.is_empty() || name.contains(&b' ') {
                return false;
            }
        }
        true
    }

    /// `clearAllNameHash()`.
    pub fn clear_all_name_hash(&mut self) {
        self.col_hash_.clear();
        self.row_hash_.clear();
    }

    /// `setFormat(format)`: delegates to the matrix (the dimensions are not
    /// synchronised first).
    pub fn set_format(&mut self, format: MatrixFormat) {
        self.a_matrix_.set_format(format);
    }

    /// `setMatrixDimensions()`.
    pub fn set_matrix_dimensions(&mut self) {
        self.a_matrix_.num_col_ = self.num_col_;
        self.a_matrix_.num_row_ = self.num_row_;
    }
}

// ------------------------------------------------------------- Phase 5 --

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_int_to_plural, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_utils::{limits, update_out_in_index, HighsIndexCollection};

impl PartialEq for HighsLp {
    /// `operator==`: equal but for names, and equal names.
    fn eq(&self, lp: &HighsLp) -> bool {
        let mut equal = self.equal_but_for_names(lp);
        equal = self.equal_names(lp) && equal;
        equal
    }
}

/// `int(x)` for a `%d` argument.
fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

impl HighsLp {
    /// `hasInfiniteCost(infinite_cost)`.
    pub fn has_infinite_cost(&self, infinite_cost: f64) -> bool {
        for i_col in 0..self.num_col_ as usize {
            if self.col_cost_[i_col] >= infinite_cost {
                return true;
            }
            if self.col_cost_[i_col] <= -infinite_cost {
                return true;
            }
        }
        false
    }

    /// `hasSemiVariables()`.
    pub fn has_semi_variables(&self) -> bool {
        if !self.integrality_.is_empty() {
            for i_col in 0..self.num_col_ as usize {
                if matches!(self.integrality_[i_col], HighsVarType::SemiContinuous | HighsVarType::SemiInteger) {
                    return true;
                }
            }
        }
        false
    }

    /// `hasMods()`.
    pub fn has_mods(&self) -> bool {
        !self.mods_.save_non_semi_variable_index.is_empty()
            || !self.mods_.save_inconsistent_semi_variable_index.is_empty()
            || !self.mods_.save_relaxed_semi_variable_lower_bound_index.is_empty()
            || !self.mods_.save_tightened_semi_variable_upper_bound_index.is_empty()
            || !self.mods_.save_inf_cost_variable_index.is_empty()
    }

    /// `needsMods(infinite_cost)`.
    pub fn needs_mods(&self, _infinite_cost: f64) -> bool {
        self.has_infinite_cost_ || self.has_semi_variables()
    }

    /// `equalButForNames(lp)`.
    pub fn equal_but_for_names(&self, lp: &HighsLp) -> bool {
        let mut equal = self.equal_but_for_scaling_and_names(lp);
        equal = self.equal_scaling(lp) && equal;
        equal
    }

    /// `equalButForScalingAndNames(lp)`.
    pub fn equal_but_for_scaling_and_names(&self, lp: &HighsLp) -> bool {
        let equal_vectors = self.equal_vectors(lp);
        let equal_matrix = self.a_matrix_ == lp.a_matrix_;
        equal_vectors && equal_matrix
    }

    /// `equalVectors(lp)`: dimensions, sense, offset, model name and the
    /// cost and bound vectors (doubles compared with `==`).
    pub fn equal_vectors(&self, lp: &HighsLp) -> bool {
        let mut e = true;
        e = self.num_col_ == lp.num_col_ && e;
        e = self.num_row_ == lp.num_row_ && e;
        e = self.sense_ == lp.sense_ && e;
        e = self.offset_ == lp.offset_ && e;
        e = self.model_name_ == lp.model_name_ && e;
        e = self.col_cost_ == lp.col_cost_ && e;
        e = self.col_upper_ == lp.col_upper_ && e;
        e = self.col_lower_ == lp.col_lower_ && e;
        e = self.row_upper_ == lp.row_upper_ && e;
        e = self.row_lower_ == lp.row_lower_ && e;
        e
    }

    /// `equalNames(lp)`.
    pub fn equal_names(&self, lp: &HighsLp) -> bool {
        let mut e = true;
        e = self.objective_name_ == lp.objective_name_ && e;
        e = self.row_names_ == lp.row_names_ && e;
        e = self.col_names_ == lp.col_names_ && e;
        e
    }

    /// `equalScaling(lp)`.
    pub fn equal_scaling(&self, lp: &HighsLp) -> bool {
        let (a, b) = (&self.scale_, &lp.scale_);
        let mut e = true;
        e = a.strategy == b.strategy && e;
        e = a.has_scaling == b.has_scaling && e;
        e = a.num_col == b.num_col && e;
        e = a.num_row == b.num_row && e;
        e = a.cost == b.cost && e;
        e = a.col == b.col && e;
        e = a.row == b.row && e;
        e
    }

    /// `objectiveValue(solution)`.
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        self.objective_cdouble_value(solution).to_f64()
    }

    /// `objectiveCDoubleValue(solution)`: the offset plus the exact products
    /// `HighsCDouble(cost) * x`, accumulated in `HighsCDouble`.
    pub fn objective_cdouble_value(&self, solution: &[f64]) -> HighsCDouble {
        let mut v = HighsCDouble::new(self.offset_);
        for i_col in 0..self.num_col_ as usize {
            v.add_assign_cd(HighsCDouble::new(self.col_cost_[i_col]).mul_f64(solution[i_col]));
        }
        v
    }

    /// `resetScale()`.
    pub fn reset_scale(&mut self) {
        self.clear_scale();
    }

    /// `exactResize()`. The name and integrality vectors are resized only
    /// if they are not empty.
    pub fn exact_resize(&mut self) {
        let nc = self.num_col_ as usize;
        let nr = self.num_row_ as usize;
        self.col_cost_.resize(nc, 0.0);
        self.col_lower_.resize(nc, 0.0);
        self.col_upper_.resize(nc, 0.0);
        self.row_lower_.resize(nr, 0.0);
        self.row_upper_.resize(nr, 0.0);
        self.a_matrix_.exact_resize();
        if !self.col_names_.is_empty() {
            self.col_names_.resize(nc, Vec::new());
        }
        if !self.row_names_.is_empty() {
            self.row_names_.resize(nr, Vec::new());
        }
        if !self.integrality_.is_empty() {
            self.integrality_.resize(nc, HighsVarType::Continuous);
        }
    }

    /// `flipObjectiveAndSense()`.
    pub fn flip_objective_and_sense(&mut self) {
        self.offset_ *= -1.0;
        for i_col in 0..self.num_col_ as usize {
            self.col_cost_[i_col] *= -1.0;
        }
        self.sense_ = if self.sense_ == ObjSense::Minimize { ObjSense::Maximize } else { ObjSense::Minimize };
    }

    /// `clearScaling()`.
    pub fn clear_scaling(&mut self) {
        self.unapply_scale();
        self.clear_scale();
    }

    /// `applyScale()`: bounds divided and costs multiplied by the column
    /// scales, row bounds multiplied by the row scales, and the matrix
    /// scaled; nothing if already scaled or without scaling.
    pub fn apply_scale(&mut self) {
        if !self.is_scaled_ && self.scale_.has_scaling {
            self.scale_bounds_and_costs();
            self.a_matrix_.apply_scale(&self.scale_);
            self.is_scaled_ = true;
        }
    }

    pub(crate) fn scale_bounds_and_costs(&mut self) {
        for i_col in 0..self.num_col_ as usize {
            let s = self.scale_.col[i_col];
            self.col_lower_[i_col] /= s;
            self.col_upper_[i_col] /= s;
            self.col_cost_[i_col] *= s;
        }
        for i_row in 0..self.num_row_ as usize {
            let s = self.scale_.row[i_row];
            self.row_lower_[i_row] *= s;
            self.row_upper_[i_row] *= s;
        }
    }

    /// `unapplyScale()`.
    pub fn unapply_scale(&mut self) {
        if self.is_scaled_ {
            self.unscale_bounds_and_costs();
            self.a_matrix_.unapply_scale(&self.scale_);
            self.is_scaled_ = false;
        }
    }

    pub(crate) fn unscale_bounds_and_costs(&mut self) {
        for i_col in 0..self.num_col_ as usize {
            let s = self.scale_.col[i_col];
            self.col_lower_[i_col] *= s;
            self.col_upper_[i_col] *= s;
            self.col_cost_[i_col] /= s;
        }
        for i_row in 0..self.num_row_ as usize {
            let s = self.scale_.row[i_row];
            self.row_lower_[i_row] /= s;
            self.row_upper_[i_row] /= s;
        }
    }

    /// `moveBackLpAndUnapplyScaling(lp)`: `*this = std::move(lp)` leaves
    /// `lp` with its containers empty and its scalars unchanged.
    pub fn move_back_lp_and_unapply_scaling(&mut self, lp: &mut HighsLp) {
        *self = lp.move_out();
        self.unapply_scale();
    }

    /// The value of `std::move(*this)` and the moved-from state it leaves:
    /// vectors, strings and maps empty, scalars kept (libstdc++).
    ///
    /// A true move: the containers go with their buffers. An emptied vector
    /// that still has storage keeps it through `moveLp` and back, as in the
    /// original, and `assessLp` tells such a names vector from one that
    /// never had storage (H34).
    pub fn move_out(&mut self) -> HighsLp {
        let moved = std::mem::take(self);
        self.num_col_ = moved.num_col_;
        self.num_row_ = moved.num_row_;
        self.a_matrix_.format_ = moved.a_matrix_.format_;
        self.a_matrix_.num_col_ = moved.a_matrix_.num_col_;
        self.a_matrix_.num_row_ = moved.a_matrix_.num_row_;
        self.sense_ = moved.sense_;
        self.offset_ = moved.offset_;
        self.col_name_suffix_ = moved.col_name_suffix_;
        self.row_name_suffix_ = moved.row_name_suffix_;
        self.scale_.strategy = moved.scale_.strategy;
        self.scale_.has_scaling = moved.scale_.has_scaling;
        self.scale_.num_col = moved.scale_.num_col;
        self.scale_.num_row = moved.scale_.num_row;
        self.scale_.cost = moved.scale_.cost;
        self.is_scaled_ = moved.is_scaled_;
        self.is_moved_ = moved.is_moved_;
        self.cost_row_location_ = moved.cost_row_location_;
        self.has_infinite_cost_ = moved.has_infinite_cost_;
        self.fme_obj_col_ = moved.fme_obj_col_;
        // Every container is empty in the moved-from LP, also those whose
        // default is not (the matrix starts, the name prefixes).
        self.col_cost_ = Vec::new();
        self.col_lower_ = Vec::new();
        self.col_upper_ = Vec::new();
        self.row_lower_ = Vec::new();
        self.row_upper_ = Vec::new();
        let m = &mut self.a_matrix_;
        m.name_ = Vec::new();
        m.start_ = Vec::new();
        m.p_end_ = Vec::new();
        m.index_ = Vec::new();
        m.value_ = Vec::new();
        self.model_name_ = Vec::new();
        self.origin_name_ = Vec::new();
        self.objective_name_ = Vec::new();
        self.col_name_prefix_ = Vec::new();
        self.row_name_prefix_ = Vec::new();
        self.col_names_ = Vec::new();
        self.row_names_ = Vec::new();
        self.integrality_ = Vec::new();
        self.col_hash_.clear();
        self.row_hash_.clear();
        self.scale_.col = Vec::new();
        self.scale_.row = Vec::new();
        self.mods_ = HighsLpMods::default();
        moved
    }

    /// `addColNames(name, num_new_col)`: checks only (asserts in the
    /// original); names are not added.
    pub fn add_col_names(&mut self, _name: &[u8], _num_new_col: HighsInt) {}

    /// `addRowNames(name, num_new_row)`: as `addColNames`.
    pub fn add_row_names(&mut self, _name: &[u8], _num_new_row: HighsInt) {}

    /// `deleteColsFromVectors(new_num_col, index_collection)`. Unlike the
    /// matrix deletion, a block that is deleted up to the last column ends
    /// the loop before its (empty) kept block is copied.
    pub fn delete_cols_from_vectors(&mut self, new_num_col: &mut HighsInt, index_collection: &HighsIndexCollection) {
        let (from_k, to_k) = limits(index_collection);
        *new_num_col = self.num_col_;
        if from_k > to_k {
            return;
        }
        let (mut delete_from_col, mut delete_to_col, mut keep_from_col, mut keep_to_col) = (0, 0, 0, -1);
        let mut current_set_entry: HighsInt = 0;
        let col_dim = self.num_col_;
        *new_num_col = 0;
        let have_names = !self.col_names_.is_empty();
        let have_integrality = !self.integrality_.is_empty();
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
                *new_num_col = delete_from_col;
            }
            if delete_to_col >= col_dim - 1 {
                break;
            }
            for col in keep_from_col..=keep_to_col {
                let (n, c) = (*new_num_col as usize, col as usize);
                self.col_cost_[n] = self.col_cost_[c];
                self.col_lower_[n] = self.col_lower_[c];
                self.col_upper_[n] = self.col_upper_[c];
                if have_names {
                    self.col_names_[n] = self.col_names_[c].clone();
                }
                if have_integrality {
                    self.integrality_[n] = self.integrality_[c];
                }
                *new_num_col += 1;
            }
            if keep_to_col >= col_dim - 1 {
                break;
            }
        }
        let n = *new_num_col as usize;
        self.col_cost_.resize(n, 0.0);
        self.col_lower_.resize(n, 0.0);
        self.col_upper_.resize(n, 0.0);
        if have_integrality {
            self.integrality_.resize(n, HighsVarType::Continuous);
        }
        if have_names {
            self.col_names_.resize(n, Vec::new());
        }
    }

    /// `deleteRowsFromVectors(new_num_row, index_collection)`.
    pub fn delete_rows_from_vectors(&mut self, new_num_row: &mut HighsInt, index_collection: &HighsIndexCollection) {
        let (from_k, to_k) = limits(index_collection);
        *new_num_row = self.num_row_;
        if from_k > to_k {
            return;
        }
        let (mut delete_from_row, mut delete_to_row, mut keep_from_row, mut keep_to_row) = (0, 0, 0, -1);
        let mut current_set_entry: HighsInt = 0;
        let row_dim = self.num_row_;
        *new_num_row = 0;
        let have_names = !self.row_names_.is_empty();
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
                *new_num_row = delete_from_row;
            }
            if delete_to_row >= row_dim - 1 {
                break;
            }
            for row in keep_from_row..=keep_to_row {
                let (n, r) = (*new_num_row as usize, row as usize);
                self.row_lower_[n] = self.row_lower_[r];
                self.row_upper_[n] = self.row_upper_[r];
                if have_names {
                    self.row_names_[n] = self.row_names_[r].clone();
                }
                *new_num_row += 1;
            }
            if keep_to_row >= row_dim - 1 {
                break;
            }
        }
        let n = *new_num_row as usize;
        self.row_lower_.resize(n, 0.0);
        self.row_upper_.resize(n, 0.0);
        if have_names {
            self.row_names_.resize(n, Vec::new());
        }
    }

    /// `deleteCols(index_collection)`.
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        let mut new_num_col = 0;
        self.delete_cols_from_vectors(&mut new_num_col, index_collection);
        self.a_matrix_.delete_cols(index_collection);
        self.num_col_ = new_num_col;
    }

    /// `deleteRows(index_collection)`.
    pub fn delete_rows(&mut self, index_collection: &HighsIndexCollection) {
        let mut new_num_row = 0;
        self.delete_rows_from_vectors(&mut new_num_row, index_collection);
        self.a_matrix_.delete_rows(index_collection);
        self.num_row_ = new_num_row;
    }

    /// `legalDimensions(message, log_options)`: every check is made and
    /// logged.
    pub fn legal_dimensions(&self, message: &[u8], log_options: &HighsLogOptions) -> bool {
        let err = HighsLogType::Error;
        let m = Arg::S(message);
        let mut ok = true;
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        if num_col < 0 {
            highs_log_user(log_options, err, "LP dimension validation (%s) fails on num_col = %d >= 0\n", &[m, int(num_col)]);
        }
        ok = num_col >= 0 && ok;
        if num_row < 0 {
            highs_log_user(log_options, err, "LP dimension validation (%s) fails on num_row = %d >= 0\n", &[m, int(num_row)]);
        }
        ok = num_row >= 0 && ok;
        if !ok {
            return ok;
        }
        let size = |n: usize| n as HighsInt;
        let col_cost_size = size(self.col_cost_.len());
        let col_lower_size = size(self.col_lower_.len());
        let col_upper_size = size(self.col_upper_.len());
        let col_names_size = size(self.col_names_.len());
        let integrality_size = size(self.integrality_.len());
        let check = |legal: bool, fmt: &str, have: HighsInt, want: HighsInt, ok: &mut bool| {
            if !legal {
                highs_log_user(log_options, err, fmt, &[m, int(have), int(want)]);
            }
            *ok = legal && *ok;
        };
        check(
            col_cost_size >= num_col,
            "LP dimension validation (%s) fails on col_cost_.size() = %d < %d = num_col\n",
            col_cost_size,
            num_col,
            &mut ok,
        );
        check(
            col_lower_size >= num_col,
            "LP dimension validation (%s) fails on col_lower_.size() = %d < %d = num_col\n",
            col_lower_size,
            num_col,
            &mut ok,
        );
        check(
            col_upper_size >= num_col,
            "LP dimension validation (%s) fails on col_upper_.size() = %d < %d = num_col\n",
            col_upper_size,
            num_col,
            &mut ok,
        );
        check(
            integrality_size == 0 || integrality_size >= num_col,
            "LP dimension validation (%s) fails on integrality_.size() = %d < %d = num_col\n",
            integrality_size,
            num_col,
            &mut ok,
        );
        check(
            col_names_size == 0 || col_names_size >= num_col,
            "LP dimension validation (%s) fails on col_names_.size() = %d < %d = num_col\n",
            col_names_size,
            num_col,
            &mut ok,
        );
        let legal_format =
            self.a_matrix_.format_ == MatrixFormat::Colwise || self.a_matrix_.format_ == MatrixFormat::Rowwise;
        if !legal_format {
            highs_log_user(log_options, err, "LP dimension validation (%s) fails on a_matrix_.format\n", &[m]);
        }
        ok = legal_format && ok;
        let legal_matrix_dimensions = self.a_matrix_.legal_dimensions(log_options);
        if !legal_matrix_dimensions {
            highs_log_user(log_options, err, "LP dimension validation (%s) fails on a_matrix dimensions\n", &[m]);
        }
        ok = legal_matrix_dimensions && ok;
        let row_lower_size = size(self.row_lower_.len());
        let row_upper_size = size(self.row_upper_.len());
        let row_names_size = size(self.row_names_.len());
        check(
            row_lower_size >= num_row,
            "LP dimension validation (%s) fails on row_lower_.size() = %d < %d = num_row\n",
            row_lower_size,
            num_row,
            &mut ok,
        );
        check(
            row_upper_size >= num_row,
            "LP dimension validation (%s) fails on row_upper_.size() = %d < %d = num_row\n",
            row_upper_size,
            num_row,
            &mut ok,
        );
        check(
            row_names_size == 0 || row_names_size >= num_row,
            "LP dimension validation (%s) fails on row_names_.size() = %d < %d = num_row\n",
            row_names_size,
            num_row,
            &mut ok,
        );
        check(
            self.a_matrix_.num_col_ == num_col,
            "LP dimension validation (%s) fails on a_matrix.num_col_ = %d != %d = num_col\n",
            self.a_matrix_.num_col_,
            num_col,
            &mut ok,
        );
        check(
            self.a_matrix_.num_row_ == num_row,
            "LP dimension validation (%s) fails on a_matrix.num_row_ = %d != %d = num_row\n",
            self.a_matrix_.num_row_,
            num_row,
            &mut ok,
        );
        let legal_scale_strategy = self.scale_.strategy >= 0;
        if !legal_scale_strategy {
            highs_log_user(log_options, err, "LP dimension validation (%s) fails on scale_.scale_strategy\n", &[m]);
        }
        ok = legal_scale_strategy && ok;
        let scale_row_size = size(self.scale_.row.len());
        let scale_col_size = size(self.scale_.col.len());
        let has = self.scale_.has_scaling;
        let (legal_scale_num_col, legal_scale_num_row, legal_scale_row_size, legal_scale_col_size) = if has {
            (
                self.scale_.num_col == num_col,
                self.scale_.num_row == num_row,
                scale_row_size >= num_row,
                scale_col_size >= num_col,
            )
        } else {
            (self.scale_.num_col == 0, self.scale_.num_row == 0, scale_row_size == 0, scale_col_size == 0)
        };
        let want_col = if has { num_col } else { 0 };
        let want_row = if has { num_row } else { 0 };
        if !legal_scale_num_col {
            highs_log_user(
                log_options,
                err,
                "LP dimension validation (%s) fails on scale_.num_col = %d != %d\n",
                &[m, int(self.scale_.num_col), int(want_col)],
            );
        }
        ok = legal_scale_num_col && ok;
        if !legal_scale_num_row {
            highs_log_user(
                log_options,
                err,
                "LP dimension validation (%s) fails on scale_.num_row = %d != %d\n",
                &[m, int(self.scale_.num_row), int(want_row)],
            );
        }
        ok = legal_scale_num_row && ok;
        let rel = Arg::S(if has { b">=" } else { b"==" });
        if !legal_scale_col_size {
            highs_log_user(
                log_options,
                err,
                "LP dimension validation (%s) fails on scale_.col.size() = %d %s %d\n",
                &[m, int(scale_col_size), rel, int(want_col)],
            );
        }
        ok = legal_scale_col_size && ok;
        if !legal_scale_row_size {
            highs_log_user(
                log_options,
                err,
                "LP dimension validation (%s) fails on scale_.row.size() = %d %s %d\n",
                &[m, int(scale_row_size), rel, int(want_row)],
            );
        }
        ok = legal_scale_row_size && ok;
        if !ok {
            highs_log_user(log_options, err, "LP dimension validation (%s) fails\n", &[m]);
        }
        ok
    }

    /// `trimDimensions(log_options)`: vectors longer than the dimensions are
    /// cut, with a warning naming the model.
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        let mut status = HighsStatus::Ok;
        let mut lp_name: Vec<u8> = Vec::new();
        if !self.model_name_.is_empty() {
            lp_name = self.model_name_.clone();
            if !self.origin_name_.is_empty() {
                lp_name.push(b'+');
                lp_name.extend_from_slice(&self.origin_name_);
            }
            lp_name.push(b' ');
        } else if !self.origin_name_.is_empty() {
            lp_name = self.origin_name_.clone();
            lp_name.push(b' ');
        }
        let log_trimming = |trimmed: HighsInt, name: &str, status: &mut HighsStatus| {
            if trimmed == 0 {
                return;
            }
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "Trimmed %d excess entr%s from %sHighsLp data member %s\n",
                &[
                    int(trimmed),
                    Arg::S(highs_int_to_plural(trimmed, true).as_bytes()),
                    Arg::S(&lp_name),
                    Arg::S(name.as_bytes()),
                ],
            );
            *status = HighsStatus::Warning;
        };
        fn trim<T: Clone + Default>(v: &mut Vec<T>, n: HighsInt) -> HighsInt {
            let trimmed = v.len() as HighsInt - n;
            if trimmed != 0 {
                v.resize(n as usize, T::default());
            }
            trimmed
        }
        let t = trim(&mut self.col_cost_, num_col);
        log_trimming(t, "col_cost_", &mut status);
        let t = trim(&mut self.col_lower_, num_col);
        log_trimming(t, "col_lower_", &mut status);
        let t = trim(&mut self.col_upper_, num_col);
        log_trimming(t, "col_upper_", &mut status);
        let t = trim(&mut self.row_lower_, num_row);
        log_trimming(t, "row_lower_", &mut status);
        let t = trim(&mut self.row_upper_, num_row);
        log_trimming(t, "row_upper_", &mut status);
        if !self.col_names_.is_empty() {
            let t = trim(&mut self.col_names_, num_col);
            log_trimming(t, "col_names_", &mut status);
        }
        if !self.row_names_.is_empty() {
            let t = trim(&mut self.row_names_, num_row);
            log_trimming(t, "row_names_", &mut status);
        }
        if !self.integrality_.is_empty() {
            let t = trim(&mut self.integrality_, num_col);
            log_trimming(t, "integrality_", &mut status);
        }
        let matrix_trim_status = self.a_matrix_.trim_dimensions(log_options);
        if matrix_trim_status == HighsStatus::Warning {
            return matrix_trim_status;
        }
        status
    }

    /// `assess(options)`: sets the matrix dimensions, then `assessLp`.
    pub fn assess(&mut self, options: &crate::lp_data::highs_options::HighsOptions) -> HighsStatus {
        self.set_matrix_dimensions();
        crate::lp_data::highs_lp_utils::assess_lp(self, options)
    }

    /// `unapplyMods()`: restore the semi-variables and bounds that were
    /// changed for solving, and clear the record. (The infinite-cost record
    /// is cleared, not undone, as in the original.)
    pub fn unapply_mods(&mut self) {
        for k in 0..self.mods_.save_non_semi_variable_index.len() {
            let i_col = self.mods_.save_non_semi_variable_index[k] as usize;
            self.integrality_[i_col] = if self.integrality_[i_col] == HighsVarType::Continuous {
                HighsVarType::SemiContinuous
            } else {
                HighsVarType::SemiInteger
            };
        }
        for k in 0..self.mods_.save_inconsistent_semi_variable_index.len() {
            let i_col = self.mods_.save_inconsistent_semi_variable_index[k] as usize;
            self.col_lower_[i_col] = self.mods_.save_inconsistent_semi_variable_lower_bound_value[k];
            self.col_upper_[i_col] = self.mods_.save_inconsistent_semi_variable_upper_bound_value[k];
            self.integrality_[i_col] = self.mods_.save_inconsistent_semi_variable_type[k];
        }
        for k in 0..self.mods_.save_relaxed_semi_variable_lower_bound_index.len() {
            let i_col = self.mods_.save_relaxed_semi_variable_lower_bound_index[k] as usize;
            self.col_lower_[i_col] = self.mods_.save_relaxed_semi_variable_lower_bound_value[k];
        }
        for k in 0..self.mods_.save_tightened_semi_variable_upper_bound_index.len() {
            let i_col = self.mods_.save_tightened_semi_variable_upper_bound_index[k] as usize;
            self.col_upper_[i_col] = self.mods_.save_tightened_semi_variable_upper_bound_value[k];
        }
        self.mods_.clear();
    }
}
