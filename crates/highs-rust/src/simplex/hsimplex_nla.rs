//! Port of `highs/simplex/HSimplexNla.cpp`, `HSimplexNlaDebug.cpp`,
//! `HSimplexNlaFreeze.cpp` and `HSimplexNlaProductForm.cpp`: the simplex
//! solver's interface to the basis factorization, with scaling, the
//! product-form update and the frozen-basis store.
//!
//! # Differences in form (not in behaviour)
//!
//! The original keeps pointers to the LP, its scaling, the basic
//! variables, the options, the timer and the simplex analysis. The port
//! takes the LP, the basic variables, the factor's matrix and the options
//! as arguments where they are read. What remains as state is whether the
//! LP's scaling is in use (`scale_` non-null), fixed when the LP is set
//! (`set_lp_and_scale_pointers`), as in the original. `invert` takes the
//! factor clock that the original takes from the analysis object when
//! `analyse_factor_time` is set.

use crate::cxx::printf::{printf, Arg};
use crate::cxx::ub;
use crate::io::highs_io::highs_log_dev;
use crate::lp_data::hconst::{HighsDebugStatus, HighsLogType, K_HIGHS_DEBUG_LEVEL_CHEAP, K_HIGHS_DEBUG_LEVEL_COSTLY, K_HIGHS_DEBUG_LEVEL_EXPENSIVE, K_HIGHS_TINY};
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::HighsScale;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_struct::SimplexBasis;
use crate::util::hfactor::{FactorMatrix, HFactor, InvertibleRepresentation};
use crate::util::hfactor_const::K_UPDATE_METHOD_FT;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::analyse_vector_values;
use crate::util::hvector::HVector;

/// `kReportItemLimit`.
pub const K_REPORT_ITEM_LIMIT: HighsInt = 25;
/// `kDensityForIndexing`.
pub const K_DENSITY_FOR_INDEXING: f64 = 0.4;

const K_PRODUCT_FORM_MAX_UPDATES: HighsInt = 50;
const K_PRODUCT_FORM_PIVOT_TOLERANCE: f64 = 1e-8;

const K_RESIDUAL_LARGE_ERROR: f64 = 1e-8;
const K_SOLVE_LARGE_ERROR: f64 = 1e-8;

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

/// `rhs.index[rhs.count++] = value`, noting a write outside the index.
fn push_index(rhs: &mut HVector, value: HighsInt) {
    match rhs.index.get_mut(rhs.count as usize) {
        Some(slot) if rhs.count >= 0 => *slot = value,
        _ => ub::note("ProductFormUpdate writes outside the RHS index array"),
    }
    rhs.count += 1;
}

/// `ProductFormUpdate`. `num_row_` and `update_count_` have no initialisers
/// in the original; the port starts them at 0.
#[derive(Clone, Debug, Default)]
pub struct ProductFormUpdate {
    pub valid_: bool,
    pub num_row_: HighsInt,
    pub update_count_: HighsInt,
    pub pivot_index_: Vec<HighsInt>,
    pub pivot_value_: Vec<f64>,
    pub start_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
}

impl ProductFormUpdate {
    /// `clear()`.
    pub fn clear(&mut self) {
        self.valid_ = false;
        self.num_row_ = 0;
        self.update_count_ = 0;
        self.pivot_index_.clear();
        self.pivot_value_.clear();
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
    }

    /// `setup(num_row, expected_density)`: does not clear, as in the
    /// original. (The space it reserves is not observable.)
    pub fn setup(&mut self, num_row: HighsInt, _expected_density: f64) {
        self.valid_ = true;
        self.num_row_ = num_row;
        self.update_count_ = 0;
        self.start_.push(0);
    }

    /// `update(aq, pivot_row)`: the rebuild reason.
    pub fn update(&mut self, aq: &HVector, pivot_row: HighsInt) -> HighsInt {
        if self.update_count_ >= K_PRODUCT_FORM_MAX_UPDATES {
            return K_REBUILD_REASON_UPDATE_LIMIT_REACHED;
        }
        let pivot = aq.array[u(pivot_row)];
        if pivot.abs() < K_PRODUCT_FORM_PIVOT_TOLERANCE {
            return K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS;
        }
        self.pivot_index_.push(pivot_row);
        self.pivot_value_.push(pivot);
        for ix in 0..aq.count.max(0) {
            let i_row = aq.index[u(ix)];
            if i_row == pivot_row {
                continue;
            }
            self.index_.push(i_row);
            self.value_.push(aq.array[u(i_row)]);
        }
        self.start_.push(self.index_.len() as HighsInt);
        self.update_count_ += 1;
        K_REBUILD_REASON_NO
    }

    /// `btran(rhs)`.
    pub fn btran(&self, rhs: &mut HVector) {
        if !self.valid_ {
            return;
        }
        let mut ix = self.update_count_ - 1;
        while ix >= 0 {
            let pivot_index = self.pivot_index_[u(ix)];
            let mut pivot_value = rhs.array[u(pivot_index)];
            for i_el in self.start_[u(ix)]..self.start_[u(ix + 1)] {
                pivot_value -= self.value_[u(i_el)] * rhs.array[u(self.index_[u(i_el)])];
            }
            pivot_value /= self.pivot_value_[u(ix)];
            if rhs.array[u(pivot_index)] == 0.0 {
                push_index(rhs, pivot_index);
            }
            rhs.array[u(pivot_index)] = if pivot_value.abs() < K_HIGHS_TINY { 1e-100 } else { pivot_value };
            ix -= 1;
        }
    }

    /// `ftran(rhs)`: `rhs.cwork` (zeroed) records which rows are listed.
    pub fn ftran(&self, rhs: &mut HVector) {
        if !self.valid_ {
            return;
        }
        for ix in 0..rhs.count.max(0) {
            let r = rhs.index[u(ix)];
            rhs.cwork[u(r)] = 1;
        }
        for ix in 0..self.update_count_ {
            let pivot_index = self.pivot_index_[u(ix)];
            let mut pivot_value = rhs.array[u(pivot_index)];
            if pivot_value.abs() > K_HIGHS_TINY {
                pivot_value /= self.pivot_value_[u(ix)];
                rhs.array[u(pivot_index)] = pivot_value;
                for i_el in self.start_[u(ix)]..self.start_[u(ix + 1)] {
                    let i_row = self.index_[u(i_el)];
                    rhs.array[u(i_row)] -= pivot_value * self.value_[u(i_el)];
                    if rhs.cwork[u(i_row)] != 0 {
                        continue;
                    }
                    rhs.cwork[u(i_row)] = 1;
                    push_index(rhs, i_row);
                }
            } else {
                rhs.array[u(pivot_index)] = 0.0;
            }
        }
        for ix in 0..rhs.count.max(0) {
            let r = rhs.index[u(ix)];
            rhs.cwork[u(r)] = 0;
        }
    }
}

/// `SimplexIterate`.
#[derive(Clone, Debug, Default)]
pub struct SimplexIterate {
    pub valid_: bool,
    pub basis_: SimplexBasis,
    pub invert_: InvertibleRepresentation,
    pub dual_edge_weight_: Vec<f64>,
}

impl SimplexIterate {
    /// `clear()` (HSimplexNlaFreeze.cpp).
    pub fn clear(&mut self) {
        self.valid_ = false;
        self.basis_.clear();
        self.invert_.clear();
        self.dual_edge_weight_.clear();
    }
}

/// `HSimplexNla`. `report_` and `build_synthetic_tick_` have no
/// initialisers in the original; the port starts them at false and 0.
#[derive(Clone, Default)]
pub struct HSimplexNla {
    /// `scale_ != NULL`: the LP's scaling is in use.
    pub scale_set: bool,
    pub factor_: HFactor,
    pub report_: bool,
    pub build_synthetic_tick_: f64,
    pub update_: ProductFormUpdate,
    pub simplex_iterate_: SimplexIterate,
}

/// `%p` as glibc prints it.
fn pointer_text<T>(p: *const T) -> String {
    if p.is_null() {
        "(nil)".to_string()
    } else {
        format!("{:#x}", p as usize)
    }
}

impl HSimplexNla {
    pub fn new() -> Self {
        Self::default()
    }

    fn scale<'a>(&self, lp: &'a HighsLp) -> Option<&'a HighsScale> {
        if self.scale_set {
            Some(&lp.scale_)
        } else {
            None
        }
    }

    /// `setup(lp, basic_index, options, timer, analysis, factor_a_matrix,
    /// factor_pivot_threshold)`. (Its `assert(debugCheckData(...))` is
    /// compiled out of the original.)
    pub fn setup(&mut self, lp: &HighsLp, options: &HighsOptions, factor_a: FactorMatrix<'_>, factor_pivot_threshold: f64) {
        self.set_lp_and_scale_pointers(lp);
        self.report_ = false;
        self.factor_.setup_general_raw(
            lp.num_col_,
            lp.num_row_,
            lp.num_row_,
            factor_a,
            factor_pivot_threshold,
            options.factor_pivot_tolerance,
            options.highs_debug_level,
            Some(&options.log_options),
            true,
            K_UPDATE_METHOD_FT,
        );
    }

    /// `setLpAndScalePointers(lp)`.
    pub fn set_lp_and_scale_pointers(&mut self, lp: &HighsLp) {
        self.scale_set = lp.scale_.has_scaling && !lp.is_scaled_;
    }

    /// `setPointers(lp, factor_a_matrix, ...)`: `factor_a_matrix` says
    /// whether a (non-null) matrix is passed.
    pub fn set_pointers(&mut self, lp: &HighsLp, factor_a_matrix: bool) {
        self.set_lp_and_scale_pointers(lp);
        if factor_a_matrix {
            self.factor_.setup_matrix();
        }
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.scale_set = false;
        self.report_ = false;
        self.build_synthetic_tick_ = 0.0;
    }

    /// `invert()`: the rank deficiency.
    pub fn invert(&mut self, a: FactorMatrix<'_>, basic_index: &mut [HighsInt], clock: Option<&HighsTimerClock>) -> HighsInt {
        let rank_deficiency = self.factor_.build(a, basic_index, clock);
        self.build_synthetic_tick_ = self.factor_.build_synthetic_tick;
        rank_deficiency
    }

    /// `btran(rhs, expected_density, clock)`.
    pub fn btran(&self, lp: &HighsLp, basic_index: &[HighsInt], rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        self.apply_basis_matrix_col_scale(lp, basic_index, rhs);
        self.btran_in_scaled_space(rhs, expected_density, clock);
        self.apply_basis_matrix_row_scale(lp, rhs);
    }

    /// `ftran(rhs, expected_density, clock)`.
    pub fn ftran(&self, lp: &HighsLp, basic_index: &[HighsInt], rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        self.apply_basis_matrix_row_scale(lp, rhs);
        self.ftran_in_scaled_space(rhs, expected_density, clock);
        self.apply_basis_matrix_col_scale(lp, basic_index, rhs);
    }

    /// `btranInScaledSpace(rhs, expected_density, clock)`.
    pub fn btran_in_scaled_space(&self, rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        self.factor_.btran_call(rhs, expected_density, clock);
    }

    /// `ftranInScaledSpace(rhs, expected_density, clock)`.
    pub fn ftran_in_scaled_space(&self, rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        self.factor_.ftran_call(rhs, expected_density, clock);
    }

    /// `update(aq, ep, iRow, hint)` for one basis change.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        lp: &HighsLp,
        aq: &HVector,
        ep: &HVector,
        i_row: HighsInt,
        hint: &mut HighsInt,
        a: FactorMatrix<'_>,
        basic_index: &[HighsInt],
    ) {
        self.report_pack_value(lp, "  pack: aq Bf ", aq, false);
        self.report_pack_value(lp, "  pack: ep Bf ", ep, false);
        self.factor_.refactor_info_.clear();
        if !self.update_.valid_ {
            self.factor_.update(aq, ep, i_row, hint, a, basic_index);
        } else {
            *hint = self.update_.update(aq, i_row);
        }
    }

    /// `update(aq, ep, iRow, hint)` with `aq->next` set: several basis
    /// changes (PAMI). The product form update takes the first only.
    pub fn update_multi(&mut self, lp: &HighsLp, aq: &[&HVector], ep: &[&HVector], i_row: &[HighsInt], hint: &mut HighsInt) {
        self.report_pack_value(lp, "  pack: aq Bf ", aq[0], false);
        self.report_pack_value(lp, "  pack: ep Bf ", ep[0], false);
        self.factor_.refactor_info_.clear();
        if !self.update_.valid_ {
            self.factor_.update_multi(aq, ep, i_row);
        } else {
            *hint = self.update_.update(aq[0], i_row[0]);
        }
    }

    /// `rowEp2NormInScaledSpace(iRow, row_ep)`.
    pub fn row_ep_2norm_in_scaled_space(&self, lp: &HighsLp, basic_index: &[HighsInt], i_row: HighsInt, row_ep: &HVector) -> f64 {
        let Some(scale) = self.scale(lp) else {
            return row_ep.norm2();
        };
        let row_scale = &scale.row;
        // (DSE_check is false in the original.)
        let col_scale_value = self.basic_col_scale_factor(lp, basic_index, i_row);
        let mut row_ep_2norm = 0.0;
        let (use_row_indices, to_entry) = self.sparse_loop_style(row_ep.count, lp.num_row_);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { row_ep.index[u(i_entry)] } else { i_entry };
            let value_in_scaled_space = row_ep.array[u(i_row)] / (row_scale[u(i_row)] * col_scale_value);
            row_ep_2norm += value_in_scaled_space * value_in_scaled_space;
        }
        row_ep_2norm
    }

    /// `transformForUpdate(aq, ep, variable_in, row_out)`.
    pub fn transform_for_update(
        &self,
        lp: &HighsLp,
        basic_index: &[HighsInt],
        aq: &mut HVector,
        ep: &mut HVector,
        variable_in: HighsInt,
        row_out: HighsInt,
    ) {
        if self.scale(lp).is_none() {
            return;
        }
        self.report_pack_value(lp, "pack aq Bf ", aq, false);
        let cq_scale_factor = self.variable_scale_factor(lp, variable_in);
        for ix in 0..aq.pack_count.max(0) {
            aq.pack_value[u(ix)] *= cq_scale_factor;
        }
        self.report_pack_value(lp, "pack aq Af ", aq, false);
        // (pivotInScaledSpace is computed only for an assert.)
        aq.array[u(row_out)] *= cq_scale_factor;
        let cp_scale_factor = self.basic_col_scale_factor(lp, basic_index, row_out);
        aq.array[u(row_out)] /= cp_scale_factor;
        for ix in 0..ep.pack_count.max(0) {
            ep.pack_value[u(ix)] /= cp_scale_factor;
        }
    }

    /// `variableScaleFactor(iVar)`.
    pub fn variable_scale_factor(&self, lp: &HighsLp, i_var: HighsInt) -> f64 {
        let Some(scale) = self.scale(lp) else {
            return 1.0;
        };
        if i_var < lp.num_col_ {
            scale.col[u(i_var)]
        } else {
            1.0 / scale.row[u(i_var - lp.num_col_)]
        }
    }

    /// `basicColScaleFactor(iCol)`.
    pub fn basic_col_scale_factor(&self, lp: &HighsLp, basic_index: &[HighsInt], i_col: HighsInt) -> f64 {
        if self.scale(lp).is_none() {
            return 1.0;
        }
        self.variable_scale_factor(lp, basic_index[u(i_col)])
    }

    /// `pivotInScaledSpace(aq, variable_in, row_out)`.
    pub fn pivot_in_scaled_space(&self, lp: &HighsLp, basic_index: &[HighsInt], aq: &HVector, variable_in: HighsInt, row_out: HighsInt) -> f64 {
        aq.array[u(row_out)] * self.variable_scale_factor(lp, variable_in)
            / self.variable_scale_factor(lp, basic_index[u(row_out)])
    }

    /// `setPivotThreshold(new_pivot_threshold)`.
    pub fn set_pivot_threshold(&mut self, new_pivot_threshold: f64) {
        self.factor_.set_pivot_threshold(new_pivot_threshold);
    }

    /// `applyBasisMatrixRowScale(rhs)`.
    pub fn apply_basis_matrix_row_scale(&self, lp: &HighsLp, rhs: &mut HVector) {
        let Some(scale) = self.scale(lp) else {
            return;
        };
        let (use_row_indices, to_entry) = self.sparse_loop_style(rhs.count, lp.num_row_);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { rhs.index[u(i_entry)] } else { i_entry };
            rhs.array[u(i_row)] *= scale.row[u(i_row)];
        }
    }

    /// `applyBasisMatrixColScale(rhs)`.
    pub fn apply_basis_matrix_col_scale(&self, lp: &HighsLp, basic_index: &[HighsInt], rhs: &mut HVector) {
        let Some(scale) = self.scale(lp) else {
            return;
        };
        let (use_row_indices, to_entry) = self.sparse_loop_style(rhs.count, lp.num_row_);
        for i_entry in 0..to_entry {
            let i_col = if use_row_indices { rhs.index[u(i_entry)] } else { i_entry };
            let i_var = basic_index[u(i_col)];
            if i_var < lp.num_col_ {
                rhs.array[u(i_col)] *= scale.col[u(i_var)];
            } else {
                rhs.array[u(i_col)] /= scale.row[u(i_var - lp.num_col_)];
            }
        }
    }

    /// `unapplyBasisMatrixRowScale(rhs)`.
    pub fn unapply_basis_matrix_row_scale(&self, lp: &HighsLp, rhs: &mut HVector) {
        let Some(scale) = self.scale(lp) else {
            return;
        };
        let (use_row_indices, to_entry) = self.sparse_loop_style(rhs.count, lp.num_row_);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { rhs.index[u(i_entry)] } else { i_entry };
            rhs.array[u(i_row)] /= scale.row[u(i_row)];
        }
    }

    /// `addCols(updated_lp)`.
    pub fn add_cols(&mut self, updated_lp: &HighsLp) {
        self.set_lp_and_scale_pointers(updated_lp);
    }

    /// `addRows(updated_lp, basic_index, scaled_ar_matrix)`.
    pub fn add_rows(&mut self, updated_lp: &HighsLp, basic_index: &[HighsInt], scaled_ar_matrix: &HighsSparseMatrix) {
        self.set_lp_and_scale_pointers(updated_lp);
        self.factor_.add_rows(scaled_ar_matrix, basic_index);
    }

    /// `sparseLoopStyle(count, dim, to_entry)`: (use_indices, to_entry).
    pub fn sparse_loop_style(&self, count: HighsInt, dim: HighsInt) -> (bool, HighsInt) {
        let use_indices = count >= 0 && (count as f64) < K_DENSITY_FOR_INDEXING * dim as f64;
        (use_indices, if use_indices { count } else { dim })
    }

    /// `reportVector(message, num_index, vector_value, vector_index, force)`.
    pub fn report_vector(&self, lp: &HighsLp, message: &str, num_index: HighsInt, vector_value: &[f64], vector_index: &[HighsInt], force: bool) {
        if !self.report_ && !force {
            return;
        }
        if num_index <= 0 {
            return;
        }
        let num_row = lp.num_row_;
        if num_index > K_REPORT_ITEM_LIMIT {
            // The original analyses num_row_ values of the vector, whatever
            // its length (H46).
            if (vector_value.len() as i64) < num_row as i64 {
                ub::note("HSimplexNla::reportVector analyses num_row_ values of a shorter vector");
                return;
            }
            analyse_vector_values(None, message.as_bytes(), num_row, vector_value, true, b"Unknown");
        } else {
            printf("%s", &[Arg::S(message.as_bytes())]);
            for ix in 0..num_index {
                if ix % 5 == 0 {
                    printf("\n", &[]);
                }
                printf("[%4d %11.4g] ", &[Arg::I(vector_index[u(ix)] as i32 as i64), Arg::F(vector_value[u(ix)])]);
            }
            printf("\n", &[]);
        }
    }

    /// `reportArray(message, offset, vector, force)`.
    pub fn report_array(&self, lp: &HighsLp, message: &str, offset: HighsInt, vector: &HVector, force: bool) {
        if !self.report_ && !force {
            return;
        }
        let num_row = lp.num_row_;
        if num_row > K_REPORT_ITEM_LIMIT {
            self.report_array_sparse(lp, message, offset, vector, force);
        } else {
            printf("%s", &[Arg::S(message.as_bytes())]);
            for i_row in 0..num_row {
                if i_row > 0 && i_row % 10 == 0 {
                    printf("\n                                 ", &[]);
                }
                printf("%11.4g ", &[Arg::F(vector.array[u(i_row)])]);
            }
            printf("\n", &[]);
        }
    }

    /// `reportArraySparse(message, offset, vector, force)`.
    pub fn report_array_sparse(&self, lp: &HighsLp, message: &str, offset: HighsInt, vector: &HVector, force: bool) {
        if !self.report_ && !force {
            return;
        }
        let num_row = lp.num_row_;
        if vector.count > K_REPORT_ITEM_LIMIT {
            analyse_vector_values(None, message.as_bytes(), num_row, &vector.array, true, b"Unknown");
        } else if vector.count < num_row {
            let mut sorted_index = vector.index.clone();
            let count = vector.count.max(0) as usize;
            sorted_index[..count].sort_unstable();
            printf("%s", &[Arg::S(message.as_bytes())]);
            for en in 0..vector.count.max(0) {
                let i_row = sorted_index[u(en)];
                if en % 5 == 0 {
                    printf("\n", &[]);
                }
                printf("[%4d ", &[Arg::I(i_row as i32 as i64)]);
                if offset != 0 {
                    printf("(%4d)", &[Arg::I((offset + i_row) as i32 as i64)]);
                }
                printf("%11.4g] ", &[Arg::F(vector.array[u(i_row)])]);
            }
        } else {
            if num_row > K_REPORT_ITEM_LIMIT {
                analyse_vector_values(None, message.as_bytes(), num_row, &vector.array, true, b"Unknown");
                return;
            }
            printf("%s", &[Arg::S(message.as_bytes())]);
            for i_row in 0..num_row {
                if i_row % 5 == 0 {
                    printf("\n", &[]);
                }
                printf("%11.4g ", &[Arg::F(vector.array[u(i_row)])]);
            }
        }
        printf("\n", &[]);
    }

    /// `reportPackValue(message, vector, force)`: the values are printed in
    /// pack order next to the sorted indices, as in the original.
    pub fn report_pack_value(&self, _lp: &HighsLp, message: &str, vector: &HVector, force: bool) {
        if !self.report_ && !force {
            return;
        }
        if vector.pack_count > K_REPORT_ITEM_LIMIT {
            analyse_vector_values(None, message.as_bytes(), vector.pack_count, &vector.pack_value, true, b"Unknown");
            return;
        }
        printf("%s", &[Arg::S(message.as_bytes())]);
        let mut sorted_index = vector.pack_index.clone();
        let count = vector.pack_count.max(0) as usize;
        sorted_index[..count].sort_unstable();
        for en in 0..vector.pack_count.max(0) {
            let i_row = sorted_index[u(en)];
            if en % 5 == 0 {
                printf("\n", &[]);
            }
            printf("[%4d %11.4g] ", &[Arg::I(i_row as i32 as i64), Arg::F(vector.pack_value[u(en)])]);
        }
        printf("\n", &[]);
    }

    /// `debugCheckData(message)`. `factor_a` is the matrix the factor
    /// reads; its identity with the LP's matrix is the original's pointer
    /// comparison.
    pub fn debug_check_data(&self, lp: &HighsLp, factor_a: FactorMatrix<'_>, options: &HighsOptions, message: &str) -> HighsDebugStatus {
        if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::Ok;
        }
        let scale_status: &[u8] = if self.scale_set { b"non-NULL" } else { b"NULL" };
        let mut check_lp = lp.clone();
        let lo = &options.log_options;
        if !self.scale_set {
            let error0_found = factor_a.start.as_ptr() != lp.a_matrix_.start_.as_ptr();
            let error1_found = factor_a.index.as_ptr() != lp.a_matrix_.index_.as_ptr();
            let error2_found = factor_a.value.as_ptr() != lp.a_matrix_.value_.as_ptr();
            if error0_found || error1_found || error2_found {
                crate::io::highs_io::highs_log_user(
                    lo,
                    HighsLogType::Error,
                    "CheckNlaData: (%s) scale_ is %s lp_ - factor_ matrix pointer errors\n",
                    &[Arg::S(message.as_bytes()), Arg::S(scale_status)],
                );
                if error0_found {
                    let text = format!(
                        "a_matrix_.start_ pointer error: {} vs {}\n",
                        pointer_text(factor_a.start.as_ptr()),
                        pointer_text(lp.a_matrix_.start_.as_ptr())
                    );
                    crate::cxx::printf::stdout_write(text.as_bytes());
                }
                if error1_found {
                    printf("a_matrix_.index pointer error\n", &[]);
                }
                if error2_found {
                    printf("a_matrix_.value pointer error\n", &[]);
                }
                return HighsDebugStatus::LogicalError;
            }
        } else {
            check_lp.apply_scale();
        }
        let mut error_col: HighsInt = -1;
        for i_col in 0..check_lp.num_col_ + 1 {
            if check_lp.a_matrix_.start_[u(i_col)] != factor_a.start[u(i_col)] {
                error_col = i_col;
                break;
            }
        }
        if error_col >= 0 {
            crate::io::highs_io::highs_log_user(
                lo,
                HighsLogType::Error,
                "CheckNlaData: (%s) scale_ is %s check_lp.a_matrix_.start_ != factor_Astart for col %d (%d != %d)\n",
                &[
                    Arg::S(message.as_bytes()),
                    Arg::S(scale_status),
                    Arg::I(error_col as i32 as i64),
                    Arg::I(check_lp.a_matrix_.start_[u(error_col)] as i32 as i64),
                    Arg::I(factor_a.start[u(error_col)] as i32 as i64),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        let nnz = check_lp.num_nz();
        let mut error_el: HighsInt = -1;
        for i_el in 0..nnz {
            if check_lp.a_matrix_.index_[u(i_el)] != factor_a.index[u(i_el)] {
                error_el = i_el;
                break;
            }
        }
        if error_el >= 0 {
            crate::io::highs_io::highs_log_user(
                lo,
                HighsLogType::Error,
                "CheckNlaData: (%s) scale_ is %s check_lp.a_matrix_.index_ != factor_Aindex for el %d (%d != %d)\n",
                &[
                    Arg::S(message.as_bytes()),
                    Arg::S(scale_status),
                    Arg::I(error_el as i32 as i64),
                    Arg::I(check_lp.a_matrix_.index_[u(error_el)] as i32 as i64),
                    Arg::I(factor_a.index[u(error_el)] as i32 as i64),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        for i_el in 0..nnz {
            if check_lp.a_matrix_.value_[u(i_el)] != factor_a.value[u(i_el)] {
                error_el = i_el;
                break;
            }
        }
        if error_el >= 0 {
            crate::io::highs_io::highs_log_user(
                lo,
                HighsLogType::Error,
                "CheckNlaData: (%s) scale_ is %s check_lp.a_matrix_.value_ != factor_Avalue for el %d (%g != %g)\n",
                &[
                    Arg::S(message.as_bytes()),
                    Arg::S(scale_status),
                    Arg::I(error_el as i32 as i64),
                    Arg::F(check_lp.a_matrix_.value_[u(error_el)]),
                    Arg::F(factor_a.value[u(error_el)]),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        HighsDebugStatus::Ok
    }

    /// `debugCheckInvert(message, alt_debug_level)`. (As in the original,
    /// each check's status overwrites the previous one.)
    #[allow(unused_assignments)]
    pub fn debug_check_invert(&self, lp: &HighsLp, basic_index: &[HighsInt], options: &HighsOptions, message: &str, alt_debug_level: HighsInt) -> HighsDebugStatus {
        let use_debug_level = if alt_debug_level >= 0 { alt_debug_level } else { options.highs_debug_level };
        if use_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let force = alt_debug_level > options.highs_debug_level;
        let lo = &options.log_options;
        if force {
            highs_log_dev(lo, HighsLogType::Info, "CheckNlaINVERT:   Forcing debug\n", &[]);
        }
        let mut return_status;
        let num_row = lp.num_row_;
        let num_col = lp.num_col_;
        let a_start = &lp.a_matrix_.start_;
        let a_index = &lp.a_matrix_.index_;
        let a_value = &lp.a_matrix_.value_;
        let log_dev_level = options.log_dev_level.get();
        let report = log_dev_level != 0;

        highs_log_dev(lo, HighsLogType::Info, "\nCheckINVERT: %s\n", &[Arg::S(message.as_bytes())]);

        let mut column = HVector::default();
        let mut rhs = HVector::default();
        column.setup(num_row);
        rhs.setup(num_row);
        let mut residual;
        let mut expected_density = 1.0;

        let report_basis = log_dev_level > 1 && num_row < 20;
        {
            let mut random = HighsRandom::new(1);
            column.clear();
            rhs.clear();
            column.count = -1;
            if report_basis {
                highs_log_dev(lo, HighsLogType::Info, "Basis:", &[]);
            }
            for i_row in 0..num_row {
                rhs.index[u(rhs.count)] = i_row;
                rhs.count += 1;
                let value = random.fraction();
                column.array[u(i_row)] = value;
                let i_col = basic_index[u(i_row)];
                if report_basis {
                    highs_log_dev(lo, HighsLogType::Info, " %1d", &[Arg::I(i_col as i32 as i64)]);
                }
                if i_col < num_col {
                    for i_el in a_start[u(i_col)]..a_start[u(i_col + 1)] {
                        let index = a_index[u(i_el)];
                        rhs.array[u(index)] += value * a_value[u(i_el)];
                    }
                } else {
                    let index = i_col - num_col;
                    rhs.array[u(index)] += value;
                }
            }
            if report_basis {
                highs_log_dev(lo, HighsLogType::Info, "\n", &[]);
            }
            residual = rhs.clone();
            self.ftran(lp, basic_index, &mut rhs, expected_density, None);
            return_status = self.debug_report_invert_solution_error_vectors(lp, basic_index, options, false, &column, &rhs, &mut residual, force);
        }
        {
            rhs.clear();
            for i_row in 0..num_row {
                rhs.index[u(rhs.count)] = i_row;
                rhs.count += 1;
                let i_col = basic_index[u(i_row)];
                if i_col < num_col {
                    for i_el in a_start[u(i_col)]..a_start[u(i_col + 1)] {
                        rhs.array[u(i_row)] += column.array[u(a_index[u(i_el)])] * a_value[u(i_el)];
                    }
                } else {
                    rhs.array[u(i_row)] += column.array[u(i_col - num_col)];
                }
            }
            residual = rhs.clone();
            self.btran(lp, basic_index, &mut rhs, expected_density, None);
            return_status = self.debug_report_invert_solution_error_vectors(lp, basic_index, options, true, &column, &rhs, &mut residual, force);
        }
        if use_debug_level < K_HIGHS_DEBUG_LEVEL_EXPENSIVE as HighsInt {
            return return_status;
        }
        expected_density = 0.0;
        let mut inverse_error_norm = 0.0;
        let mut residual_error_norm = 0.0;
        {
            let check_col: HighsInt = -1;
            for i_row in 0..num_row {
                let i_col = basic_index[u(i_row)];
                column.clear();
                column.pack_flag = true;
                if i_col < num_col {
                    for k in a_start[u(i_col)]..a_start[u(i_col + 1)] {
                        let index = a_index[u(k)];
                        column.array[u(index)] = a_value[u(k)];
                        column.index[u(column.count)] = index;
                        column.count += 1;
                    }
                } else {
                    let index = i_col - num_col;
                    column.array[u(index)] = 1.0;
                    column.index[u(column.count)] = index;
                    column.count += 1;
                }
                let report_col = report && i_row == check_col;
                if report_col {
                    self.report_array(lp, "Check col before FTRAN", 0, &column, true);
                }
                let mut residual = column.clone();
                self.ftran(lp, basic_index, &mut column, expected_density, None);
                if report_col {
                    self.report_array(lp, "Check col after  FTRAN", 0, &column, true);
                }
                let mut inverse_col_error_norm = 0.0;
                for lc_i_row in 0..num_row {
                    let ck_value = if lc_i_row == i_row { 1.0 } else { 0.0 };
                    let inverse_error = (column.array[u(lc_i_row)] - ck_value).abs();
                    inverse_col_error_norm = crate::cxx::max(inverse_error, inverse_col_error_norm);
                }
                if report_col {
                    highs_log_dev(
                        lo,
                        HighsLogType::Info,
                        "CheckINVERT: Basic column %2d = %2d has inverse error %11.4g\n",
                        &[Arg::I(i_row as i32 as i64), Arg::I(i_col as i32 as i64), Arg::F(inverse_col_error_norm)],
                    );
                }
                inverse_error_norm = crate::cxx::max(inverse_col_error_norm, inverse_error_norm);
                let residual_col_error_norm = self.debug_invert_residual_error(lp, basic_index, false, &column, &mut residual);
                residual_error_norm = crate::cxx::max(residual_col_error_norm, residual_error_norm);
            }
            return_status = self.debug_report_invert_solution_error(options, "inverse", false, inverse_error_norm, residual_error_norm, force);
        }
        {
            let check_row: HighsInt = -2;
            inverse_error_norm = 0.0;
            residual_error_norm = 0.0;
            for i_row in 0..num_row {
                column.clear();
                column.pack_flag = true;
                for i_col in 0..num_row {
                    let i_var = basic_index[u(i_col)];
                    if i_var < num_col {
                        for k in a_start[u(i_var)]..a_start[u(i_var + 1)] {
                            if a_index[u(k)] == i_row {
                                column.array[u(i_col)] = a_value[u(k)];
                                break;
                            }
                        }
                    } else if i_var == num_col + i_row {
                        column.array[u(i_col)] = 1.0;
                    }
                }
                for i_col in 0..num_row {
                    if column.array[u(i_col)] != 0.0 {
                        column.index[u(column.count)] = i_col;
                        column.count += 1;
                    }
                }
                let report_row = report && i_row == check_row;
                if report_row {
                    self.report_array(lp, "Check col before BTRAN", 0, &column, true);
                }
                let mut residual = column.clone();
                self.btran(lp, basic_index, &mut column, expected_density, None);
                if report_row {
                    self.report_array(lp, "Check col after  BTRAN", 0, &column, true);
                }
                let mut inverse_col_error_norm = 0.0;
                for lc_i_row in 0..num_row {
                    let value = column.array[u(lc_i_row)];
                    let ck_value = if lc_i_row == i_row { 1.0 } else { 0.0 };
                    let inverse_error = (value - ck_value).abs();
                    inverse_col_error_norm = crate::cxx::max(inverse_error, inverse_col_error_norm);
                }
                if report_row {
                    highs_log_dev(
                        lo,
                        HighsLogType::Info,
                        "CheckINVERT: Basis matrix row %2d has inverse error %11.4g\n",
                        &[Arg::I(i_row as i32 as i64), Arg::F(inverse_col_error_norm)],
                    );
                }
                inverse_error_norm = crate::cxx::max(inverse_col_error_norm, inverse_error_norm);
                let residual_col_error_norm = self.debug_invert_residual_error(lp, basic_index, true, &column, &mut residual);
                residual_error_norm = crate::cxx::max(residual_col_error_norm, residual_error_norm);
            }
            return_status = self.debug_report_invert_solution_error(options, "inverse", true, inverse_error_norm, residual_error_norm, force);
        }
        return_status
    }

    /// `debugInvertResidualError(transposed, solution, residual)`.
    pub fn debug_invert_residual_error(&self, lp: &HighsLp, basic_index: &[HighsInt], transposed: bool, solution: &HVector, residual: &mut HVector) -> f64 {
        let num_row = lp.num_row_;
        let num_col = lp.num_col_;
        let a_start = &lp.a_matrix_.start_;
        let a_index = &lp.a_matrix_.index_;
        let a_value = &lp.a_matrix_.value_;
        if transposed {
            for i_row in 0..num_row {
                let i_col = basic_index[u(i_row)];
                if i_col < num_col {
                    for i_el in a_start[u(i_col)]..a_start[u(i_col + 1)] {
                        let index = a_index[u(i_el)];
                        let value = solution.array[u(index)];
                        residual.array[u(i_row)] -= value * a_value[u(i_el)];
                    }
                } else {
                    let index = i_col - num_col;
                    let value = solution.array[u(index)];
                    residual.array[u(i_row)] -= value;
                }
            }
        } else {
            for i_row in 0..num_row {
                let value = solution.array[u(i_row)];
                let i_col = basic_index[u(i_row)];
                if i_col < num_col {
                    for i_el in a_start[u(i_col)]..a_start[u(i_col + 1)] {
                        let index = a_index[u(i_el)];
                        residual.array[u(index)] -= value * a_value[u(i_el)];
                    }
                } else {
                    let index = i_col - num_col;
                    residual.array[u(index)] -= value;
                }
            }
        }
        let mut residual_error_norm = 0.0;
        for i_row in 0..num_row {
            let residual_error = residual.array[u(i_row)].abs();
            residual_error_norm = crate::cxx::max(residual_error, residual_error_norm);
        }
        residual_error_norm
    }

    /// `debugReportInvertSolutionError(transposed, true_solution, solution,
    /// residual, force)`.
    #[allow(clippy::too_many_arguments)]
    pub fn debug_report_invert_solution_error_vectors(
        &self,
        lp: &HighsLp,
        basic_index: &[HighsInt],
        options: &HighsOptions,
        transposed: bool,
        true_solution: &HVector,
        solution: &HVector,
        residual: &mut HVector,
        force: bool,
    ) -> HighsDebugStatus {
        let num_row = lp.num_row_;
        let mut solve_error_norm = 0.0;
        for i_row in 0..num_row {
            let solve_error = (solution.array[u(i_row)] - true_solution.array[u(i_row)]).abs();
            solve_error_norm = crate::cxx::max(solve_error, solve_error_norm);
        }
        let residual_error_norm = self.debug_invert_residual_error(lp, basic_index, transposed, solution, residual);
        self.debug_report_invert_solution_error(options, "random solution", transposed, solve_error_norm, residual_error_norm, force)
    }

    /// `debugReportInvertSolutionError(source, transposed, solve_error_norm,
    /// residual_error_norm, force)`.
    pub fn debug_report_invert_solution_error(
        &self,
        options: &HighsOptions,
        source: &str,
        transposed: bool,
        solve_error_norm: f64,
        residual_error_norm: f64,
        force: bool,
    ) -> HighsDebugStatus {
        let lo = &options.log_options;
        let mut return_status = HighsDebugStatus::Ok;
        let type_: &[u8] = if transposed { b"transposed " } else { b"" };
        let solve_excessive = K_SOLVE_LARGE_ERROR.sqrt();
        let residual_excessive = K_RESIDUAL_LARGE_ERROR.sqrt();
        if solve_error_norm != 0.0 {
            let (value_adjective, mut report_level): (&[u8], HighsLogType) = if solve_error_norm > solve_excessive {
                (b"Excessive", HighsLogType::Error)
            } else if solve_error_norm > K_SOLVE_LARGE_ERROR {
                (b"Large", HighsLogType::Warning)
            } else {
                (b"Small", HighsLogType::Info)
            };
            if force {
                report_level = HighsLogType::Info;
            }
            highs_log_dev(
                lo,
                report_level,
                "CheckINVERT:   %-9s (%9.4g) norm for %s%s solve error\n",
                &[Arg::S(value_adjective), Arg::F(solve_error_norm), Arg::S(type_), Arg::S(source.as_bytes())],
            );
        }
        if residual_error_norm != 0.0 {
            let (value_adjective, mut report_level): (&[u8], HighsLogType) = if residual_error_norm > residual_excessive {
                return_status = HighsDebugStatus::Error;
                (b"Excessive", HighsLogType::Error)
            } else if residual_error_norm > K_RESIDUAL_LARGE_ERROR {
                return_status = HighsDebugStatus::Warning;
                (b"Large", HighsLogType::Warning)
            } else {
                (b"Small", HighsLogType::Info)
            };
            if force {
                report_level = HighsLogType::Info;
            }
            highs_log_dev(
                lo,
                report_level,
                "CheckINVERT:   %-9s (%9.4g) norm for %s%s residual error\n",
                &[Arg::S(value_adjective), Arg::F(residual_error_norm), Arg::S(type_), Arg::S(source.as_bytes())],
            );
        }
        return_status
    }

    /// `putInvert()`.
    pub fn put_invert(&mut self) {
        self.simplex_iterate_.valid_ = true;
        self.simplex_iterate_.invert_ = self.factor_.get_invert();
    }

    /// `getInvert()`.
    pub fn get_invert(&mut self) {
        let invert = self.simplex_iterate_.invert_.clone();
        self.factor_.set_invert(&invert);
    }
}
