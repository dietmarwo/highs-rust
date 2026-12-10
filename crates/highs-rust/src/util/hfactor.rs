//! Port of `highs/util/HFactor.cpp`, `HFactorRefactor.cpp`,
//! `HFactorExtend.cpp` and `HFactorUtils.cpp`: the basis matrix
//! factorization `PBQ = LU`, its updates, and the solves FTRAN and BTRAN.
//!
//! # Differences in form (not in behaviour)
//!
//! - **The matrix and `basic_index` are arguments.** The original keeps
//!   pointers to the caller's constraint matrix and basic variables. The
//!   port takes them where they are read: `setup*` (matrix), `build`,
//!   `rebuild` (both), `update` (both, for the APF method only) and
//!   `add_rows` (`basic_index`). `basic_index` is permuted in place, as
//!   in the original. `setup_matrix` only records that the matrix is valid.
//! - **PAMI updates take slices.** The original chains several updates
//!   through `HVector::next` and `update` dispatches to `updateCFT`; the
//!   port's `update_multi` takes the vectors and rows as slices.
//! - **Fields are public**, so that `HSimplexNla` (a friend in the
//!   original) and the gates can reach them.
//!
//! # Undefined behaviour kept in view
//!
//! - `build` reads `u_last_p[num_row - 1]` with `num_row == 0`: noted.
//! - `updateMPF` reads `u_start[p_logic + 1]`, one past the end for the
//!   last pivot (`buildFinish` has shrunk `u_start` to `num_row`). The
//!   stale entry depends on the vector's history: noted (hazard H40).
//! - Several solve loops append to the RHS index without a bound. An
//!   input vector that lists a zero entry, or has an unknown count with
//!   the PF or APF methods, makes them write outside the index: noted.

use crate::cxx::cast::f64_to_highs_int;
use crate::cxx::printf::{printf, Arg};
use crate::cxx::ub;
use crate::cxx::{max, min};
use crate::io::highs_io::{highs_log_dev, HighsLogOptions};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::hstruct::RefactorInfo;
use crate::util::factor_timer::*;
use crate::util::hfactor_const::*;
use crate::util::hfactor_debug::*;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_type::HighsBool;
use crate::util::highs_utils::hf;
use crate::util::hvector::HVector;
use std::cell::Cell;
use std::rc::Rc;

/// `kBuildKernelReturnTimeout`.
pub const K_BUILD_KERNEL_RETURN_TIMEOUT: HighsInt = -1;

/// The constraint matrix as `HFactor` reads it: column starts, row indices
/// and values (the original's `a_start`, `a_index`, `a_value`).
#[derive(Clone, Copy, Debug)]
pub struct FactorMatrix<'a> {
    pub start: &'a [HighsInt],
    pub index: &'a [HighsInt],
    pub value: &'a [f64],
}

impl<'a> FactorMatrix<'a> {
    /// The arrays of a (column-wise) `HighsSparseMatrix`.
    pub fn of(m: &'a HighsSparseMatrix) -> Self {
        FactorMatrix { start: &m.start_, index: &m.index_, value: &m.value_ }
    }
}

/// `InvertibleRepresentation`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InvertibleRepresentation {
    pub l_pivot_index: Vec<HighsInt>,
    pub l_pivot_lookup: Vec<HighsInt>,
    pub l_start: Vec<HighsInt>,
    pub l_index: Vec<HighsInt>,
    pub l_value: Vec<f64>,
    pub lr_start: Vec<HighsInt>,
    pub lr_index: Vec<HighsInt>,
    pub lr_value: Vec<f64>,
    pub u_pivot_lookup: Vec<HighsInt>,
    pub u_pivot_index: Vec<HighsInt>,
    pub u_pivot_value: Vec<f64>,
    pub u_start: Vec<HighsInt>,
    pub u_last_p: Vec<HighsInt>,
    pub u_index: Vec<HighsInt>,
    pub u_value: Vec<f64>,
    pub ur_start: Vec<HighsInt>,
    pub ur_lastp: Vec<HighsInt>,
    pub ur_space: Vec<HighsInt>,
    pub ur_index: Vec<HighsInt>,
    pub ur_value: Vec<f64>,
    pub pf_start: Vec<HighsInt>,
    pub pf_index: Vec<HighsInt>,
    pub pf_value: Vec<f64>,
    pub pf_pivot_index: Vec<HighsInt>,
    pub pf_pivot_value: Vec<f64>,
}

impl InvertibleRepresentation {
    /// `clear()`.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

impl RefactorInfo {
    /// `RefactorInfo::clear()` (HFactorRefactor.cpp).
    pub fn clear(&mut self) {
        self.use_ = false;
        self.build_synthetic_tick = 0.0;
        self.pivot_var.clear();
        self.pivot_row.clear();
        self.pivot_type.clear();
    }
}

/// `HFactor`.
#[derive(Clone, Default)]
pub struct HFactor {
    pub build_real_tick: f64,
    pub build_synthetic_tick: f64,
    pub rank_deficiency: HighsInt,
    pub row_with_no_pivot: Vec<HighsInt>,
    pub col_with_no_pivot: Vec<HighsInt>,
    pub var_with_no_pivot: Vec<HighsInt>,
    pub refactor_info_: RefactorInfo,
    pub basis_matrix_num_el: HighsInt,
    pub invert_num_el: HighsInt,
    pub kernel_dim: HighsInt,
    pub kernel_num_el: HighsInt,
    pub num_active_nz_: HighsInt,
    pub min_time_bound_: f64,
    pub max_time_bound_: f64,
    pub num_row: HighsInt,
    pub num_col: HighsInt,
    pub num_basic: HighsInt,
    pub inv_num_row: f64,
    pub(crate) small_node_triangular_solve: bool,

    // Private in the original.
    pub a_matrix_valid: bool,
    pub pivot_threshold: f64,
    pub pivot_tolerance: f64,
    pub highs_debug_level: HighsInt,
    pub time_limit_: f64,
    pub log_options: HighsLogOptions,
    pub use_original_hfactor_logic: bool,
    pub debug_report_: bool,
    pub basis_matrix_limit_size: HighsInt,
    pub update_method: HighsInt,

    pub nwork: HighsInt,
    pub iwork: Vec<HighsInt>,
    pub dwork: Vec<f64>,

    pub b_var: Vec<HighsInt>,
    pub b_start: Vec<HighsInt>,
    pub b_index: Vec<HighsInt>,
    pub b_value: Vec<f64>,

    pub permute: Vec<HighsInt>,

    pub mc_var: Vec<HighsInt>,
    pub mc_start: Vec<HighsInt>,
    pub mc_count_a: Vec<HighsInt>,
    pub mc_count_n: Vec<HighsInt>,
    pub mc_space: Vec<HighsInt>,
    pub mc_index: Vec<HighsInt>,
    pub mc_value: Vec<f64>,
    pub mc_min_pivot: Vec<f64>,

    pub mr_start: Vec<HighsInt>,
    pub mr_count: Vec<HighsInt>,
    pub mr_space: Vec<HighsInt>,
    pub mr_count_before: Vec<HighsInt>,
    pub mr_index: Vec<HighsInt>,

    pub mwz_column_index: Vec<HighsInt>,
    pub mwz_column_mark: Vec<HighsBool>,
    pub mwz_column_array: Vec<f64>,

    pub col_link_first: Vec<HighsInt>,
    pub col_link_next: Vec<HighsInt>,
    pub col_link_last: Vec<HighsInt>,
    pub row_link_first: Vec<HighsInt>,
    pub row_link_next: Vec<HighsInt>,
    pub row_link_last: Vec<HighsInt>,

    pub l_pivot_lookup: Vec<HighsInt>,
    pub l_pivot_index: Vec<HighsInt>,
    pub l_start: Vec<HighsInt>,
    pub l_index: Vec<HighsInt>,
    pub l_value: Vec<f64>,
    pub lr_start: Vec<HighsInt>,
    pub lr_index: Vec<HighsInt>,
    pub lr_value: Vec<f64>,

    pub u_pivot_lookup: Vec<HighsInt>,
    pub u_pivot_index: Vec<HighsInt>,
    pub u_pivot_value: Vec<f64>,
    pub u_merit_x: HighsInt,
    pub u_total_x: HighsInt,
    pub u_start: Vec<HighsInt>,
    pub u_last_p: Vec<HighsInt>,
    pub u_index: Vec<HighsInt>,
    pub u_value: Vec<f64>,
    pub ur_start: Vec<HighsInt>,
    pub ur_lastp: Vec<HighsInt>,
    pub ur_space: Vec<HighsInt>,
    pub ur_index: Vec<HighsInt>,
    pub ur_value: Vec<f64>,

    pub pf_pivot_value: Vec<f64>,
    pub pf_pivot_index: Vec<HighsInt>,
    pub pf_start: Vec<HighsInt>,
    pub pf_index: Vec<HighsInt>,
    pub pf_value: Vec<f64>,

    pub rhs_: HVector,
}

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

/// `index[count++] = value`, noting a write outside the index array (the
/// original writes there when an input vector lists a zero entry, so that
/// the row is appended again, or when the count is unknown, -1).
#[inline]
fn push_index(index: &mut [HighsInt], count: &mut HighsInt, value: HighsInt) {
    match index.get_mut(*count as usize) {
        Some(slot) if *count >= 0 => *slot = value,
        _ => ub::note("HFactor writes outside the RHS index array"),
    }
    *count += 1;
}

/// `solveMatrixT` (static in HFactor.cpp).
#[allow(clippy::too_many_arguments)]
fn solve_matrix_t(
    x_start: HighsInt,
    x_end: HighsInt,
    y_start: HighsInt,
    y_end: HighsInt,
    t_index: &[HighsInt],
    t_value: &[f64],
    t_pivot: f64,
    rhs_count: &mut HighsInt,
    rhs_index: &mut [HighsInt],
    rhs_array: &mut [f64],
) {
    let mut pivot_multiplier = 0.0;
    for k in x_start..x_end {
        pivot_multiplier += t_value[u(k)] * rhs_array[u(t_index[u(k)])];
    }
    if pivot_multiplier.abs() > K_HIGHS_TINY {
        let mut work_count = *rhs_count;
        pivot_multiplier /= t_pivot;
        for k in y_start..y_end {
            let index = t_index[u(k)];
            let value0 = rhs_array[u(index)];
            let value1 = value0 - pivot_multiplier * t_value[u(k)];
            if value0 == 0.0 {
                // (With an unknown count, -1, as in the APF FTRAN of a dense
                // RHS, the original writes rhs_index[-1].)
                push_index(rhs_index, &mut work_count, index);
            }
            rhs_array[u(index)] = if value1.abs() < K_HIGHS_TINY { K_HIGHS_ZERO } else { value1 };
        }
        *rhs_count = work_count;
    }
}

/// Solve the active rows of a small triangular factor in pivot order.
/// The support mask replaces the DFS stack. The factor's pivot order is
/// already topological, including the extra upper pivots added by FT.
#[allow(clippy::too_many_arguments)]
fn solve_small_triangular(
    base_rows: usize,
    lookup: &[HighsInt],
    pivot_index: &[HighsInt],
    pivot_value: Option<&[f64]>,
    starts: &[HighsInt],
    ends: &[HighsInt],
    index: &[HighsInt],
    values: &[f64],
    reverse: bool,
    rhs: &mut HVector,
) {
    let mut pending = [0u64; 16];
    let mut pending_chunks = 0u16;
    let mut reached = [0u64; 16];
    for &row in &rhs.index[..u(rhs.count)] {
        let pivot = u(lookup[u(row)]);
        pending[pivot >> 6] |= 1u64 << (pivot & 63);
        pending_chunks |= 1u16 << (pivot >> 6);
    }
    let mut extra_work = 0;
    let mut count = 0;
    while pending_chunks != 0 {
        let chunk = if reverse { 15 - pending_chunks.leading_zeros() as usize }
            else { pending_chunks.trailing_zeros() as usize };
        let mask = pending[chunk];
        let offset = if reverse { 63 - mask.leading_zeros() as usize }
            else { mask.trailing_zeros() as usize };
        let pivot = (chunk << 6) + offset;
        let bit = 1u64 << offset;
        pending[chunk] &= !bit;
        if pending[chunk] == 0 {
            pending_chunks &= !(1u16 << chunk);
        }
        let row = u(pivot_index[pivot]);
        let mut multiplier = rhs.array[row];
        if multiplier.abs() <= K_HIGHS_TINY {
            rhs.array[row] = 0.0;
            continue;
        }
        let start = u(starts[pivot]);
        let end = u(ends[pivot]);
        if pivot >= base_rows && (reached[chunk] & bit) != 0 {
            extra_work += 20 + 10 * (end - start);
        }
        if let Some(diagonal) = pivot_value {
            multiplier /= diagonal[pivot];
            rhs.array[row] = multiplier;
        }
        rhs.index[count] = row as HighsInt;
        count += 1;
        for (&target, &coefficient) in index[start..end].iter().zip(&values[start..end]) {
            let target = u(target);
            rhs.array[target] -= multiplier * coefficient;
            let position = u(lookup[target]);
            debug_assert!(if reverse { position < pivot } else { position > pivot });
            let chunk = position >> 6;
            let bit = 1u64 << (position & 63);
            pending[chunk] |= bit;
            pending_chunks |= 1u16 << chunk;
            reached[chunk] |= bit;
        }
    }
    rhs.count = count as HighsInt;
    rhs.synthetic_tick += extra_work as f64;
}

/// `solveHyper` (static in HFactor.cpp). `h_end` is given as a slice and an
/// offset into it, since the original passes `&l_start[1]`.
#[allow(clippy::too_many_arguments)]
fn solve_hyper(
    h_size: HighsInt,
    h_lookup: &[HighsInt],
    h_pivot_index: &[HighsInt],
    h_pivot_value: Option<&[f64]>,
    h_start: &[HighsInt],
    h_end: &[HighsInt],
    h_end_offset: usize,
    h_index: &[HighsInt],
    h_value: &[f64],
    rhs: &mut HVector,
    small_order: Option<bool>,
) {
    if let Some(reverse) = small_order.filter(|_| h_pivot_index.len() <= 1024) {
        solve_small_triangular(
            u(h_size), h_lookup, h_pivot_index, h_pivot_value, h_start,
            &h_end[h_end_offset..], h_index, h_value, reverse, rhs,
        );
        return;
    }
    let mut rhs_count = rhs.count;
    let HVector { index: rhs_index, array: rhs_array, cwork, iwork, synthetic_tick, count, .. } = rhs;
    let list_mark = cwork;
    // list_index is iwork[0..], list_stack is iwork[h_size..]: they alias
    // the same array, as in the original.
    let stack_base = u(h_size);
    let h_end_at = |i: HighsInt| h_end[h_end_offset + u(i)];
    let mut list_count: HighsInt = 0;
    let mut count_pivot: HighsInt = 0;
    let mut count_entry: HighsInt = 0;

    for i in 0..rhs_count {
        let i_trans = h_lookup[u(rhs_index[u(i)])];
        if list_mark[u(i_trans)] != 0 {
            continue;
        }
        let mut hi_ = i_trans;
        let mut hk = h_start[u(hi_)];
        let mut end = h_end_at(hi_);
        let mut n_stack: HighsInt = -1;
        list_mark[u(hi_)] = 1;
        loop {
            if hk < end {
                let hi_sub = h_lookup[u(h_index[u(hk)])];
                hk += 1;
                if list_mark[u(hi_sub)] == 0 {
                    list_mark[u(hi_sub)] = 1;
                    n_stack += 1;
                    iwork[stack_base + u(n_stack)] = hi_;
                    n_stack += 1;
                    iwork[stack_base + u(n_stack)] = hk;
                    hi_ = hi_sub;
                    hk = h_start[u(hi_)];
                    end = h_end_at(hi_);
                    if hi_ >= h_size {
                        count_pivot += 1;
                        count_entry += end - hk;
                    }
                }
            } else {
                iwork[u(list_count)] = hi_;
                list_count += 1;
                if n_stack == -1 {
                    break;
                }
                hk = iwork[stack_base + u(n_stack)];
                n_stack -= 1;
                hi_ = iwork[stack_base + u(n_stack)];
                end = h_end_at(hi_);
                n_stack -= 1;
            }
        }
    }

    *synthetic_tick += (count_pivot * 20 + count_entry * 10) as f64;

    rhs_count = 0;
    match h_pivot_value {
        None => {
            let mut i_list = list_count - 1;
            while i_list >= 0 {
                let i = iwork[u(i_list)];
                list_mark[u(i)] = 0;
                let pivot_row = h_pivot_index[u(i)];
                let pivot_multiplier = rhs_array[u(pivot_row)];
                if pivot_multiplier.abs() > K_HIGHS_TINY {
                    rhs_index[u(rhs_count)] = pivot_row;
                    rhs_count += 1;
                    let entries = u(h_start[u(i)])..u(h_end_at(i));
                    if !entries.is_empty() {
                        for (&row, &coefficient) in h_index[entries.clone()].iter().zip(&h_value[entries]) {
                            rhs_array[u(row)] -= pivot_multiplier * coefficient;
                        }
                    }
                } else {
                    rhs_array[u(pivot_row)] = 0.0;
                }
                i_list -= 1;
            }
        }
        Some(h_pivot_value) => {
            let mut i_list = list_count - 1;
            while i_list >= 0 {
                let i = iwork[u(i_list)];
                list_mark[u(i)] = 0;
                let pivot_row = h_pivot_index[u(i)];
                let mut pivot_multiplier = rhs_array[u(pivot_row)];
                if pivot_multiplier.abs() > K_HIGHS_TINY {
                    pivot_multiplier /= h_pivot_value[u(i)];
                    rhs_array[u(pivot_row)] = pivot_multiplier;
                    rhs_index[u(rhs_count)] = pivot_row;
                    rhs_count += 1;
                    let entries = u(h_start[u(i)])..u(h_end_at(i));
                    if !entries.is_empty() {
                        for (&row, &coefficient) in h_index[entries.clone()].iter().zip(&h_value[entries]) {
                            rhs_array[u(row)] -= pivot_multiplier * coefficient;
                        }
                    }
                } else {
                    rhs_array[u(pivot_row)] = 0.0;
                }
                i_list -= 1;
            }
        }
    }
    *count = rhs_count;
}

/// `std::vector::resize` that reports whether the data moved (the
/// original's check for a relocation, used only by the timing model).
fn resize_moved<T: Clone + Default>(v: &mut Vec<T>, to_size: HighsInt, moved: &mut bool) {
    let from_p = v.as_ptr();
    v.resize(u(to_size), T::default());
    if v.as_ptr() != from_p {
        *moved = true;
    }
}

impl HFactor {
    pub fn new() -> Self {
        Self::default()
    }

    /// `setup(a_matrix, basic_index, ...)`: nothing when `basic_index` is
    /// empty.
    #[allow(clippy::too_many_arguments)]
    pub fn setup_from_matrix(
        &mut self,
        a_matrix: &HighsSparseMatrix,
        basic_index: &[HighsInt],
        pivot_threshold: f64,
        pivot_tolerance: f64,
        highs_debug_level: HighsInt,
        log_options: Option<&HighsLogOptions>,
    ) {
        let basic_index_size = basic_index.len() as HighsInt;
        if basic_index_size <= 0 {
            return;
        }
        self.setup_general(a_matrix, basic_index_size, pivot_threshold, pivot_tolerance, highs_debug_level, log_options);
    }

    /// `setupGeneral(a_matrix, num_basic, basic_index, ...)`.
    pub fn setup_general(
        &mut self,
        a_matrix: &HighsSparseMatrix,
        num_basic: HighsInt,
        pivot_threshold: f64,
        pivot_tolerance: f64,
        highs_debug_level: HighsInt,
        log_options: Option<&HighsLogOptions>,
    ) {
        self.setup_general_raw(
            a_matrix.num_col_,
            a_matrix.num_row_,
            num_basic,
            FactorMatrix::of(a_matrix),
            pivot_threshold,
            pivot_tolerance,
            highs_debug_level,
            log_options,
            true,
            K_UPDATE_METHOD_FT,
        );
    }

    /// `setup(num_col, num_row, a_start, a_index, a_value, basic_index, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn setup(
        &mut self,
        num_col: HighsInt,
        num_row: HighsInt,
        a: FactorMatrix<'_>,
        pivot_threshold: f64,
        pivot_tolerance: f64,
        highs_debug_level: HighsInt,
        log_options: Option<&HighsLogOptions>,
        use_original_hfactor_logic: bool,
        update_method: HighsInt,
    ) {
        self.setup_general_raw(
            num_col,
            num_row,
            num_row,
            a,
            pivot_threshold,
            pivot_tolerance,
            highs_debug_level,
            log_options,
            use_original_hfactor_logic,
            update_method,
        );
    }

    /// `setupGeneral(num_col, num_row, num_basic, a_start, a_index, a_value,
    /// basic_index, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn setup_general_raw(
        &mut self,
        num_col: HighsInt,
        num_row: HighsInt,
        num_basic: HighsInt,
        a: FactorMatrix<'_>,
        pivot_threshold: f64,
        pivot_tolerance: f64,
        highs_debug_level: HighsInt,
        log_options: Option<&HighsLogOptions>,
        use_original_hfactor_logic: bool,
        update_method: HighsInt,
    ) {
        self.num_row = num_row;
        self.num_col = num_col;
        self.num_basic = num_basic;
        self.inv_num_row = 1.0 / num_row as f64;
        self.a_matrix_valid = true;
        self.pivot_threshold = max(K_MIN_PIVOT_THRESHOLD, min(pivot_threshold, K_MAX_PIVOT_THRESHOLD));
        self.pivot_tolerance = max(K_MIN_PIVOT_TOLERANCE, min(pivot_tolerance, K_MAX_PIVOT_TOLERANCE));
        self.highs_debug_level = highs_debug_level;
        self.time_limit_ = K_HIGHS_INF;
        // log_data: fresh copies of the three settings, and the stream.
        let mut lo = HighsLogOptions::default();
        match log_options {
            None => {
                lo.output_flag = Some(Rc::new(Cell::new(false)));
                lo.log_to_console = Some(Rc::new(Cell::new(true)));
                lo.log_dev_level = Some(Rc::new(Cell::new(0)));
                lo.log_stream = None;
            }
            Some(l) => {
                lo.output_flag = Some(Rc::new(Cell::new(l.output_flag.as_ref().expect("output_flag").get())));
                lo.log_to_console = Some(Rc::new(Cell::new(l.log_to_console.as_ref().expect("log_to_console").get())));
                lo.log_dev_level = Some(Rc::new(Cell::new(l.log_dev_level.as_ref().expect("log_dev_level").get())));
                lo.log_stream = l.log_stream.clone();
            }
        }
        self.log_options = lo;

        self.use_original_hfactor_logic = use_original_hfactor_logic;
        self.update_method = update_method;

        self.dwork = vec![0.0; u(num_row)];

        self.basis_matrix_limit_size = 0;
        self.iwork = vec![0; u(num_row + 1)];
        for i in 0..num_col {
            let count = a.start[u(i + 1)] - a.start[u(i)];
            match self.iwork.get_mut(u(count)) {
                Some(w) if count >= 0 => *w += 1,
                _ => ub::note("HFactor::setup: a column has more entries than rows"),
            }
        }
        let b_max_dim = max(num_row, num_basic);
        let mut i = num_row;
        let mut counted: HighsInt = 0;
        while i >= 0 && counted < b_max_dim {
            self.basis_matrix_limit_size += i * self.iwork[u(i)];
            counted += self.iwork[u(i)];
            i -= 1;
        }
        self.basis_matrix_limit_size += b_max_dim;
        let limit = self.basis_matrix_limit_size;

        self.b_var.resize(u(b_max_dim), 0);
        self.b_start.resize(u(b_max_dim + 1), 0);
        self.b_index.resize(u(limit), 0);
        self.b_value.resize(u(limit), 0.0);

        self.permute.resize(u(max(num_row, num_basic)), 0);

        let mc_dim = u(num_basic);
        self.mc_var.resize(mc_dim, 0);
        self.mc_start.resize(mc_dim, 0);
        self.mc_count_a.resize(mc_dim, 0);
        self.mc_count_n.resize(mc_dim, 0);
        self.mc_space.resize(mc_dim, 0);
        self.mc_min_pivot.resize(mc_dim, 0.0);
        self.mc_index.resize(u(limit * K_MC_EXTRA_ENTRIES_MULTIPLIER), 0);
        self.mc_value.resize(u(limit * K_MC_EXTRA_ENTRIES_MULTIPLIER), 0.0);

        self.mr_start.resize(u(num_row), 0);
        self.mr_count.resize(u(num_row), 0);
        self.mr_space.resize(u(num_row), 0);
        self.mr_count_before.resize(u(num_row), 0);
        self.mr_index.resize(u(limit * K_MR_EXTRA_ENTRIES_MULTIPLIER), 0);

        self.mwz_column_mark = vec![0; u(num_row)];
        self.mwz_column_index.resize(u(num_row), 0);
        self.mwz_column_array = vec![0.0; u(num_row)];

        self.col_link_first = vec![-1; u(num_row + 1)];
        self.col_link_next.resize(u(num_basic), 0);
        self.col_link_last.resize(u(num_basic), 0);

        self.row_link_first = vec![-1; u(num_basic + 1)];
        self.row_link_next.resize(u(num_row), 0);
        self.row_link_last.resize(u(num_row), 0);

        self.l_pivot_lookup.resize(u(num_row), 0);
        self.u_pivot_lookup.resize(u(num_row), 0);

        self.rhs_.setup(num_row);
        self.rhs_.count = -1;
    }

    /// `setupMatrix(...)`: the matrix is passed to the calls that read it,
    /// so this only marks it valid.
    pub fn setup_matrix(&mut self) {
        self.a_matrix_valid = true;
    }

    /// `build(factor_timer_clock_pointer)`: forms `PBQ = LU` and returns
    /// the rank deficiency (or `K_BUILD_KERNEL_RETURN_TIMEOUT`).
    pub fn build(&mut self, a: FactorMatrix<'_>, basic_index: &mut [HighsInt], clock: Option<&HighsTimerClock>) -> HighsInt {
        // After addRows (which invalidates the matrix: the original only
        // asserts a_matrix_valid) the work arrays are still sized for the
        // rows at setup, and the original writes past them.
        if u(self.num_row) > self.mr_count_before.len() {
            ub::note("HFactor::build after addRows: the work arrays are sized for the rows at setup");
            return 0;
        }
        let mut build_timer = HighsTimer::new();
        build_timer.start(0);
        let ft = FactorTimer;
        if self.refactor_info_.use_ {
            ft.start(FACTOR_REINVERT, clock);
            self.rank_deficiency = self.rebuild(a, basic_index, clock);
            ft.stop(FACTOR_REINVERT, clock);
            if self.rank_deficiency == 0 {
                return 0;
            }
        }
        self.refactor_info_.clear();
        // A basic variable outside [0, num_col + num_row) makes buildSimple
        // read outside the matrix or mr_count_before. buildMarkSingC writes
        // such variables (num_col + row for the fictitious rows) when there
        // are more basic variables than rows, so a second build of such a
        // basis is undefined in the original.
        let num_tot = self.num_col + self.num_row;
        if basic_index[..u(self.num_basic)].iter().any(|&v| v < 0 || v >= num_tot) {
            ub::note("HFactor::build: a basic variable is outside the matrix");
            return 0;
        }
        ft.start(FACTOR_INVERT, clock);
        self.build_synthetic_tick = 0.0;
        ft.start(FACTOR_INVERT_SIMPLE, clock);
        self.build_simple(a, basic_index);
        ft.stop(FACTOR_INVERT_SIMPLE, clock);
        ft.start(FACTOR_INVERT_KERNEL, clock);
        let build_kernel_return = self.build_kernel(&build_timer);
        ft.stop(FACTOR_INVERT_KERNEL, clock);
        if build_kernel_return == K_BUILD_KERNEL_RETURN_TIMEOUT {
            return K_BUILD_KERNEL_RETURN_TIMEOUT;
        }
        self.rank_deficiency = build_kernel_return;
        let incomplete_basis = self.num_basic < self.num_row;
        if self.rank_deficiency != 0 || incomplete_basis {
            ft.start(FACTOR_INVERT_DEFICIENT, clock);
            if self.num_basic == self.num_row {
                highs_log_dev(
                    &self.log_options,
                    HighsLogType::Warning,
                    &hf("Rank deficiency of %{H} identified in basis matrix\n"),
                    &[hi(self.rank_deficiency)],
                );
            }
            self.build_handle_rank_deficiency(basic_index);
            self.build_mark_sing_c(basic_index);
            ft.stop(FACTOR_INVERT_DEFICIENT, clock);
        }
        if incomplete_basis {
            self.refactor_info_.clear();
            return self.rank_deficiency - (self.num_row - self.num_basic);
        }
        ft.start(FACTOR_INVERT_FINISH, clock);
        self.build_finish(basic_index);
        ft.stop(FACTOR_INVERT_FINISH, clock);
        if self.rank_deficiency != 0 {
            self.refactor_info_.clear();
        } else {
            self.refactor_info_.build_synthetic_tick = self.build_synthetic_tick;
        }
        let last_p = if self.num_row >= 1 {
            self.u_last_p[u(self.num_row - 1)]
        } else {
            ub::note("HFactor::build reads u_last_p[-1] with no rows");
            0
        };
        self.invert_num_el = self.l_start[u(self.num_row)] + last_p + self.num_row;
        self.kernel_dim -= self.rank_deficiency;
        debug_log_rank_deficiency(
            self.highs_debug_level,
            &self.log_options,
            self.rank_deficiency,
            self.basis_matrix_num_el,
            self.invert_num_el,
            self.kernel_dim,
            self.kernel_num_el,
            self.nwork,
        );
        ft.stop(FACTOR_INVERT, clock);
        self.rank_deficiency
    }

    /// `ftranCall(vector, expected_density, clock)`.
    pub fn ftran_call(&self, vector: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        let use_indices = vector.count >= 0;
        let ft = FactorTimer;
        ft.start(FACTOR_FTRAN, clock);
        self.ftran_l(vector, expected_density, clock);
        self.ftran_u(vector, expected_density, clock);
        if use_indices {
            vector.re_index();
        }
        ft.stop(FACTOR_FTRAN, clock);
    }

    /// `ftranCall(std::vector<double>& vector, clock)`.
    pub fn ftran_call_vec(&mut self, vector: &mut Vec<f64>, clock: Option<&HighsTimerClock>) {
        let ft = FactorTimer;
        ft.start(FACTOR_FTRAN, clock);
        let mut rhs = std::mem::take(&mut self.rhs_);
        rhs.clear_scalars();
        rhs.array = std::mem::take(vector);
        rhs.count = -1;
        let expected_density = 1.0;
        self.ftran_call(&mut rhs, expected_density, clock);
        *vector = std::mem::take(&mut rhs.array);
        self.rhs_ = rhs;
        ft.stop(FACTOR_FTRAN, clock);
    }

    /// Squared norm of a row of the inverse when neither triangular
    /// factor nor a subsequent update can spread its unit right-hand side.
    pub(crate) fn single_row_weight(&self, row: HighsInt) -> Option<f64> {
        if self.update_method != K_UPDATE_METHOD_FT || !self.pf_pivot_index.is_empty() {
            return None;
        }
        let l = u(self.l_pivot_lookup[u(row)]);
        let upper = u(self.u_pivot_lookup[u(row)]);
        if self.lr_start[l] < self.lr_start[l + 1] || self.ur_start[upper] < self.ur_lastp[upper] {
            return None;
        }
        let entry = 1.0 / self.u_pivot_value[upper];
        if entry.is_finite() && entry.abs() > K_HIGHS_TINY {
            Some(entry * entry)
        } else {
            None
        }
    }

    /// Compute inverse row norms for a small, unupdated factor by solving
    /// several independent unit right-hand sides together.
    pub(crate) fn small_inverse_row_norms(&self, weights: &mut [f64]) -> Option<Vec<usize>> {
        const BLOCK: usize = 8;
        let n = u(self.num_row);
        if !(BLOCK..=128).contains(&n) || self.update_method != K_UPDATE_METHOD_FT
            || !self.pf_pivot_index.is_empty() || self.u_pivot_index.len() != n
        {
            return None;
        }
        let mut block = vec![[0.0_f64; BLOCK]; n];
        let mut counts = vec![0; n];
        for first in (0..n).step_by(BLOCK) {
            block.fill([0.0; BLOCK]);
            let active = BLOCK.min(n - first);
            for k in 0..active {
                block[first + k][k] = 1.0;
            }
            for (i, &row) in self.u_pivot_index.iter().enumerate() {
                let pivot = self.u_pivot_value[i];
                let mut values = block[u(row)];
                for value in &mut values {
                    *value = if value.abs() > K_HIGHS_TINY { *value / pivot } else { 0.0 };
                }
                block[u(row)] = values;
                if values.iter().any(|&value| value != 0.0) {
                    for entry in u(self.ur_start[i])..u(self.ur_lastp[i]) {
                        let multiplier = self.ur_value[entry];
                        let target = &mut block[u(self.ur_index[entry])];
                        for k in 0..BLOCK {
                            target[k] -= values[k] * multiplier;
                        }
                    }
                }
            }
            for (i, &row) in self.l_pivot_index[..n].iter().enumerate().rev() {
                let mut values = block[u(row)];
                for value in &mut values {
                    if value.abs() <= K_HIGHS_TINY {
                        *value = 0.0;
                    }
                }
                block[u(row)] = values;
                if values.iter().any(|&value| value != 0.0) {
                    for entry in u(self.lr_start[i])..u(self.lr_start[i + 1]) {
                        let multiplier = self.lr_value[entry];
                        let target = &mut block[u(self.lr_index[entry])];
                        for k in 0..BLOCK {
                            target[k] -= values[k] * multiplier;
                        }
                    }
                }
            }
            let mut norm = [0.0; BLOCK];
            let mut count = [0; BLOCK];
            for values in &block {
                for k in 0..BLOCK {
                    norm[k] += values[k] * values[k];
                    count[k] += usize::from(values[k] != 0.0);
                }
            }
            weights[first..first + active].copy_from_slice(&norm[..active]);
            counts[first..first + active].copy_from_slice(&count[..active]);
        }
        Some(counts)
    }

    /// `btranCall(vector, expected_density, clock)`.
    pub fn btran_call(&self, vector: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        let use_indices = vector.count >= 0;
        let ft = FactorTimer;
        ft.start(FACTOR_BTRAN, clock);
        self.btran_u(vector, expected_density, clock);
        self.btran_l(vector, expected_density, clock);
        if use_indices {
            vector.re_index();
        }
        ft.stop(FACTOR_BTRAN, clock);
    }

    /// `btranCall(std::vector<double>& vector, clock)`.
    pub fn btran_call_vec(&mut self, vector: &mut Vec<f64>, clock: Option<&HighsTimerClock>) {
        let mut rhs = std::mem::take(&mut self.rhs_);
        rhs.clear_scalars();
        rhs.array = std::mem::take(vector);
        rhs.count = -1;
        let expected_density = 1.0;
        self.btran_call(&mut rhs, expected_density, clock);
        *vector = std::mem::take(&mut rhs.array);
        self.rhs_ = rhs;
    }

    /// `update(aq, ep, iRow, hint)` for one basis change. The matrix and
    /// `basic_index` are read by the APF method only.
    pub fn update(
        &mut self,
        aq: &HVector,
        ep: &HVector,
        i_row: HighsInt,
        hint: &mut HighsInt,
        a: FactorMatrix<'_>,
        basic_index: &[HighsInt],
    ) {
        self.refactor_info_.clear();
        if self.update_method == K_UPDATE_METHOD_FT {
            self.update_ft(aq, ep, i_row);
        }
        if self.update_method == K_UPDATE_METHOD_PF {
            self.update_pf(aq, i_row, hint);
        }
        if self.update_method == K_UPDATE_METHOD_MPF {
            self.update_mpf(aq, ep, i_row, hint);
        }
        if self.update_method == K_UPDATE_METHOD_APF {
            self.update_apf(aq, ep, i_row, a, basic_index);
        }
    }

    /// `update(aq, ep, iRow, hint)` with `aq->next` set: several basis
    /// changes at once (`updateCFT`).
    pub fn update_multi(&mut self, aq: &[&HVector], ep: &[&HVector], i_row: &[HighsInt]) {
        self.refactor_info_.clear();
        self.update_cft(aq, ep, i_row);
    }

    /// `setPivotThreshold(new_pivot_threshold)`.
    pub fn set_pivot_threshold(&mut self, new_pivot_threshold: f64) -> bool {
        if new_pivot_threshold < K_MIN_PIVOT_THRESHOLD {
            return false;
        }
        if new_pivot_threshold > K_MAX_PIVOT_THRESHOLD {
            return false;
        }
        self.pivot_threshold = new_pivot_threshold;
        true
    }

    /// `setTimeLimit(time_limit)`.
    pub fn set_time_limit(&mut self, time_limit: f64) {
        self.time_limit_ = K_HIGHS_INF;
        if time_limit < 0.0 {
            return;
        }
        self.time_limit_ = time_limit;
    }

    /// `setDebugReport(debug_report)`.
    pub fn set_debug_report(&mut self, debug_report: bool) {
        self.debug_report_ = debug_report;
    }

    /// `luClear()`.
    pub fn lu_clear(&mut self) {
        self.l_start.clear();
        self.l_start.push(0);
        self.l_index.clear();
        self.l_value.clear();
        self.u_pivot_index.clear();
        self.u_pivot_value.clear();
        self.u_start.clear();
        self.u_start.push(0);
        self.u_index.clear();
        self.u_value.clear();
    }

    // Local in-line functions of HFactor.h.

    fn col_insert(&mut self, i_col: HighsInt, i_row: HighsInt, value: f64) {
        let iput = self.mc_start[u(i_col)] + self.mc_count_a[u(i_col)];
        self.mc_count_a[u(i_col)] += 1;
        self.mc_index[u(iput)] = i_row;
        self.mc_value[u(iput)] = value;
    }

    fn col_store_n(&mut self, i_col: HighsInt, i_row: HighsInt, value: f64) {
        self.mc_count_n[u(i_col)] += 1;
        let iput = self.mc_start[u(i_col)] + self.mc_space[u(i_col)] - self.mc_count_n[u(i_col)];
        self.mc_index[u(iput)] = i_row;
        self.mc_value[u(iput)] = value;
    }

    fn col_fix_max(&mut self, i_col: HighsInt) {
        let mut max_value = 0.0;
        let start = self.mc_start[u(i_col)];
        for k in start..start + self.mc_count_a[u(i_col)] {
            max_value = max(max_value, self.mc_value[u(k)].abs());
        }
        self.mc_min_pivot[u(i_col)] = max(max_value * self.pivot_threshold, self.pivot_tolerance);
    }

    fn col_delete(&mut self, i_col: HighsInt, i_row: HighsInt) -> f64 {
        let mut idel = self.mc_start[u(i_col)];
        self.mc_count_a[u(i_col)] -= 1;
        let imov = idel + self.mc_count_a[u(i_col)];
        while self.mc_index[u(idel)] != i_row {
            idel += 1;
        }
        let pivot_multiplier = self.mc_value[u(idel)];
        self.mc_index[u(idel)] = self.mc_index[u(imov)];
        self.mc_value[u(idel)] = self.mc_value[u(imov)];
        pivot_multiplier
    }

    fn row_insert(&mut self, i_col: HighsInt, i_row: HighsInt) {
        let iput = self.mr_start[u(i_row)] + self.mr_count[u(i_row)];
        self.mr_count[u(i_row)] += 1;
        self.mr_index[u(iput)] = i_col;
    }

    fn row_delete(&mut self, i_col: HighsInt, i_row: HighsInt) {
        let mut idel = self.mr_start[u(i_row)];
        self.mr_count[u(i_row)] -= 1;
        let imov = idel + self.mr_count[u(i_row)];
        while self.mr_index[u(idel)] != i_col {
            idel += 1;
        }
        self.mr_index[u(idel)] = self.mr_index[u(imov)];
    }

    fn clink_add(&mut self, index: HighsInt, count: HighsInt) {
        let mover = self.col_link_first[u(count)];
        self.col_link_last[u(index)] = -2 - count;
        self.col_link_next[u(index)] = mover;
        self.col_link_first[u(count)] = index;
        if mover >= 0 {
            self.col_link_last[u(mover)] = index;
        }
    }

    fn clink_del(&mut self, index: HighsInt) {
        let xlast = self.col_link_last[u(index)];
        let xnext = self.col_link_next[u(index)];
        if xlast >= 0 {
            self.col_link_next[u(xlast)] = xnext;
        } else {
            self.col_link_first[u(-xlast - 2)] = xnext;
        }
        if xnext >= 0 {
            self.col_link_last[u(xnext)] = xlast;
        }
    }

    fn rlink_add(&mut self, index: HighsInt, count: HighsInt) {
        let mover = self.row_link_first[u(count)];
        self.row_link_last[u(index)] = -2 - count;
        self.row_link_next[u(index)] = mover;
        self.row_link_first[u(count)] = index;
        if mover >= 0 {
            self.row_link_last[u(mover)] = index;
        }
    }

    fn rlink_del(&mut self, index: HighsInt) {
        let xlast = self.row_link_last[u(index)];
        let xnext = self.row_link_next[u(index)];
        if xlast >= 0 {
            self.row_link_next[u(xlast)] = xnext;
        } else {
            self.row_link_first[u(-xlast - 2)] = xnext;
        }
        if xnext >= 0 {
            self.row_link_last[u(xnext)] = xlast;
        }
    }

    fn push_refactor(&mut self, i_row: HighsInt, i_var: HighsInt, pivot_type: i8) {
        self.refactor_info_.pivot_row.push(i_row);
        self.refactor_info_.pivot_var.push(i_var);
        self.refactor_info_.pivot_type.push(pivot_type);
    }

    /// `buildSimple()`: unit columns and singletons, then the kernel set up.
    pub fn build_simple(&mut self, a: FactorMatrix<'_>, basic_index: &[HighsInt]) {
        self.lu_clear();
        let num_row = self.num_row;
        let num_col = self.num_col;
        let num_basic = self.num_basic;

        self.permute = vec![-1; u(num_basic)];

        let mut bcount_x: HighsInt = 0;
        for x in self.mr_count_before.iter_mut().take(u(num_row)) {
            *x = 0;
        }
        self.nwork = 0;
        self.iwork = vec![0; u(num_basic + 1)];
        for i_col in 0..num_basic {
            let i_mat = basic_index[u(i_col)];
            let mut i_row: HighsInt = -1;
            let mut pivot_type: i8 = K_PIVOT_ILLEGAL;
            if i_mat >= num_col {
                let lc_i_row = i_mat - num_col;
                if self.mr_count_before[u(lc_i_row)] >= 0 {
                    pivot_type = K_PIVOT_LOGICAL;
                    i_row = lc_i_row;
                } else {
                    self.mr_count_before[u(lc_i_row)] += 1;
                    self.b_index[u(bcount_x)] = lc_i_row;
                    self.b_value[u(bcount_x)] = 1.0;
                    bcount_x += 1;
                    self.iwork[u(self.nwork)] = i_col;
                    self.nwork += 1;
                }
            } else {
                let start = a.start[u(i_mat)];
                let count = a.start[u(i_mat + 1)] - start;
                let mut ok_unit_col = false;
                if count == 1 {
                    ok_unit_col = a.value[u(start)] == 1.0 && self.mr_count_before[u(a.index[u(start)])] >= 0;
                }
                if ok_unit_col {
                    pivot_type = K_PIVOT_COL_SINGLETON;
                    i_row = a.index[u(start)];
                } else {
                    for k in start..start + count {
                        self.mr_count_before[u(a.index[u(k)])] += 1;
                        self.b_index[u(bcount_x)] = a.index[u(k)];
                        self.b_value[u(bcount_x)] = a.value[u(k)];
                        bcount_x += 1;
                    }
                    self.iwork[u(self.nwork)] = i_col;
                    self.nwork += 1;
                }
            }
            if i_row >= 0 {
                self.permute[u(i_col)] = i_row;
                self.l_start.push(self.l_index.len() as HighsInt);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as HighsInt);
                self.mr_count_before[u(i_row)] = -num_basic;
                self.push_refactor(i_row, i_mat, pivot_type);
            }
            self.b_start[u(i_col + 1)] = bcount_x;
            self.b_var[u(i_col)] = i_mat;
        }
        self.basis_matrix_num_el = num_row - self.nwork + bcount_x;
        self.build_synthetic_tick += (bcount_x * 60 + (num_row - self.nwork) * 80) as f64;

        // 2. Singletons
        let mut t2_search: f64 = 0.0;
        let mut t2_store_l = self.l_index.len() as f64;
        let mut t2_store_u = self.u_index.len() as f64;
        let mut t2_store_p = self.nwork as f64;
        while self.nwork > 0 {
            let nwork_last = self.nwork;
            self.nwork = 0;
            for i in 0..nwork_last {
                let i_col = self.iwork[u(i)];
                let start = self.b_start[u(i_col)];
                let end = self.b_start[u(i_col + 1)];
                let mut pivot_k: HighsInt = -1;
                let mut found_row_singleton = false;
                let mut count: HighsInt = 0;

                t2_search += (end - start) as f64;
                for k in start..end {
                    let i_row = self.b_index[u(k)];
                    if self.mr_count_before[u(i_row)] == 1 {
                        pivot_k = k;
                        found_row_singleton = true;
                        break;
                    }
                    if self.mr_count_before[u(i_row)] > 1 {
                        pivot_k = k;
                        count += 1;
                    }
                }

                if found_row_singleton {
                    let pivot_multiplier = 1.0 / self.b_value[u(pivot_k)];
                    for section in 0..2 {
                        let p0 = if section == 0 { start } else { pivot_k + 1 };
                        let p1 = if section == 0 { pivot_k } else { end };
                        for k in p0..p1 {
                            let i_row = self.b_index[u(k)];
                            if self.mr_count_before[u(i_row)] > 0 {
                                self.l_index.push(i_row);
                                self.l_value.push(self.b_value[u(k)] * pivot_multiplier);
                            } else {
                                self.u_index.push(i_row);
                                self.u_value.push(self.b_value[u(k)]);
                            }
                            self.mr_count_before[u(i_row)] -= 1;
                        }
                    }
                    let i_row = self.b_index[u(pivot_k)];
                    self.mr_count_before[u(i_row)] = 0;
                    self.permute[u(i_col)] = i_row;
                    self.l_start.push(self.l_index.len() as HighsInt);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(self.b_value[u(pivot_k)]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                    self.push_refactor(i_row, basic_index[u(i_col)], K_PIVOT_ROW_SINGLETON);
                } else if count == 1 {
                    for k in start..pivot_k {
                        self.u_index.push(self.b_index[u(k)]);
                        self.u_value.push(self.b_value[u(k)]);
                    }
                    for k in pivot_k + 1..end {
                        self.u_index.push(self.b_index[u(k)]);
                        self.u_value.push(self.b_value[u(k)]);
                    }
                    let i_row = self.b_index[u(pivot_k)];
                    self.mr_count_before[u(i_row)] = 0;
                    self.permute[u(i_col)] = i_row;
                    self.l_start.push(self.l_index.len() as HighsInt);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(self.b_value[u(pivot_k)]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                    self.push_refactor(i_row, basic_index[u(i_col)], K_PIVOT_COL_SINGLETON);
                } else {
                    self.iwork[u(self.nwork)] = i_col;
                    self.nwork += 1;
                }
            }
            if nwork_last == self.nwork {
                break;
            }
        }
        t2_store_l = self.l_index.len() as f64 - t2_store_l;
        t2_store_u = self.u_index.len() as f64 - t2_store_u;
        t2_store_p -= self.nwork as f64;
        self.build_synthetic_tick += t2_search * 20.0 + (t2_store_p + t2_store_l + t2_store_u) * 80.0;

        // 3. Prepare the kernel parts
        self.row_link_first = vec![-1; u(num_basic + 1)];
        self.mr_count = vec![0; u(num_row)];
        let mut mr_count_x: HighsInt = 0;
        self.num_active_nz_ = 0;
        for i_row in 0..num_row {
            let count = self.mr_count_before[u(i_row)];
            if count > 0 {
                self.mr_start[u(i_row)] = mr_count_x;
                self.mr_space[u(i_row)] = count * 2;
                mr_count_x += count * 2;
                self.rlink_add(i_row, count);
                self.num_active_nz_ += count;
            }
        }
        self.mr_index.resize(u(mr_count_x), 0);

        self.col_link_first = vec![-1; u(num_row + 1)];
        self.mc_index.clear();
        self.mc_value.clear();
        self.mc_count_a = vec![0; u(num_basic)];
        self.mc_count_n = vec![0; u(num_basic)];
        let mut mc_count_x: HighsInt = 0;
        for i in 0..self.nwork {
            let i_col = self.iwork[u(i)];
            self.mc_var[u(i_col)] = self.b_var[u(i_col)];
            self.mc_start[u(i_col)] = mc_count_x;
            self.mc_space[u(i_col)] = (self.b_start[u(i_col + 1)] - self.b_start[u(i_col)]) * 2;
            mc_count_x += self.mc_space[u(i_col)];
            self.mc_index.resize(u(mc_count_x), 0);
            self.mc_value.resize(u(mc_count_x), 0.0);
            for k in self.b_start[u(i_col)]..self.b_start[u(i_col + 1)] {
                let i_row = self.b_index[u(k)];
                let value = self.b_value[u(k)];
                if self.mr_count_before[u(i_row)] > 0 {
                    self.col_insert(i_col, i_row, value);
                    self.row_insert(i_col, i_row);
                } else {
                    self.col_store_n(i_col, i_row, value);
                }
            }
            self.col_fix_max(i_col);
            self.clink_add(i_col, self.mc_count_a[u(i_col)]);
        }
        self.build_synthetic_tick += ((num_row + self.nwork + mc_count_x) * 40 + mr_count_x * 20) as f64;
        self.kernel_dim = self.nwork;
        self.kernel_num_el = self.num_active_nz_;
        self.min_time_bound_ = K_HIGHS_INF;
        self.max_time_bound_ = 0.0;
    }

    /// `buildKernel()`: Markowitz pivoting on the kernel. Returns the rank
    /// deficiency, or `K_BUILD_KERNEL_RETURN_TIMEOUT`.
    pub fn build_kernel(&mut self, build_timer: &HighsTimer) -> HighsInt {
        let mut fake_search: f64 = 0.0;
        let mut fake_fill: f64 = 0.0;
        let mut fake_eliminate: f64 = 0.0;
        let mut search_k: HighsInt = 0;
        let num_row = self.num_row;
        let num_basic = self.num_basic;

        let check_for_timeout = self.time_limit_ < K_HIGHS_INF;
        let mut num_defer_pivot: HighsInt = 0;
        let max_timer_frequency: HighsInt = 1000;
        let mut timer_frequency: HighsInt = 100;
        let mut previous_iteration_time = build_timer.read(0);
        let mut average_iteration_time = 0.0;
        let mut previous_num_active_nz = self.num_active_nz_;
        let mut average_num_active_nz_change_rate = 0.0;
        let mut resize_data_shift = false;
        let running_average_mu = |timer_frequency: HighsInt| -> (f64, f64) {
            let mu0 = (1.0 * timer_frequency as f64) / (10.0 * max_timer_frequency as f64);
            (mu0, 1.0 - mu0)
        };
        let (mut mu0, mut mu1) = running_average_mu(timer_frequency);

        loop {
            let more = self.nwork > 0;
            self.nwork -= 1;
            if !more {
                break;
            }
            // (The original calls reportAsm() when nwork == -11, which
            // cannot happen inside this loop.)
            if check_for_timeout && search_k > 0 && search_k % timer_frequency == 0 {
                let current_time = build_timer.read(0);
                let time_difference = current_time - previous_iteration_time;
                previous_iteration_time = current_time;
                let iteration_time = time_difference / (1.0 * timer_frequency as f64);
                if !resize_data_shift {
                    average_iteration_time = mu1 * average_iteration_time + mu0 * iteration_time;
                    if timer_frequency > 1 && time_difference > self.time_limit_ / 1e1 {
                        timer_frequency = max(1 as HighsInt, timer_frequency / 10);
                        (mu0, mu1) = running_average_mu(timer_frequency);
                    }
                }
                let num_active_nz_change_rate =
                    (self.num_active_nz_ - previous_num_active_nz) as f64 / timer_frequency as f64;
                previous_num_active_nz = self.num_active_nz_;
                average_num_active_nz_change_rate =
                    mu1 * average_num_active_nz_change_rate + mu0 * num_active_nz_change_rate;
                let mut iterations_left = self.kernel_dim - search_k + num_defer_pivot + 1;
                if average_num_active_nz_change_rate < -1.0 {
                    let active_nz_iterations_left =
                        f64_to_highs_int(-(self.num_active_nz_ as f64) / average_num_active_nz_change_rate);
                    iterations_left = min(active_nz_iterations_left, iterations_left);
                }
                let remaining_time_bound = average_iteration_time * iterations_left as f64;
                let total_time_bound = current_time + remaining_time_bound;
                self.min_time_bound_ = min(total_time_bound, self.min_time_bound_);
                self.max_time_bound_ = max(total_time_bound, self.max_time_bound_);
                if current_time > self.time_limit_ || total_time_bound > self.time_limit_ {
                    return K_BUILD_KERNEL_RETURN_TIMEOUT;
                }
                resize_data_shift = false;
            }
            // 1. Search for the pivot
            let mut j_col_pivot: HighsInt = -1;
            let mut i_row_pivot: HighsInt = -1;
            let search_limit = min(self.nwork, 8 as HighsInt);
            let mut search_count: HighsInt = 0;
            let merit_limit = 1.0 * num_basic as f64 * num_row as f64;
            let mut merit_pivot = merit_limit;
            search_k += 1;
            let mut found_pivot = false;
            if !found_pivot && self.col_link_first[1] != -1 {
                j_col_pivot = self.col_link_first[1];
                i_row_pivot = self.mc_index[u(self.mc_start[u(j_col_pivot)])];
                found_pivot = true;
            }
            if !found_pivot && self.row_link_first[1] != -1 {
                i_row_pivot = self.row_link_first[1];
                j_col_pivot = self.mr_index[u(self.mr_start[u(i_row_pivot)])];
                found_pivot = true;
            }
            let max_count = max(num_row, num_basic);
            let mut count: HighsInt = 2;
            while !found_pivot && count <= max_count {
                if count <= num_row {
                    let mut j = self.col_link_first[u(count)];
                    while j != -1 {
                        let min_pivot = self.mc_min_pivot[u(j)];
                        let start = self.mc_start[u(j)];
                        let end = start + self.mc_count_a[u(j)];
                        for k in start..end {
                            if self.mc_value[u(k)].abs() >= min_pivot {
                                let i = self.mc_index[u(k)];
                                let row_count = self.mr_count[u(i)];
                                let merit_local = 1.0 * (count - 1) as f64 * (row_count - 1) as f64;
                                if merit_pivot > merit_local {
                                    merit_pivot = merit_local;
                                    j_col_pivot = j;
                                    i_row_pivot = i;
                                    found_pivot = found_pivot || (row_count < count);
                                }
                            }
                        }
                        let sc = search_count;
                        search_count += 1;
                        if sc >= search_limit && merit_pivot < merit_limit {
                            found_pivot = true;
                        }
                        if found_pivot {
                            break;
                        }
                        fake_search += count as f64;
                        j = self.col_link_next[u(j)];
                    }
                }
                if count <= num_basic {
                    let mut i = self.row_link_first[u(count)];
                    while i != -1 {
                        let start = self.mr_start[u(i)];
                        let end = start + self.mr_count[u(i)];
                        for k in start..end {
                            let j = self.mr_index[u(k)];
                            let column_count = self.mc_count_a[u(j)];
                            let merit_local = 1.0 * (count - 1) as f64 * (column_count - 1) as f64;
                            if merit_local < merit_pivot {
                                let mut ifind = self.mc_start[u(j)];
                                while self.mc_index[u(ifind)] != i {
                                    ifind += 1;
                                }
                                if self.mc_value[u(ifind)].abs() >= self.mc_min_pivot[u(j)] {
                                    merit_pivot = merit_local;
                                    j_col_pivot = j;
                                    i_row_pivot = i;
                                    found_pivot = found_pivot || (column_count <= count);
                                }
                            }
                        }
                        let sc = search_count;
                        search_count += 1;
                        if sc >= search_limit && merit_pivot < merit_limit {
                            found_pivot = true;
                        }
                        if found_pivot {
                            break;
                        }
                        i = self.row_link_next[u(i)];
                    }
                    fake_search += count as f64;
                }
                count += 1;
            }
            // 1.4. Nothing found: singular
            if i_row_pivot < 0 {
                self.rank_deficiency = self.nwork + 1;
                highs_log_dev(
                    &self.log_options,
                    HighsLogType::Warning,
                    "Factorization identifies rank deficiency of %d\n",
                    &[Arg::I(self.rank_deficiency as i32 as i64)],
                );
                return self.rank_deficiency;
            }
            // 2. Elimination
            self.num_active_nz_ -= 1;
            let pivot_multiplier = self.col_delete(j_col_pivot, i_row_pivot);
            self.row_delete(j_col_pivot, i_row_pivot);
            self.clink_del(j_col_pivot);
            self.rlink_del(i_row_pivot);
            if pivot_multiplier.abs() < self.pivot_tolerance {
                highs_log_dev(
                    &self.log_options,
                    HighsLogType::Warning,
                    "Defer singular pivot = %11.4g\n",
                    &[Arg::F(pivot_multiplier)],
                );
                num_defer_pivot += 1;
                if self.mr_count[u(i_row_pivot)] == 0 {
                    self.clink_add(j_col_pivot, self.mc_count_a[u(j_col_pivot)]);
                } else {
                    self.zero_col(j_col_pivot, pivot_multiplier);
                    self.rlink_add(i_row_pivot, self.mr_count[u(i_row_pivot)]);
                }
                self.nwork += 1;
                continue;
            }
            // (basic_index[jColPivot] equals mc_var[jColPivot], which
            // buildSimple copied from it.)
            self.permute[u(j_col_pivot)] = i_row_pivot;
            let var = self.mc_var[u(j_col_pivot)];
            self.push_refactor(i_row_pivot, var, K_PIVOT_MARKOWITZ);

            // 2.2. Store active pivot column to L
            let start_a = self.mc_start[u(j_col_pivot)];
            let end_a = start_a + self.mc_count_a[u(j_col_pivot)];
            let mut mwz_column_count: HighsInt = 0;
            for k in start_a..end_a {
                let i_row = self.mc_index[u(k)];
                let value = self.mc_value[u(k)] / pivot_multiplier;
                self.mwz_column_index[u(mwz_column_count)] = i_row;
                mwz_column_count += 1;
                self.mwz_column_array[u(i_row)] = value;
                self.mwz_column_mark[u(i_row)] = 1;
                self.l_index.push(i_row);
                self.l_value.push(value);
                self.mr_count_before[u(i_row)] = self.mr_count[u(i_row)];
                // (The original casts iRow to int here.)
                self.row_delete(j_col_pivot, i_row as i32 as HighsInt);
            }
            self.num_active_nz_ -= end_a - start_a;
            self.l_start.push(self.l_index.len() as HighsInt);
            fake_fill += (2 * self.mc_count_a[u(j_col_pivot)]) as f64;

            // 2.3. Store non active pivot column to U
            let end_n = start_a + self.mc_space[u(j_col_pivot)];
            let start_n = end_n - self.mc_count_n[u(j_col_pivot)];
            for i in start_n..end_n {
                self.u_index.push(self.mc_index[u(i)]);
                self.u_value.push(self.mc_value[u(i)]);
            }
            self.u_pivot_index.push(i_row_pivot);
            self.u_pivot_value.push(pivot_multiplier);
            self.u_start.push(self.u_index.len() as HighsInt);
            fake_fill += (end_n - start_n) as f64;

            // 2.4. Loop over pivot row to eliminate other columns
            let row_start = self.mr_start[u(i_row_pivot)];
            let row_end = row_start + self.mr_count[u(i_row_pivot)];
            for row_k in row_start..row_end {
                let i_col = self.mr_index[u(row_k)];
                let my_count = self.mc_count_a[u(i_col)];
                let my_start = self.mc_start[u(i_col)];
                let my_end = my_start + my_count - 1;
                let my_pivot = self.col_delete(i_col, i_row_pivot);
                self.col_store_n(i_col, i_row_pivot, my_pivot);
                self.num_active_nz_ -= 1;

                // 2.4.2. Elimination on the overlapping part
                let mut n_fillin = mwz_column_count;
                let mut n_cancel: HighsInt = 0;
                for my_k in my_start..my_end {
                    let i_row = self.mc_index[u(my_k)];
                    let mut value = self.mc_value[u(my_k)];
                    if self.mwz_column_mark[u(i_row)] != 0 {
                        self.mwz_column_mark[u(i_row)] = 0;
                        n_fillin -= 1;
                        value -= my_pivot * self.mwz_column_array[u(i_row)];
                        if value.abs() < K_HIGHS_TINY {
                            value = 0.0;
                            n_cancel += 1;
                        }
                        self.mc_value[u(my_k)] = value;
                    }
                }
                self.num_active_nz_ -= n_cancel;
                fake_eliminate += mwz_column_count as f64;
                fake_eliminate += (n_fillin * 2) as f64;

                // 2.4.3. Remove cancellation gaps
                if n_cancel > 0 {
                    let mut new_end = my_start;
                    for my_k in my_start..my_end {
                        if self.mc_value[u(my_k)] != 0.0 {
                            self.mc_index[u(new_end)] = self.mc_index[u(my_k)];
                            self.mc_value[u(new_end)] = self.mc_value[u(my_k)];
                            new_end += 1;
                        } else {
                            let r = self.mc_index[u(my_k)];
                            self.row_delete(i_col, r);
                        }
                    }
                    self.mc_count_a[u(i_col)] = new_end - my_start;
                }

                // 2.4.4. Insert fill-in
                if n_fillin > 0 {
                    if self.mc_count_a[u(i_col)] + self.mc_count_n[u(i_col)] + n_fillin > self.mc_space[u(i_col)] {
                        let p1 = self.mc_start[u(i_col)];
                        let p2 = p1 + self.mc_count_a[u(i_col)];
                        let p3 = p1 + self.mc_space[u(i_col)] - self.mc_count_n[u(i_col)];
                        let p4 = p1 + self.mc_space[u(i_col)];
                        self.mc_space[u(i_col)] += max(self.mc_space[u(i_col)], n_fillin);
                        let p5 = self.mc_index.len() as HighsInt;
                        self.mc_start[u(i_col)] = p5;
                        let p7 = p5 + self.mc_space[u(i_col)] - self.mc_count_n[u(i_col)];
                        let new_size = p5 + self.mc_space[u(i_col)];
                        resize_moved(&mut self.mc_index, new_size, &mut resize_data_shift);
                        resize_moved(&mut self.mc_value, new_size, &mut resize_data_shift);
                        self.mc_index.copy_within(u(p1)..u(p2), u(p5));
                        self.mc_value.copy_within(u(p1)..u(p2), u(p5));
                        self.mc_index.copy_within(u(p3)..u(p4), u(p7));
                        self.mc_value.copy_within(u(p3)..u(p4), u(p7));
                    }
                    for i in 0..mwz_column_count {
                        let i_row = self.mwz_column_index[u(i)];
                        if self.mwz_column_mark[u(i_row)] != 0 {
                            let v = -my_pivot * self.mwz_column_array[u(i_row)];
                            self.col_insert(i_col, i_row, v);
                            self.num_active_nz_ += 1;
                        }
                    }
                    for i in 0..mwz_column_count {
                        let i_row = self.mwz_column_index[u(i)];
                        if self.mwz_column_mark[u(i_row)] != 0 {
                            if self.mr_count[u(i_row)] == self.mr_space[u(i_row)] {
                                let p1 = self.mr_start[u(i_row)];
                                let p2 = p1 + self.mr_count[u(i_row)];
                                let p3 = self.mr_index.len() as HighsInt;
                                self.mr_start[u(i_row)] = p3;
                                self.mr_space[u(i_row)] *= 2;
                                let new_size = p3 + self.mr_space[u(i_row)];
                                resize_moved(&mut self.mr_index, new_size, &mut resize_data_shift);
                                self.mr_index.copy_within(u(p1)..u(p2), u(p3));
                            }
                            self.row_insert(i_col, i_row);
                        }
                    }
                }

                // 2.4.5. Reset pivot column mark
                for i in 0..mwz_column_count {
                    let r = self.mwz_column_index[u(i)];
                    self.mwz_column_mark[u(r)] = 1;
                }

                // 2.4.6. Fix max value and link list
                self.col_fix_max(i_col);
                if my_count != self.mc_count_a[u(i_col)] {
                    self.clink_del(i_col);
                    self.clink_add(i_col, self.mc_count_a[u(i_col)]);
                }
            }

            // 2.5. Clear pivot column buffer
            for i in 0..mwz_column_count {
                let r = self.mwz_column_index[u(i)];
                self.mwz_column_mark[u(r)] = 0;
            }

            // 2.6. Correct row links for the remaining active part
            for i in start_a..end_a {
                let i_row = self.mc_index[u(i)];
                if self.mr_count_before[u(i_row)] != self.mr_count[u(i_row)] {
                    self.rlink_del(i_row);
                    self.rlink_add(i_row, self.mr_count[u(i_row)]);
                }
            }
        }
        self.build_synthetic_tick += fake_search * 20.0 + fake_fill * 160.0 + fake_eliminate * 80.0;
        self.rank_deficiency = 0;
        self.rank_deficiency
    }

    /// `buildHandleRankDeficiency()`.
    pub fn build_handle_rank_deficiency(&mut self, basic_index: &[HighsInt]) {
        let num_row = self.num_row;
        let num_basic = self.num_basic;
        debug_report_rank_deficiency(
            0,
            self.highs_debug_level,
            &self.log_options,
            num_row,
            &self.permute,
            &self.iwork,
            basic_index,
            self.rank_deficiency,
            &self.row_with_no_pivot,
            &self.col_with_no_pivot,
        );
        if num_basic < num_row {
            self.rank_deficiency += num_row - num_basic;
        }
        let rd = self.rank_deficiency;
        self.row_with_no_pivot.resize(u(rd), 0);
        self.col_with_no_pivot.resize(u(rd), 0);
        let mut lc_rank_deficiency: HighsInt = 0;
        if num_basic < num_row {
            self.iwork.resize(u(num_row), 0);
        } else if num_basic > num_row {
            self.iwork.resize(u(num_basic), 0);
        }
        for i in 0..num_row {
            self.iwork[u(i)] = -1;
        }
        for i in 0..num_basic {
            let perm_i = self.permute[u(i)];
            if perm_i >= 0 {
                self.iwork[u(perm_i)] = basic_index[u(i)];
            } else {
                self.col_with_no_pivot[u(lc_rank_deficiency)] = i;
                lc_rank_deficiency += 1;
            }
        }
        if num_basic < num_row {
            self.permute.resize(u(num_row), 0);
            for i in num_basic..num_row {
                self.col_with_no_pivot[u(lc_rank_deficiency)] = i;
                lc_rank_deficiency += 1;
                self.permute[u(i)] = -1;
            }
        }
        lc_rank_deficiency = 0;
        for i in 0..num_row {
            if self.iwork[u(i)] < 0 {
                self.row_with_no_pivot[u(lc_rank_deficiency)] = i;
                self.iwork[u(i)] = -(lc_rank_deficiency + 1);
                lc_rank_deficiency += 1;
            }
        }
        if num_row < num_basic {
            for i in num_row..num_basic {
                self.row_with_no_pivot[u(lc_rank_deficiency)] = i;
                self.iwork[u(i)] = -(lc_rank_deficiency + 1);
                lc_rank_deficiency += 1;
            }
        }
        debug_report_rank_deficiency(
            1,
            self.highs_debug_level,
            &self.log_options,
            num_row,
            &self.permute,
            &self.iwork,
            basic_index,
            self.rank_deficiency,
            &self.row_with_no_pivot,
            &self.col_with_no_pivot,
        );
        let row_rank_deficiency = self.rank_deficiency - max(num_basic - num_row, 0 as HighsInt);
        for k in 0..self.rank_deficiency {
            let i_row = self.row_with_no_pivot[u(k)];
            let i_col = self.col_with_no_pivot[u(k)];
            self.permute[u(i_col)] = i_row;
            if k < row_rank_deficiency {
                self.l_start.push(self.l_index.len() as HighsInt);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as HighsInt);
            }
        }
        debug_report_rank_deficiency(
            2,
            self.highs_debug_level,
            &self.log_options,
            num_row,
            &self.permute,
            &self.iwork,
            basic_index,
            self.rank_deficiency,
            &self.row_with_no_pivot,
            &self.col_with_no_pivot,
        );
        debug_report_rank_deficient_asm(
            self.highs_debug_level,
            &self.log_options,
            num_row,
            &self.mc_start,
            &self.mc_count_a,
            &self.mc_index,
            &self.mc_value,
            &self.iwork,
            self.rank_deficiency,
            &self.col_with_no_pivot,
            &self.row_with_no_pivot,
        );
    }

    /// `buildMarkSingC()`: replaces the variables without pivots by the
    /// logicals of the rows without pivots.
    pub fn build_mark_sing_c(&mut self, basic_index: &mut [HighsInt]) {
        let num_row = self.num_row;
        let num_basic = self.num_basic;
        debug_report_mark_sing_c(0, self.highs_debug_level, &self.log_options, num_row, &self.iwork, basic_index);
        self.var_with_no_pivot.resize(u(self.rank_deficiency), 0);
        for k in 0..self.rank_deficiency {
            let asm_row = self.row_with_no_pivot[u(k)];
            let asm_col = self.col_with_no_pivot[u(k)];
            self.iwork[u(asm_row)] = -(asm_col + 1);
            if asm_col < num_basic {
                self.var_with_no_pivot[u(k)] = basic_index[u(asm_col)];
                basic_index[u(asm_col)] = self.num_col + asm_row;
            } else if num_basic < num_row {
                self.var_with_no_pivot[u(k)] = -1;
            }
        }
        debug_report_mark_sing_c(1, self.highs_debug_level, &self.log_options, num_row, &self.iwork, basic_index);
    }

    /// `buildFinish()`: lookup tables, the row-wise copies of L and U, and
    /// the permutation of `basic_index` (unless refactorizing).
    pub fn build_finish(&mut self, basic_index: &mut [HighsInt]) {
        let num_row = self.num_row;
        for i in 0..num_row {
            let p = self.u_pivot_index[u(i)];
            self.u_pivot_lookup[u(p)] = i;
        }
        self.l_pivot_index = self.u_pivot_index.clone();
        self.l_pivot_lookup = self.u_pivot_lookup.clone();

        let l_count_x = self.l_index.len() as HighsInt;
        self.lr_index.resize(u(l_count_x), 0);
        self.lr_value.resize(u(l_count_x), 0.0);

        self.iwork = vec![0; u(num_row)];
        for k in 0..l_count_x {
            let r = self.l_pivot_lookup[u(self.l_index[u(k)])];
            self.iwork[u(r)] += 1;
        }
        self.lr_start = vec![0; u(num_row + 1)];
        for i in 1..=num_row {
            self.lr_start[u(i)] = self.lr_start[u(i - 1)] + self.iwork[u(i - 1)];
        }
        self.iwork = self.lr_start[..u(num_row)].to_vec();
        for i in 0..num_row {
            let index = self.l_pivot_index[u(i)];
            for k in self.l_start[u(i)]..self.l_start[u(i + 1)] {
                let i_row = self.l_pivot_lookup[u(self.l_index[u(k)])];
                let i_put = self.iwork[u(i_row)];
                self.iwork[u(i_row)] += 1;
                self.lr_index[u(i_put)] = index;
                self.lr_value[u(i_put)] = self.l_value[u(k)];
            }
        }

        // U pointer
        self.u_start.push(0);
        self.u_last_p = self.u_start[1..u(num_row + 1)].to_vec();
        self.u_start.truncate(u(num_row));

        // UR space
        let u_count_x = self.u_index.len() as HighsInt;
        let ur_stuff_size: HighsInt = if self.update_method == K_UPDATE_METHOD_FT { 5 } else { 0 };
        let ur_count_size = u_count_x + ur_stuff_size * num_row;
        self.ur_index.resize(u(ur_count_size), 0);
        self.ur_value.resize(u(ur_count_size), 0.0);

        self.ur_start = vec![0; u(num_row + 1)];
        self.ur_lastp = vec![0; u(num_row)];
        self.ur_space = vec![ur_stuff_size; u(num_row)];
        for k in 0..u_count_x {
            let r = self.u_pivot_lookup[u(self.u_index[u(k)])];
            self.ur_lastp[u(r)] += 1;
        }
        for i in 1..=num_row {
            self.ur_start[u(i)] = self.ur_start[u(i - 1)] + self.ur_lastp[u(i - 1)] + ur_stuff_size;
        }
        self.ur_start.truncate(u(num_row));

        self.ur_lastp = self.ur_start.clone();
        for i in 0..num_row {
            let index = self.u_pivot_index[u(i)];
            for k in self.u_start[u(i)]..self.u_last_p[u(i)] {
                let i_row = self.u_pivot_lookup[u(self.u_index[u(k)])];
                let i_put = self.ur_lastp[u(i_row)];
                self.ur_lastp[u(i_row)] += 1;
                self.ur_index[u(i_put)] = index;
                self.ur_value[u(i_put)] = self.u_value[u(k)];
            }
        }

        // Re-factor merit
        self.u_merit_x = f64_to_highs_int(num_row as f64 + (l_count_x + u_count_x) as f64 * 1.5);
        self.u_total_x = u_count_x;
        if self.update_method == K_UPDATE_METHOD_PF {
            self.u_merit_x = num_row + u_count_x * 4;
        }
        if self.update_method == K_UPDATE_METHOD_MPF {
            self.u_merit_x = num_row + u_count_x * 3;
        }

        // Clear update buffer
        self.pf_pivot_value.clear();
        self.pf_pivot_index.clear();
        self.pf_start.clear();
        self.pf_start.push(0);
        self.pf_index.clear();
        self.pf_value.clear();

        if !self.refactor_info_.use_ {
            let num_basic = self.num_basic;
            self.iwork = basic_index[..u(num_basic)].to_vec();
            for i in 0..num_basic {
                basic_index[u(self.permute[u(i)])] = self.iwork[u(i)];
            }
            self.build_synthetic_tick += (num_row * 80 + (l_count_x + u_count_x) * 60) as f64;
        }
    }

    /// `zeroCol(jCol, pivot_multiplier)`.
    pub fn zero_col(&mut self, j_col: HighsInt, _pivot_multiplier: f64) {
        let a_count = self.mc_count_a[u(j_col)];
        let a_start = self.mc_start[u(j_col)];
        let a_end = a_start + a_count;
        for i_el in a_start..a_end {
            let i_row = self.mc_index[u(i_el)];
            self.row_delete(j_col, i_row);
            self.rlink_del(i_row);
            self.rlink_add(i_row, self.mr_count[u(i_row)]);
        }
        self.clink_del(j_col);
        self.mc_count_a[u(j_col)] = 0;
        self.mc_count_n[u(j_col)] = 0;
    }

    /// `ftranL(rhs, expected_density, clock)`.
    pub fn ftran_l(&self, rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        let ft = FactorTimer;
        ft.start(FACTOR_FTRAN_LOWER, clock);
        if self.update_method == K_UPDATE_METHOD_APF {
            ft.start(FACTOR_FTRAN_LOWER_APF, clock);
            rhs.tight();
            rhs.pack();
            self.ftran_apf(rhs);
            ft.stop(FACTOR_FTRAN_LOWER_APF, clock);
            rhs.tight();
        }
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > K_HYPER_CANCEL || expected_density > K_HYPER_FTRAN_L;
        if sparse_solve {
            ft.start(FACTOR_FTRAN_LOWER_SPS, clock);
            let mut rhs_count: HighsInt = 0;
            for i in 0..self.num_row {
                let pivot_row = self.l_pivot_index[u(i)];
                let pivot_multiplier = rhs.array[u(pivot_row)];
                if pivot_multiplier.abs() > K_HIGHS_TINY {
                    rhs.index[u(rhs_count)] = pivot_row;
                    rhs_count += 1;
                    let entries = u(self.l_start[u(i)])..u(self.l_start[u(i + 1)]);
                    if !entries.is_empty() {
                        for (&row, &coefficient) in self.l_index[entries.clone()].iter().zip(&self.l_value[entries]) {
                            rhs.array[u(row)] -= pivot_multiplier * coefficient;
                        }
                    }
                } else {
                    rhs.array[u(pivot_row)] = 0.0;
                }
            }
            rhs.count = rhs_count;
            ft.stop(FACTOR_FTRAN_LOWER_SPS, clock);
        } else {
            ft.start(FACTOR_FTRAN_LOWER_HYPER, clock);
            solve_hyper(
                self.num_row,
                &self.l_pivot_lookup,
                &self.l_pivot_index,
                None,
                &self.l_start,
                &self.l_start,
                1,
                &self.l_index,
                &self.l_value,
                rhs,
                self.small_node_triangular_solve.then_some(false),
            );
            ft.stop(FACTOR_FTRAN_LOWER_HYPER, clock);
        }
        ft.stop(FACTOR_FTRAN_LOWER, clock);
    }

    /// `btranL(rhs, expected_density, clock)`.
    pub fn btran_l(&self, rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        let ft = FactorTimer;
        ft.start(FACTOR_BTRAN_LOWER, clock);
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > K_HYPER_CANCEL || expected_density > K_HYPER_BTRAN_L;
        if sparse_solve {
            ft.start(FACTOR_BTRAN_LOWER_SPS, clock);
            let mut rhs_count: HighsInt = 0;
            for (i, &pivot_row) in self.l_pivot_index[..u(self.num_row)].iter().enumerate().rev() {
                let pivot_multiplier = rhs.array[u(pivot_row)];
                if pivot_multiplier.abs() > K_HIGHS_TINY {
                    rhs.index[u(rhs_count)] = pivot_row;
                    rhs_count += 1;
                    rhs.array[u(pivot_row)] = pivot_multiplier;
                    let start = self.lr_start[i];
                    let end = self.lr_start[i + 1];
                    for k in start..end {
                        rhs.array[u(self.lr_index[u(k)])] -= pivot_multiplier * self.lr_value[u(k)];
                    }
                } else {
                    rhs.array[u(pivot_row)] = 0.0;
                }
            }
            rhs.count = rhs_count;
            ft.stop(FACTOR_BTRAN_LOWER_SPS, clock);
        } else {
            ft.start(FACTOR_BTRAN_LOWER_HYPER, clock);
            solve_hyper(
                self.num_row,
                &self.l_pivot_lookup,
                &self.l_pivot_index,
                None,
                &self.lr_start,
                &self.lr_start,
                1,
                &self.lr_index,
                &self.lr_value,
                rhs,
                self.small_node_triangular_solve.then_some(true),
            );
            ft.stop(FACTOR_BTRAN_LOWER_HYPER, clock);
        }
        if self.update_method == K_UPDATE_METHOD_APF {
            ft.start(FACTOR_BTRAN_LOWER_APF, clock);
            self.btran_apf(rhs);
            rhs.tight();
            rhs.pack();
            ft.stop(FACTOR_BTRAN_LOWER_APF, clock);
        }
        ft.stop(FACTOR_BTRAN_LOWER, clock);
    }

    /// `ftranU(rhs, expected_density, clock)`.
    pub fn ftran_u(&self, rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        let ft = FactorTimer;
        ft.start(FACTOR_FTRAN_UPPER, clock);
        if self.update_method == K_UPDATE_METHOD_FT {
            ft.start(FACTOR_FTRAN_UPPER_FT, clock);
            self.ftran_ft(rhs);
            rhs.tight();
            rhs.pack();
            ft.stop(FACTOR_FTRAN_UPPER_FT, clock);
        } else if self.update_method == K_UPDATE_METHOD_MPF {
            ft.start(FACTOR_FTRAN_UPPER_MPF, clock);
            self.ftran_mpf(rhs);
            rhs.tight();
            rhs.pack();
            ft.stop(FACTOR_FTRAN_UPPER_MPF, clock);
        }
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > K_HYPER_CANCEL || expected_density > K_HYPER_FTRAN_U;
        if sparse_solve {
            let use_clock = if current_density < 0.1 {
                FACTOR_FTRAN_UPPER_SPS2
            } else if current_density < 0.5 {
                FACTOR_FTRAN_UPPER_SPS1
            } else {
                FACTOR_FTRAN_UPPER_SPS0
            };
            ft.start(use_clock, clock);
            let mut rhs_synthetic_tick = 0.0;
            let mut rhs_count: HighsInt = 0;
            let u_pivot_count = self.u_pivot_index.len() as HighsInt;
            let mut i_logic = u_pivot_count - 1;
            while i_logic >= 0 {
                let pivot_row = self.u_pivot_index[u(i_logic)];
                if pivot_row != -1 {
                    let mut pivot_multiplier = rhs.array[u(pivot_row)];
                    if pivot_multiplier.abs() > K_HIGHS_TINY {
                        pivot_multiplier /= self.u_pivot_value[u(i_logic)];
                        rhs.index[u(rhs_count)] = pivot_row;
                        rhs_count += 1;
                        rhs.array[u(pivot_row)] = pivot_multiplier;
                        let start = self.u_start[u(i_logic)];
                        let end = self.u_last_p[u(i_logic)];
                        if i_logic >= self.num_row {
                            rhs_synthetic_tick += (end - start) as f64;
                        }
                        let entries = u(start)..u(end);
                        if !entries.is_empty() {
                            let indices = &self.u_index[entries.clone()];
                            let values = &self.u_value[entries];
                            for (&row, &coefficient) in indices.iter().zip(values) {
                                rhs.array[u(row)] -= pivot_multiplier * coefficient;
                            }
                        }
                    } else {
                        rhs.array[u(pivot_row)] = 0.0;
                    }
                }
                i_logic -= 1;
            }
            rhs.count = rhs_count;
            rhs.synthetic_tick += rhs_synthetic_tick * 15.0 + ((u_pivot_count - self.num_row) * 10) as f64;
            ft.stop(use_clock, clock);
        } else {
            let use_clock = if current_density < 5e-6 {
                FACTOR_FTRAN_UPPER_HYPER5
            } else if current_density < 1e-5 {
                FACTOR_FTRAN_UPPER_HYPER4
            } else if current_density < 1e-4 {
                FACTOR_FTRAN_UPPER_HYPER3
            } else if current_density < 1e-3 {
                FACTOR_FTRAN_UPPER_HYPER2
            } else if current_density < 1e-2 {
                FACTOR_FTRAN_UPPER_HYPER1
            } else {
                FACTOR_FTRAN_UPPER_HYPER0
            };
            ft.start(use_clock, clock);
            solve_hyper(
                self.num_row,
                &self.u_pivot_lookup,
                &self.u_pivot_index,
                Some(&self.u_pivot_value),
                &self.u_start,
                &self.u_last_p,
                0,
                &self.u_index,
                &self.u_value,
                rhs,
                self.small_node_triangular_solve.then_some(true),
            );
            ft.stop(use_clock, clock);
        }
        if self.update_method == K_UPDATE_METHOD_PF {
            ft.start(FACTOR_FTRAN_UPPER_PF, clock);
            self.ftran_pf(rhs);
            rhs.tight();
            rhs.pack();
            ft.stop(FACTOR_FTRAN_UPPER_PF, clock);
        }
        ft.stop(FACTOR_FTRAN_UPPER, clock);
    }

    /// `btranU(rhs, expected_density, clock)`.
    pub fn btran_u(&self, rhs: &mut HVector, expected_density: f64, clock: Option<&HighsTimerClock>) {
        let ft = FactorTimer;
        ft.start(FACTOR_BTRAN_UPPER, clock);
        if self.update_method == K_UPDATE_METHOD_PF {
            ft.start(FACTOR_BTRAN_UPPER_PF, clock);
            self.btran_pf(rhs);
            ft.stop(FACTOR_BTRAN_UPPER_PF, clock);
        }
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > K_HYPER_CANCEL || expected_density > K_HYPER_BTRAN_U;
        if sparse_solve {
            ft.start(FACTOR_BTRAN_UPPER_SPS, clock);
            let mut rhs_synthetic_tick = 0.0;
            let mut rhs_count: HighsInt = 0;
            let u_pivot_count = self.u_pivot_index.len() as HighsInt;
            for i_logic in 0..u_pivot_count {
                let pivot_row = self.u_pivot_index[u(i_logic)];
                if pivot_row == -1 {
                    continue;
                }
                let mut pivot_multiplier = rhs.array[u(pivot_row)];
                if pivot_multiplier.abs() > K_HIGHS_TINY {
                    pivot_multiplier /= self.u_pivot_value[u(i_logic)];
                    rhs.index[u(rhs_count)] = pivot_row;
                    rhs_count += 1;
                    rhs.array[u(pivot_row)] = pivot_multiplier;
                    let start = self.ur_start[u(i_logic)];
                    let end = self.ur_lastp[u(i_logic)];
                    if i_logic >= self.num_row {
                        rhs_synthetic_tick += (end - start) as f64;
                    }
                    let indices = &self.ur_index[u(start)..u(end)];
                    let values = &self.ur_value[u(start)..u(end)];
                    for (&row, &coefficient) in indices.iter().zip(values) {
                        rhs.array[u(row)] -= pivot_multiplier * coefficient;
                    }
                } else {
                    rhs.array[u(pivot_row)] = 0.0;
                }
            }
            rhs.count = rhs_count;
            rhs.synthetic_tick += rhs_synthetic_tick * 15.0 + ((u_pivot_count - self.num_row) * 10) as f64;
            ft.stop(FACTOR_BTRAN_UPPER_SPS, clock);
        } else {
            ft.start(FACTOR_BTRAN_UPPER_HYPER, clock);
            solve_hyper(
                self.num_row,
                &self.u_pivot_lookup,
                &self.u_pivot_index,
                Some(&self.u_pivot_value),
                &self.ur_start,
                &self.ur_lastp,
                0,
                &self.ur_index,
                &self.ur_value,
                rhs,
                self.small_node_triangular_solve.then_some(false),
            );
            ft.stop(FACTOR_BTRAN_UPPER_HYPER, clock);
        }
        if self.update_method == K_UPDATE_METHOD_FT {
            ft.start(FACTOR_BTRAN_UPPER_FT, clock);
            rhs.tight();
            rhs.pack();
            self.btran_ft(rhs);
            rhs.tight();
            ft.stop(FACTOR_BTRAN_UPPER_FT, clock);
        }
        if self.update_method == K_UPDATE_METHOD_MPF {
            ft.start(FACTOR_BTRAN_UPPER_MPF, clock);
            rhs.tight();
            rhs.pack();
            self.btran_mpf(rhs);
            rhs.tight();
            ft.stop(FACTOR_BTRAN_UPPER_MPF, clock);
        }
        ft.stop(FACTOR_BTRAN_UPPER, clock);
    }

    /// `ftranFT(vector)`.
    pub fn ftran_ft(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_pivot_count = self.pf_pivot_index.len() as HighsInt;
        for i in 0..pf_pivot_count {
            let i_row = self.pf_pivot_index[u(i)];
            let value0 = vector.array[u(i_row)];
            let mut value1 = value0;
            let start = self.pf_start[u(i)];
            let end = self.pf_start[u(i + 1)];
            for k in start..end {
                value1 -= vector.array[u(self.pf_index[u(k)])] * self.pf_value[u(k)];
            }
            if value0 != 0.0 || value1 != 0.0 {
                if value0 == 0.0 {
                    push_index(&mut vector.index, &mut rhs_count, i_row);
                }
                vector.array[u(i_row)] = if value1.abs() < K_HIGHS_TINY { K_HIGHS_ZERO } else { value1 };
            }
        }
        vector.count = rhs_count;
        let pf_end = self.pf_start[u(pf_pivot_count)];
        vector.synthetic_tick += (pf_pivot_count * 20 + pf_end * 5) as f64;
        if pf_end / (pf_pivot_count + 1) < 5 {
            vector.synthetic_tick += (pf_end * 5) as f64;
        }
    }

    /// `btranFT(vector)`.
    pub fn btran_ft(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_pivot_count = self.pf_pivot_index.len() as HighsInt;
        let mut rhs_synthetic_tick = 0.0;
        let mut i = pf_pivot_count - 1;
        while i >= 0 {
            let pivot_row = self.pf_pivot_index[u(i)];
            let pivot_multiplier = vector.array[u(pivot_row)];
            if pivot_multiplier != 0.0 {
                let start = self.pf_start[u(i)];
                let end = self.pf_start[u(i + 1)];
                rhs_synthetic_tick += (end - start) as f64;
                for k in start..end {
                    let i_row = self.pf_index[u(k)];
                    let value0 = vector.array[u(i_row)];
                    let value1 = value0 - pivot_multiplier * self.pf_value[u(k)];
                    if value0 == 0.0 {
                        push_index(&mut vector.index, &mut rhs_count, i_row);
                    }
                    vector.array[u(i_row)] = if value1.abs() < K_HIGHS_TINY { K_HIGHS_ZERO } else { value1 };
                }
            }
            i -= 1;
        }
        vector.synthetic_tick += rhs_synthetic_tick * 15.0 + (pf_pivot_count * 10) as f64;
        vector.count = rhs_count;
    }

    /// `ftranPF(vector)`.
    pub fn ftran_pf(&self, vector: &mut HVector) {
        let pf_pivot_count = self.pf_pivot_index.len() as HighsInt;
        let mut rhs_count = vector.count;
        for i in 0..pf_pivot_count {
            let pivot_row = self.pf_pivot_index[u(i)];
            let mut pivot_multiplier = vector.array[u(pivot_row)];
            if pivot_multiplier.abs() > K_HIGHS_TINY {
                pivot_multiplier /= self.pf_pivot_value[u(i)];
                vector.array[u(pivot_row)] = pivot_multiplier;
                for k in self.pf_start[u(i)]..self.pf_start[u(i + 1)] {
                    let index = self.pf_index[u(k)];
                    let value0 = vector.array[u(index)];
                    let value1 = value0 - pivot_multiplier * self.pf_value[u(k)];
                    if value0 == 0.0 {
                        push_index(&mut vector.index, &mut rhs_count, index);
                    }
                    vector.array[u(index)] = if value1.abs() < K_HIGHS_TINY { K_HIGHS_ZERO } else { value1 };
                }
            }
        }
        vector.count = rhs_count;
    }

    /// `btranPF(vector)`.
    pub fn btran_pf(&self, vector: &mut HVector) {
        let pf_pivot_count = self.pf_pivot_index.len() as HighsInt;
        let mut rhs_count = vector.count;
        let mut i = pf_pivot_count - 1;
        while i >= 0 {
            let pivot_row = self.pf_pivot_index[u(i)];
            let mut pivot_multiplier = vector.array[u(pivot_row)];
            for k in self.pf_start[u(i)]..self.pf_start[u(i + 1)] {
                pivot_multiplier -= self.pf_value[u(k)] * vector.array[u(self.pf_index[u(k)])];
            }
            pivot_multiplier /= self.pf_pivot_value[u(i)];
            if vector.array[u(pivot_row)] == 0.0 {
                // (PF BTRAN runs before the count is known: with -1 the
                // original writes index[-1].)
                push_index(&mut vector.index, &mut rhs_count, pivot_row);
            }
            vector.array[u(pivot_row)] = if pivot_multiplier.abs() < K_HIGHS_TINY { 1e-100 } else { pivot_multiplier };
            i -= 1;
        }
        vector.count = rhs_count;
    }

    fn solve_t(&self, x0: HighsInt, x1: HighsInt, y0: HighsInt, y1: HighsInt, pivot: f64, count: &mut HighsInt, v: &mut HVector) {
        solve_matrix_t(x0, x1, y0, y1, &self.pf_index, &self.pf_value, pivot, count, &mut v.index, &mut v.array);
    }

    /// `ftranMPF(vector)`.
    pub fn ftran_mpf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_pivot_count = self.pf_pivot_value.len() as HighsInt;
        let s = &self.pf_start;
        for i in 0..pf_pivot_count {
            let (a, b, c) = (s[u(i * 2)], s[u(i * 2 + 1)], s[u(i * 2 + 2)]);
            self.solve_t(b, c, a, b, self.pf_pivot_value[u(i)], &mut rhs_count, vector);
        }
        vector.count = rhs_count;
    }

    /// `btranMPF(vector)`.
    pub fn btran_mpf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let s = &self.pf_start;
        let mut i = self.pf_pivot_value.len() as HighsInt - 1;
        while i >= 0 {
            let (a, b, c) = (s[u(i * 2)], s[u(i * 2 + 1)], s[u(i * 2 + 2)]);
            self.solve_t(a, b, b, c, self.pf_pivot_value[u(i)], &mut rhs_count, vector);
            i -= 1;
        }
        vector.count = rhs_count;
    }

    /// `ftranAPF(vector)`.
    pub fn ftran_apf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let s = &self.pf_start;
        let mut i = self.pf_pivot_value.len() as HighsInt - 1;
        while i >= 0 {
            let (a, b, c) = (s[u(i * 2)], s[u(i * 2 + 1)], s[u(i * 2 + 2)]);
            self.solve_t(b, c, a, b, self.pf_pivot_value[u(i)], &mut rhs_count, vector);
            i -= 1;
        }
        vector.count = rhs_count;
    }

    /// `btranAPF(vector)`.
    pub fn btran_apf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let s = &self.pf_start;
        let pf_pivot_count = self.pf_pivot_value.len() as HighsInt;
        for i in 0..pf_pivot_count {
            let (a, b, c) = (s[u(i * 2)], s[u(i * 2 + 1)], s[u(i * 2 + 2)]);
            self.solve_t(a, b, b, c, self.pf_pivot_value[u(i)], &mut rhs_count, vector);
        }
        vector.count = rhs_count;
    }

    /// Moves row `i_logic` of UR to the end when it has no space left (the
    /// common block of `updateCFT` and `updateFT`).
    fn ur_make_space(&mut self, i_logic: HighsInt) {
        if self.ur_space[u(i_logic)] == 0 {
            let row_start = self.ur_start[u(i_logic)];
            let row_count = self.ur_lastp[u(i_logic)] - row_start;
            let new_start = self.ur_index.len() as HighsInt;
            let new_space = f64_to_highs_int(row_count as f64 * 1.1 + 5.0);
            self.ur_index.resize(u(new_start + new_space), 0);
            self.ur_value.resize(u(new_start + new_space), 0.0);
            let i_from = row_start;
            let i_end = row_start + row_count;
            self.ur_index.copy_within(u(i_from)..u(i_end), u(new_start));
            self.ur_value.copy_within(u(i_from)..u(i_end), u(new_start));
            self.ur_start[u(i_logic)] = new_start;
            self.ur_lastp[u(i_logic)] = new_start + row_count;
            self.ur_space[u(i_logic)] = new_space - row_count;
        }
    }

    /// `u_total_x += pf_index.size() - pf_start.back()` (unsigned in the
    /// original, then converted back).
    fn add_pf_growth_to_total(&mut self) {
        let diff = (self.pf_index.len() as u64).wrapping_sub(*self.pf_start.last().unwrap() as i64 as u64);
        self.u_total_x = (self.u_total_x as i64 as u64).wrapping_add(diff) as HighsInt;
    }

    /// `updateCFT(aq, ep, iRow)`: several Forrest-Tomlin updates at once.
    pub fn update_cft(&mut self, aq_work: &[&HVector], ep_work: &[&HVector], i_row: &[HighsInt]) {
        let num_update = aq_work.len() as HighsInt;
        let pf_np0 = self.pf_pivot_index.len() as HighsInt;
        let mut p_logic = vec![0 as HighsInt; u(num_update)];
        let mut p_value = vec![0.0; u(num_update)];
        let mut p_alpha = vec![0.0; u(num_update)];
        for cp in 0..num_update {
            let c_row = i_row[u(cp)];
            let i_logic = self.u_pivot_lookup[u(c_row)];
            p_logic[u(cp)] = i_logic;
            p_value[u(cp)] = self.u_pivot_value[u(i_logic)];
            p_alpha[u(cp)] = aq_work[u(cp)].array[u(c_row)];
        }
        let mut t_start = vec![0 as HighsInt; u(num_update + 1)];
        let mut t_pivot = vec![0.0; u(num_update)];
        t_start[0] = self.u_index.len() as HighsInt;
        let mut sorted_pp: Vec<(HighsInt, HighsInt)> = Vec::new();

        for cp in 0..num_update {
            let aq = aq_work[u(cp)];
            // 1. Expand partial FTRAN result to buffer
            self.iwork.clear();
            for i in 0..aq.pack_count {
                let index = aq.pack_index[u(i)];
                let value = aq.pack_value[u(i)];
                self.iwork.push(index);
                self.dwork[u(index)] = value;
            }
            // 2. Update partial FTRAN result by recent FT matrix
            for pp in 0..cp {
                let p_row = i_row[u(pp)];
                let mut value = self.dwork[u(p_row)];
                let pf_pp = pp + pf_np0;
                for i in self.pf_start[u(pf_pp)]..self.pf_start[u(pf_pp + 1)] {
                    value -= self.dwork[u(self.pf_index[u(i)])] * self.pf_value[u(i)];
                }
                self.iwork.push(p_row);
                self.dwork[u(p_row)] = value;
            }
            // 3. Store the partial FTRAN result to matrix U
            let ppaq = self.dwork[u(i_row[u(cp)])];
            self.dwork[u(i_row[u(cp)])] = 0.0;
            let u_start_x = t_start[u(cp)];
            for w in 0..self.iwork.len() {
                let index = self.iwork[w];
                let value = self.dwork[u(index)];
                self.dwork[u(index)] = 0.0;
                if value.abs() > K_HIGHS_TINY {
                    self.u_index.push(index);
                    self.u_value.push(value);
                }
            }
            let u_count_x = self.u_index.len() as HighsInt;
            t_start[u(cp + 1)] = u_count_x;
            t_pivot[u(cp)] = p_value[u(cp)] * p_alpha[u(cp)];

            // 4. Expand partial BTRAN result to buffer
            let ep = ep_work[u(cp)];
            self.iwork.clear();
            for i in 0..ep.pack_count {
                let index = ep.pack_index[u(i)];
                let value = ep.pack_value[u(i)];
                self.iwork.push(index);
                self.dwork[u(index)] = value;
            }
            // 5. Delete logical later rows (in logical order)
            for isort in 0..cp {
                let pp = sorted_pp[u(isort)].1;
                let p_row = i_row[u(pp)];
                let multiplier = -p_value[u(pp)] * self.dwork[u(p_row)];
                if self.dwork[u(p_row)].abs() > K_HIGHS_TINY {
                    let epp = ep_work[u(pp)];
                    for i in 0..epp.pack_count {
                        let index = epp.pack_index[u(i)];
                        let value = epp.pack_value[u(i)];
                        self.iwork.push(index);
                        self.dwork[u(index)] += value * multiplier;
                    }
                }
                self.dwork[u(p_row)] = 0.0;
            }
            // 6. Update partial BTRAN result by recent U columns
            for pp in 0..cp {
                let kpivot = i_row[u(pp)];
                let mut value = self.dwork[u(kpivot)];
                for k in t_start[u(pp)]..t_start[u(pp + 1)] {
                    value -= self.dwork[u(self.u_index[u(k)])] * self.u_value[u(k)];
                }
                value /= t_pivot[u(pp)];
                self.iwork.push(kpivot);
                self.dwork[u(kpivot)] = value;
            }
            // 6.x compute current alpha
            let mut thex = 0.0;
            for k in u_start_x..u_count_x {
                let index = self.u_index[u(k)];
                let value = self.u_value[u(k)];
                thex += self.dwork[u(index)] * value;
            }
            t_pivot[u(cp)] = ppaq + thex * p_value[u(cp)];

            // 7. Store BTRAN result to FT elimination, update logic helper
            self.dwork[u(i_row[u(cp)])] = 0.0;
            let pivot_multiplier = -p_value[u(cp)];
            for w in 0..self.iwork.len() {
                let index = self.iwork[w];
                let value = self.dwork[u(index)];
                self.dwork[u(index)] = 0.0;
                if value.abs() > K_HIGHS_TINY {
                    self.pf_index.push(index);
                    self.pf_value.push(value * pivot_multiplier);
                }
            }
            self.pf_pivot_index.push(i_row[u(cp)]);
            self.add_pf_growth_to_total();
            self.pf_start.push(self.pf_index.len() as HighsInt);

            // 8. Update the sorted ep (pairs are distinct, so any sort
            // gives pdqsort's order)
            sorted_pp.push((p_logic[u(cp)], cp));
            sorted_pp.sort_unstable();
        }

        // Now modify the U matrix
        for cp in 0..num_update {
            // 1. Delete pivotal row from U
            let c_index = i_row[u(cp)];
            let c_logic = p_logic[u(cp)];
            self.u_total_x -= self.ur_lastp[u(c_logic)] - self.ur_start[u(c_logic)];
            for k in self.ur_start[u(c_logic)]..self.ur_lastp[u(c_logic)] {
                let i_logic = self.u_pivot_lookup[u(self.ur_index[u(k)])];
                let mut i_find = self.u_start[u(i_logic)];
                self.u_last_p[u(i_logic)] -= 1;
                let i_last = self.u_last_p[u(i_logic)];
                while i_find <= i_last {
                    if self.u_index[u(i_find)] == c_index {
                        break;
                    }
                    i_find += 1;
                }
                self.u_index[u(i_find)] = self.u_index[u(i_last)];
                self.u_value[u(i_find)] = self.u_value[u(i_last)];
            }
            // 2. Delete pivotal column from UR
            self.u_total_x -= self.u_last_p[u(c_logic)] - self.u_start[u(c_logic)];
            for k in self.u_start[u(c_logic)]..self.u_last_p[u(c_logic)] {
                let i_logic = self.u_pivot_lookup[u(self.u_index[u(k)])];
                let mut i_find = self.ur_start[u(i_logic)];
                self.ur_lastp[u(i_logic)] -= 1;
                let i_last = self.ur_lastp[u(i_logic)];
                while i_find <= i_last {
                    if self.ur_index[u(i_find)] == c_index {
                        break;
                    }
                    i_find += 1;
                }
                self.ur_space[u(i_logic)] += 1;
                self.ur_index[u(i_find)] = self.ur_index[u(i_last)];
                self.ur_value[u(i_find)] = self.ur_value[u(i_last)];
            }
            // 3. Insert the (stored) partial FTRAN to the row matrix
            let u_start_x = t_start[u(cp)];
            let u_end_x = t_start[u(cp + 1)];
            self.u_total_x += u_end_x - u_start_x;
            for k in u_start_x..u_end_x {
                let i_logic = self.u_pivot_lookup[u(self.u_index[u(k)])];
                self.ur_make_space(i_logic);
                self.ur_space[u(i_logic)] -= 1;
                let i_put = self.ur_lastp[u(i_logic)];
                self.ur_lastp[u(i_logic)] += 1;
                self.ur_index[u(i_put)] = c_index;
                self.ur_value[u(i_put)] = self.u_value[u(k)];
            }
            // 4. Save pointers
            self.u_start.push(u_start_x);
            self.u_last_p.push(u_end_x);
            let s = self.ur_start[u(c_logic)];
            self.ur_start.push(s);
            self.ur_lastp.push(s);
            let sp = self.ur_space[u(c_logic)] + self.ur_lastp[u(c_logic)] - self.ur_start[u(c_logic)];
            self.ur_space.push(sp);
            self.u_pivot_lookup[u(c_index)] = self.u_pivot_index.len() as HighsInt;
            self.u_pivot_index[u(c_logic)] = -1;
            self.u_pivot_index.push(c_index);
            self.u_pivot_value.push(t_pivot[u(cp)]);
        }
    }

    /// `updateFT(aq, ep, iRow)`: one Forrest-Tomlin update.
    pub fn update_ft(&mut self, aq: &HVector, ep: &HVector, i_row: HighsInt) {
        let p_logic = self.u_pivot_lookup[u(i_row)];
        let pivot = self.u_pivot_value[u(p_logic)];
        let alpha = aq.array[u(i_row)];
        self.u_pivot_index[u(p_logic)] = -1;

        // Delete pivotal row from U
        for k in self.ur_start[u(p_logic)]..self.ur_lastp[u(p_logic)] {
            let i_logic = self.u_pivot_lookup[u(self.ur_index[u(k)])];
            let mut i_find = self.u_start[u(i_logic)];
            self.u_last_p[u(i_logic)] -= 1;
            let i_last = self.u_last_p[u(i_logic)];
            while i_find <= i_last {
                if self.u_index[u(i_find)] == i_row {
                    break;
                }
                i_find += 1;
            }
            self.u_index[u(i_find)] = self.u_index[u(i_last)];
            self.u_value[u(i_find)] = self.u_value[u(i_last)];
        }

        // Delete pivotal column from UR
        for k in self.u_start[u(p_logic)]..self.u_last_p[u(p_logic)] {
            let i_logic = self.u_pivot_lookup[u(self.u_index[u(k)])];
            let mut i_find = self.ur_start[u(i_logic)];
            self.ur_lastp[u(i_logic)] -= 1;
            let i_last = self.ur_lastp[u(i_logic)];
            while i_find <= i_last {
                if self.ur_index[u(i_find)] == i_row {
                    break;
                }
                i_find += 1;
            }
            self.ur_space[u(i_logic)] += 1;
            self.ur_index[u(i_find)] = self.ur_index[u(i_last)];
            self.ur_value[u(i_find)] = self.ur_value[u(i_last)];
        }

        // Store column to U
        self.u_start.push(self.u_index.len() as HighsInt);
        for i in 0..aq.pack_count {
            if aq.pack_index[u(i)] != i_row {
                self.u_index.push(aq.pack_index[u(i)]);
                self.u_value.push(aq.pack_value[u(i)]);
            }
        }
        self.u_last_p.push(self.u_index.len() as HighsInt);
        let u_start_x = *self.u_start.last().unwrap();
        let u_end_x = *self.u_last_p.last().unwrap();
        self.u_total_x += u_end_x - u_start_x + 1;

        // Store column as UR elements
        for k in u_start_x..u_end_x {
            let i_logic = self.u_pivot_lookup[u(self.u_index[u(k)])];
            self.ur_make_space(i_logic);
            self.ur_space[u(i_logic)] -= 1;
            let i_put = self.ur_lastp[u(i_logic)];
            self.ur_lastp[u(i_logic)] += 1;
            self.ur_index[u(i_put)] = i_row;
            self.ur_value[u(i_put)] = self.u_value[u(k)];
        }

        // Store UR pointers
        let s = self.ur_start[u(p_logic)];
        self.ur_start.push(s);
        self.ur_lastp.push(s);
        let sp = self.ur_space[u(p_logic)] + self.ur_lastp[u(p_logic)] - self.ur_start[u(p_logic)];
        self.ur_space.push(sp);

        // Update pivot count
        self.u_pivot_lookup[u(i_row)] = self.u_pivot_index.len() as HighsInt;
        self.u_pivot_index.push(i_row);
        self.u_pivot_value.push(pivot * alpha);

        // Store row_ep as R matrix
        for i in 0..ep.pack_count {
            if ep.pack_index[u(i)] != i_row {
                self.pf_index.push(ep.pack_index[u(i)]);
                self.pf_value.push(-ep.pack_value[u(i)] * pivot);
            }
        }
        self.add_pf_growth_to_total();

        // Store R matrix pivot
        self.pf_pivot_index.push(i_row);
        self.pf_start.push(self.pf_index.len() as HighsInt);

        // Update total countX
        self.u_total_x -= self.u_last_p[u(p_logic)] - self.u_start[u(p_logic)];
        self.u_total_x -= self.ur_lastp[u(p_logic)] - self.ur_start[u(p_logic)];
    }

    /// `updatePF(aq, iRow, hint)`.
    pub fn update_pf(&mut self, aq: &HVector, i_row: HighsInt, hint: &mut HighsInt) {
        let column_count = aq.pack_count;
        for i in 0..column_count {
            let index = aq.pack_index[u(i)];
            let value = aq.pack_value[u(i)];
            if index != i_row {
                self.pf_index.push(index);
                self.pf_value.push(value);
            }
        }
        self.pf_pivot_index.push(i_row);
        self.pf_pivot_value.push(aq.array[u(i_row)]);
        self.pf_start.push(self.pf_index.len() as HighsInt);
        self.u_total_x += aq.pack_count;
        if self.u_total_x > self.u_merit_x {
            *hint = 1;
        }
    }

    /// `updateMPF(aq, ep, iRow, hint)`.
    pub fn update_mpf(&mut self, aq: &HVector, ep: &HVector, i_row: HighsInt, hint: &mut HighsInt) {
        for i in 0..aq.pack_count {
            self.pf_index.push(aq.pack_index[u(i)]);
            self.pf_value.push(aq.pack_value[u(i)]);
        }
        let p_logic = self.u_pivot_lookup[u(i_row)];
        let u_start_x = self.u_start[u(p_logic)];
        // u_start[p_logic + 1] is one past the end for the last pivot
        // (buildFinish has shrunk u_start to num_row). The stale entry
        // there depends on the vector's history (setInvert copies into the
        // old buffer; a reallocation leaves uninitialised memory), so the
        // read is out of domain (H40).
        let u_end_x = match self.u_start.get(u(p_logic + 1)) {
            Some(&x) => x,
            None => {
                ub::note("HFactor::updateMPF reads u_start[num_row], past the end");
                self.u_last_p[u(p_logic)]
            }
        };
        for k in u_start_x..u_end_x {
            self.pf_index.push(self.u_index[u(k)]);
            self.pf_value.push(-self.u_value[u(k)]);
        }
        self.pf_index.push(i_row);
        self.pf_value.push(-self.u_pivot_value[u(p_logic)]);
        self.pf_start.push(self.pf_index.len() as HighsInt);

        for i in 0..ep.pack_count {
            self.pf_index.push(ep.pack_index[u(i)]);
            self.pf_value.push(ep.pack_value[u(i)]);
        }
        self.pf_start.push(self.pf_index.len() as HighsInt);

        self.pf_pivot_value.push(aq.array[u(i_row)]);

        self.u_total_x += aq.pack_count + ep.pack_count;
        if self.u_total_x > self.u_merit_x {
            *hint = 1;
        }
    }

    /// `updateAPF(aq, ep, iRow)`.
    pub fn update_apf(&mut self, aq: &HVector, ep: &HVector, i_row: HighsInt, a: FactorMatrix<'_>, basic_index: &[HighsInt]) {
        for i in 0..aq.pack_count {
            self.pf_index.push(aq.pack_index[u(i)]);
            self.pf_value.push(aq.pack_value[u(i)]);
        }
        let variable_out = basic_index[u(i_row)];
        if variable_out >= self.num_col {
            self.pf_index.push(variable_out - self.num_col);
            self.pf_value.push(-1.0);
        } else {
            for k in a.start[u(variable_out)]..a.start[u(variable_out + 1)] {
                self.pf_index.push(a.index[u(k)]);
                self.pf_value.push(-a.value[u(k)]);
            }
        }
        self.pf_start.push(self.pf_index.len() as HighsInt);

        for i in 0..ep.pack_count {
            self.pf_index.push(ep.pack_index[u(i)]);
            self.pf_value.push(ep.pack_value[u(i)]);
        }
        self.pf_start.push(self.pf_index.len() as HighsInt);

        self.pf_pivot_value.push(aq.array[u(i_row)]);
    }

    /// `getInvert()`.
    pub fn get_invert(&self) -> InvertibleRepresentation {
        InvertibleRepresentation {
            l_pivot_index: self.l_pivot_index.clone(),
            l_pivot_lookup: self.l_pivot_lookup.clone(),
            l_start: self.l_start.clone(),
            l_index: self.l_index.clone(),
            l_value: self.l_value.clone(),
            lr_start: self.lr_start.clone(),
            lr_index: self.lr_index.clone(),
            lr_value: self.lr_value.clone(),
            u_pivot_lookup: self.u_pivot_lookup.clone(),
            u_pivot_index: self.u_pivot_index.clone(),
            u_pivot_value: self.u_pivot_value.clone(),
            u_start: self.u_start.clone(),
            u_last_p: self.u_last_p.clone(),
            u_index: self.u_index.clone(),
            u_value: self.u_value.clone(),
            ur_start: self.ur_start.clone(),
            ur_lastp: self.ur_lastp.clone(),
            ur_space: self.ur_space.clone(),
            ur_index: self.ur_index.clone(),
            ur_value: self.ur_value.clone(),
            pf_start: self.pf_start.clone(),
            pf_index: self.pf_index.clone(),
            pf_value: self.pf_value.clone(),
            pf_pivot_index: self.pf_pivot_index.clone(),
            pf_pivot_value: self.pf_pivot_value.clone(),
        }
    }

    /// `setInvert(invert)`.
    pub fn set_invert(&mut self, invert: &InvertibleRepresentation) {
        self.l_pivot_index = invert.l_pivot_index.clone();
        self.l_pivot_lookup = invert.l_pivot_lookup.clone();
        self.l_start = invert.l_start.clone();
        self.l_index = invert.l_index.clone();
        self.l_value = invert.l_value.clone();
        self.lr_start = invert.lr_start.clone();
        self.lr_index = invert.lr_index.clone();
        self.lr_value = invert.lr_value.clone();
        self.u_pivot_lookup = invert.u_pivot_lookup.clone();
        self.u_pivot_index = invert.u_pivot_index.clone();
        self.u_pivot_value = invert.u_pivot_value.clone();
        self.u_start = invert.u_start.clone();
        self.u_last_p = invert.u_last_p.clone();
        self.u_index = invert.u_index.clone();
        self.u_value = invert.u_value.clone();
        self.ur_start = invert.ur_start.clone();
        self.ur_lastp = invert.ur_lastp.clone();
        self.ur_space = invert.ur_space.clone();
        self.ur_index = invert.ur_index.clone();
        self.ur_value = invert.ur_value.clone();
        self.pf_start = invert.pf_start.clone();
        self.pf_index = invert.pf_index.clone();
        self.pf_value = invert.pf_value.clone();
        self.pf_pivot_index = invert.pf_pivot_index.clone();
        self.pf_pivot_value = invert.pf_pivot_value.clone();
    }

    // HFactorRefactor.cpp

    /// `rebuild(clock)`: refactorization from `refactor_info_`.
    pub fn rebuild(&mut self, a: FactorMatrix<'_>, basic_index: &mut [HighsInt], _clock: Option<&HighsTimerClock>) -> HighsInt {
        self.lu_clear();
        let num_row = self.num_row;
        self.nwork = 0;
        self.basis_matrix_num_el = 0;
        let mut stage = num_row;
        let mut has_pivot: Vec<HighsBool> = vec![0; u(num_row)];
        self.build_synthetic_tick = self.refactor_info_.build_synthetic_tick;
        for i_k in 0..num_row {
            let i_row = self.refactor_info_.pivot_row[u(i_k)];
            let i_var = self.refactor_info_.pivot_var[u(i_k)];
            let pivot_type = self.refactor_info_.pivot_type[u(i_k)];
            if pivot_type == K_PIVOT_LOGICAL || pivot_type == K_PIVOT_UNIT {
                // (Logical: assert(iVar >= num_col). Unit: the original
                // only asserts its shape.)
                self.basis_matrix_num_el += 1;
                self.l_start.push(self.l_index.len() as HighsInt);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as HighsInt);
            } else if pivot_type == K_PIVOT_ROW_SINGLETON || pivot_type == K_PIVOT_COL_SINGLETON {
                let start = a.start[u(i_var)];
                let end = a.start[u(i_var + 1)];
                let mut pivot_k: HighsInt = -1;
                for k in start..end {
                    if a.index[u(k)] == i_row {
                        pivot_k = k;
                        break;
                    }
                }
                if pivot_k < 0 {
                    // assert(pivot_k >= 0): the original reads a_value[-1].
                    ub::note("HFactor::rebuild: the pivot row is not in the column");
                    return self.nwork + 1;
                }
                let abs_pivot = a.value[u(pivot_k)].abs();
                if abs_pivot < self.pivot_tolerance {
                    return self.nwork + 1;
                }
                if pivot_type == K_PIVOT_ROW_SINGLETON {
                    let pivot_multiplier = 1.0 / a.value[u(pivot_k)];
                    for section in 0..2 {
                        let p0 = if section == 0 { start } else { pivot_k + 1 };
                        let p1 = if section == 0 { pivot_k } else { end };
                        for k in p0..p1 {
                            let local_i_row = a.index[u(k)];
                            if has_pivot[u(local_i_row)] == 0 {
                                self.l_index.push(local_i_row);
                                self.l_value.push(a.value[u(k)] * pivot_multiplier);
                            } else {
                                self.u_index.push(local_i_row);
                                self.u_value.push(a.value[u(k)]);
                            }
                        }
                    }
                    self.l_start.push(self.l_index.len() as HighsInt);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(a.value[u(pivot_k)]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                } else {
                    for k in start..pivot_k {
                        self.u_index.push(a.index[u(k)]);
                        self.u_value.push(a.value[u(k)]);
                    }
                    for k in pivot_k + 1..end {
                        self.u_index.push(a.index[u(k)]);
                        self.u_value.push(a.value[u(k)]);
                    }
                    self.l_start.push(self.l_index.len() as HighsInt);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(a.value[u(pivot_k)]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                }
            } else {
                stage = i_k;
                break;
            }
            basic_index[u(i_row)] = i_var;
            has_pivot[u(i_row)] = 1;
        }
        if stage < num_row {
            self.l_start.resize(u(num_row + 1), 0);
            for i_k in stage..num_row {
                self.l_start[u(i_k + 1)] = self.l_start[u(i_k)];
            }
            self.l_pivot_index.resize(u(num_row), 0);
            for i_k in 0..num_row {
                self.l_pivot_index[u(i_k)] = self.refactor_info_.pivot_row[u(i_k)];
            }
            self.l_pivot_lookup.resize(u(num_row), 0);
            for i_row in 0..num_row {
                let p = self.l_pivot_index[u(i_row)];
                self.l_pivot_lookup[u(p)] = i_row;
            }
            let not_in_bump = has_pivot.clone();
            let mut expected_density = 0.0;
            let mut column = HVector::default();
            column.setup(num_row);
            for i_k in stage..num_row {
                let i_row = self.refactor_info_.pivot_row[u(i_k)];
                let i_var = self.refactor_info_.pivot_var[u(i_k)];
                column.clear();
                let start = a.start[u(i_var)];
                let end = a.start[u(i_var + 1)];
                for i_el in start..end {
                    let local_i_row = a.index[u(i_el)];
                    if not_in_bump[u(local_i_row)] != 0 {
                        self.u_index.push(local_i_row);
                        self.u_value.push(a.value[u(i_el)]);
                    } else {
                        column.index[u(column.count)] = local_i_row;
                        column.count += 1;
                        column.array[u(local_i_row)] = a.value[u(i_el)];
                    }
                }
                self.ftran_l(&mut column, expected_density, None);
                let local_density = (1.0 * column.count as f64) / num_row as f64;
                expected_density =
                    K_RUNNING_AVERAGE_MULTIPLIER * local_density + (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * expected_density;
                column.tight();
                let mut pivot_k: HighsInt = -1;
                let start = 0;
                let end = column.count;
                for k in start..end {
                    if column.index[u(k)] == i_row {
                        pivot_k = k;
                        break;
                    }
                }
                let abs_pivot = column.array[u(i_row)].abs();
                if abs_pivot < self.pivot_tolerance {
                    return num_row - i_k;
                }
                // (assert(pivot_k >= 0) is compiled out. With pivot_k == -1,
                // which a zero tolerance allows, both sections run over the
                // whole column, as in the original.)
                let pivot_multiplier = 1.0 / column.array[u(i_row)];
                for section in 0..2 {
                    let p0 = if section == 0 { start } else { pivot_k + 1 };
                    let p1 = if section == 0 { pivot_k } else { end };
                    for k in p0..p1 {
                        let local_i_row = column.index[u(k)];
                        if has_pivot[u(local_i_row)] == 0 {
                            self.l_index.push(local_i_row);
                            self.l_value.push(column.array[u(local_i_row)] * pivot_multiplier);
                        } else {
                            self.u_index.push(local_i_row);
                            self.u_value.push(column.array[u(local_i_row)]);
                        }
                    }
                }
                self.l_start[u(i_k + 1)] = self.l_index.len() as HighsInt;
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(column.array[u(i_row)]);
                self.u_start.push(self.u_index.len() as HighsInt);
                basic_index[u(i_row)] = i_var;
                has_pivot[u(i_row)] = 1;
            }
        }
        self.build_finish(basic_index);
        0
    }

    // HFactorExtend.cpp

    /// `addCols(num_new_col)`.
    pub fn add_cols(&mut self, num_new_col: HighsInt) {
        self.invalid_a_matrix_action();
        self.num_col += num_new_col;
    }

    /// `deleteNonbasicCols(num_deleted_col)`.
    pub fn delete_nonbasic_cols(&mut self, num_deleted_col: HighsInt) {
        self.invalid_a_matrix_action();
        self.num_col -= num_deleted_col;
    }

    /// `addRows(ar_matrix)`: extends the factorization with rows whose
    /// slacks are basic (`kExtendInvertWhenAddingRows` is false in HiGHS,
    /// so it is not used there).
    pub fn add_rows(&mut self, ar_matrix: &HighsSparseMatrix, basic_index: &[HighsInt]) {
        self.invalid_a_matrix_action();
        let num_row = self.num_row;
        let num_new_row = ar_matrix.num_row_;
        let new_num_row = num_row + num_new_row;
        printf(
            &hf("Adding %{H} new rows to HFactor instance: increasing dimension from %{H} to %{H} \n"),
            &[hi(num_new_row), hi(num_row), hi(new_num_row)],
        );
        let mut in_basis: Vec<HighsInt> = vec![-1; u(self.num_col)];
        for i_row in 0..num_row {
            let i_var = basic_index[u(i_row)];
            if i_var < self.num_col {
                in_basis[u(i_var)] = i_row;
            }
        }
        let mut new_lr_rows = HighsSparseMatrix::new();
        new_lr_rows.format_ = crate::lp_data::hconst::MatrixFormat::Rowwise;
        new_lr_rows.num_col_ = num_row;
        let mut expected_density = 0.0;
        let mut rhs = HVector::default();
        rhs.setup(num_row);
        for inew_row in 0..num_new_row {
            rhs.clear();
            rhs.pack_flag = true;
            for i_el in ar_matrix.start_[u(inew_row)]..ar_matrix.start_[u(inew_row + 1)] {
                let i_col = ar_matrix.index_[u(i_el)];
                let basis_index = in_basis[u(i_col)];
                if basis_index >= 0 {
                    rhs.array[u(basis_index)] = ar_matrix.value_[u(i_el)];
                    rhs.index[u(rhs.count)] = basis_index;
                    rhs.count += 1;
                }
            }
            self.btran_u(&mut rhs, expected_density, None);
            let local_density = (1.0 * rhs.count as f64) / num_row as f64;
            expected_density =
                K_RUNNING_AVERAGE_MULTIPLIER * local_density + (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * expected_density;
            rhs.tight();
            let rhs_num_nz = rhs.count;
            for ix in 0..rhs_num_nz {
                let i_col = rhs.index[u(ix)];
                new_lr_rows.index_.push(i_col);
                new_lr_rows.value_.push(rhs.array[u(i_col)]);
            }
            new_lr_rows.start_.push(new_lr_rows.index_.len() as HighsInt);
            new_lr_rows.num_row_ += 1;
            for ix in 0..rhs_num_nz {
                let i_col = rhs.index[u(ix)];
                self.lr_index.push(i_col);
                self.lr_value.push(rhs.array[u(i_col)]);
            }
            self.lr_start.push(self.lr_index.len() as HighsInt);
        }
        let new_lr_cols = new_lr_rows.get_colwise();

        self.l_pivot_index.resize(u(new_num_row), 0);
        for i_col in num_row..new_num_row {
            self.l_pivot_index[u(i_col)] = i_col;
        }
        let l_matrix_new_num_nz = self.lr_index.len() as HighsInt;
        self.l_start.resize(u(new_num_row + 1), 0);
        let mut to_el = l_matrix_new_num_nz;
        for i_col in num_row + 1..new_num_row + 1 {
            self.l_start[u(i_col)] = l_matrix_new_num_nz;
        }
        self.l_index.resize(u(l_matrix_new_num_nz), 0);
        self.l_value.resize(u(l_matrix_new_num_nz), 0.0);
        let mut i_col = num_row - 1;
        while i_col >= 0 {
            let from_el = self.l_start[u(i_col + 1)];
            self.l_start[u(i_col + 1)] = to_el;
            let mut i_el = new_lr_cols.start_[u(i_col + 1)] - 1;
            while i_el >= new_lr_cols.start_[u(i_col)] {
                to_el -= 1;
                self.l_index[u(to_el)] = num_row + new_lr_cols.index_[u(i_el)];
                self.l_value[u(to_el)] = new_lr_cols.value_[u(i_el)];
                i_el -= 1;
            }
            let mut i_el = from_el - 1;
            while i_el >= self.l_start[u(i_col)] {
                to_el -= 1;
                self.l_index[u(to_el)] = self.l_index[u(i_el)];
                self.l_value[u(to_el)] = self.l_value[u(i_el)];
                i_el -= 1;
            }
            i_col -= 1;
        }
        self.l_pivot_lookup.resize(u(new_num_row), 0);
        for i_row in num_row..new_num_row {
            let p = self.l_pivot_index[u(i_row)];
            self.l_pivot_lookup[u(p)] = i_row;
        }

        let u_count_x = self.u_index.len() as HighsInt;
        let u_pivot_lookup_offset = self.u_pivot_index.len() as HighsInt - num_row;
        for i_row in num_row..new_num_row {
            self.u_pivot_lookup.push(u_pivot_lookup_offset + i_row);
            self.u_pivot_index.push(i_row);
            self.u_pivot_value.push(1.0);
            self.u_start.push(u_count_x);
            self.u_last_p.push(u_count_x);
        }

        let ur_stuff_size: HighsInt = if self.update_method == K_UPDATE_METHOD_FT { 5 } else { 0 };
        let ur_size = self.ur_index.len() as HighsInt;
        let ur_count_size = ur_size + ur_stuff_size * num_new_row;
        self.ur_index.resize(u(ur_count_size), 0);
        self.ur_value.resize(u(ur_count_size), 0.0);

        let ur_cur_num_vec = self.ur_start.len() as HighsInt;
        let ur_new_num_vec = ur_cur_num_vec + num_new_row;
        printf("\nUpdating UR vectors %d - %d\n", &[Arg::I(ur_cur_num_vec as i32 as i64), Arg::I((ur_new_num_vec as i32 - 1) as i64)]);
        self.ur_start.resize(u(ur_new_num_vec + 1), 0);
        for i_row in ur_cur_num_vec + 1..ur_new_num_vec + 1 {
            self.ur_start[u(i_row)] = ur_size;
        }
        let mut ur_temp: Vec<HighsInt> = vec![0; u(ur_new_num_vec)];
        self.ur_space.resize(u(ur_new_num_vec), 0);
        for i_row in ur_cur_num_vec..ur_new_num_vec {
            self.ur_space[u(i_row)] = ur_stuff_size;
        }
        for k in 0..u_count_x {
            ur_temp[u(self.u_pivot_lookup[u(self.u_index[u(k)])])] += 1;
        }
        let mut i_start = ur_size;
        self.ur_start[u(ur_cur_num_vec)] = i_start;
        for i_row in ur_cur_num_vec + 1..ur_new_num_vec + 1 {
            let gap = ur_temp[u(i_row - 1)] + ur_stuff_size;
            self.ur_start[u(i_row)] = i_start + gap;
            i_start += gap;
            printf(
                "ur_start[%d] = %d; gap = %d; iStart = %d\n",
                &[
                    Arg::I(i_row as i32 as i64),
                    Arg::I(self.ur_start[u(i_row)] as i32 as i64),
                    Arg::I(gap as i32 as i64),
                    Arg::I(i_start as i32 as i64),
                ],
            );
        }
        printf("ur_count_size = %d; iStart%d\n", &[Arg::I(ur_count_size as i32 as i64), Arg::I(i_start as i32 as i64)]);
        self.ur_start.truncate(u(ur_new_num_vec));
        self.ur_lastp.resize(u(ur_new_num_vec), 0);
        for i_row in ur_cur_num_vec..ur_new_num_vec {
            self.ur_lastp[u(i_row)] = self.ur_start[u(i_row)];
        }
        self.num_row += num_new_row;
    }

    // HFactorUtils.cpp

    /// `invalidAMatrixAction()`.
    pub fn invalid_a_matrix_action(&mut self) {
        self.a_matrix_valid = false;
        self.refactor_info_.clear();
    }

    /// `reportLu(l_u_or_both, full)`. The capacities it prints are the
    /// port's, not libstdc++'s (hazard H39).
    pub fn report_lu(&self, l_u_or_both: HighsInt, full: bool) {
        if !(K_REPORT_LU_JUST_L..=K_REPORT_LU_BOTH).contains(&l_u_or_both) {
            return;
        }
        if l_u_or_both & 1 != 0 {
            printf("L", &[]);
            if full {
                printf(" - full", &[]);
            }
            printf(":\n", &[]);
            if full {
                self.report_int_vector("l_pivot_lookup", &self.l_pivot_lookup);
                self.report_int_vector("l_pivot_index", &self.l_pivot_index);
            }
            self.report_int_vector("l_start", &self.l_start);
            self.report_int_vector("l_index", &self.l_index);
            self.report_double_vector("l_value", &self.l_value);
            if full {
                self.report_int_vector("lr_start", &self.lr_start);
                self.report_int_vector("lr_index", &self.lr_index);
                self.report_double_vector("lr_value", &self.lr_value);
            }
        }
        if l_u_or_both & 2 != 0 {
            printf("U", &[]);
            if full {
                printf(" - full", &[]);
            }
            printf(":\n", &[]);
            if full {
                self.report_int_vector("u_pivot_lookup", &self.u_pivot_lookup);
            }
            self.report_int_vector("u_pivot_index", &self.u_pivot_index);
            self.report_double_vector("u_pivot_value", &self.u_pivot_value);
            self.report_int_vector("u_start", &self.u_start);
            if full {
                self.report_int_vector("u_last_p", &self.u_last_p);
            }
            self.report_int_vector("u_index", &self.u_index);
            self.report_double_vector("u_value", &self.u_value);
            if full {
                self.report_int_vector("ur_start", &self.ur_start);
                self.report_int_vector("ur_lastp", &self.ur_lastp);
                self.report_int_vector("ur_space", &self.ur_space);
                for i_row in 0..self.ur_start.len() {
                    let start = self.ur_start[i_row];
                    let end = self.ur_lastp[i_row];
                    if start >= end {
                        continue;
                    }
                    printf("UR    Row %2d: ", &[Arg::I(i_row as i32 as i64)]);
                    for i_el in start..end {
                        printf("%11d ", &[Arg::I(self.ur_index[u(i_el)] as i32 as i64)]);
                    }
                    printf("\n              ", &[]);
                    for i_el in start..end {
                        printf("%11.4g ", &[Arg::F(self.ur_value[u(i_el)])]);
                    }
                    printf("\n", &[]);
                }
            }
        }
        if l_u_or_both == 3 && full {
            self.report_double_vector("pf_pivot_value", &self.pf_pivot_value);
            self.report_int_vector("pf_pivot_index", &self.pf_pivot_index);
            self.report_int_vector("pf_start", &self.pf_start);
            self.report_int_vector("pf_index", &self.pf_index);
            self.report_double_vector("pf_value", &self.pf_value);
        }
    }

    /// `reportIntVector(name, entry)`.
    pub fn report_int_vector(&self, name: &str, entry: &[HighsInt]) {
        self.report_vector_head(name, entry.len(), entry.len());
        for (i_en, &e) in entry.iter().enumerate() {
            if i_en > 0 && i_en % 10 == 0 {
                printf("\n                                  ", &[]);
            }
            printf("%11d ", &[Arg::I(e as i32 as i64)]);
        }
        printf("\n", &[]);
    }

    /// `reportDoubleVector(name, entry)`.
    pub fn report_double_vector(&self, name: &str, entry: &[f64]) {
        self.report_vector_head(name, entry.len(), entry.len());
        for (i_en, &e) in entry.iter().enumerate() {
            if i_en > 0 && i_en % 10 == 0 {
                printf("\n                                  ", &[]);
            }
            printf("%11.4g ", &[Arg::F(e)]);
        }
        printf("\n", &[]);
    }

    fn report_vector_head(&self, name: &str, size: usize, capacity: usize) {
        printf(
            "%-12s: siz %4d; cap %4d: ",
            &[Arg::S(name.as_bytes()), Arg::I(size as i32 as i64), Arg::I(capacity as i32 as i64)],
        );
    }

    /// `reportAsm()`: the active kernel, column by column.
    pub fn report_asm(&self) {
        for count in 1..=self.num_row {
            if self.col_link_first[u(count)] < 0 {
                continue;
            }
            let mut j = self.col_link_first[u(count)];
            while j != -1 {
                let min_pivot = self.mc_min_pivot[u(j)];
                let start = self.mc_start[u(j)];
                let end = start + self.mc_count_a[u(j)];
                printf(
                    "Col %4d: count = %2d; min_pivot = %10.4g; [%4d, %4d)\n",
                    &[
                        Arg::I(j as i32 as i64),
                        Arg::I(count as i32 as i64),
                        Arg::F(min_pivot),
                        Arg::I(start as i32 as i64),
                        Arg::I(end as i32 as i64),
                    ],
                );
                for k in start..end {
                    let i = self.mc_index[u(k)];
                    let value = self.mc_value[u(k)];
                    let row_count = self.mr_count[u(i)];
                    let merit_local = 1.0 * (count - 1) as f64 * (row_count - 1) as f64;
                    let ok: &[u8] = if value.abs() >= min_pivot { b"OK" } else { b"" };
                    printf(
                        "   Row %4d; Count = %2d; Merit = %11.4g; Value = %11.4g: %s\n",
                        &[Arg::I(i as i32 as i64), Arg::I(row_count as i32 as i64), Arg::F(merit_local), Arg::F(value), Arg::S(ok)],
                    );
                }
                j = self.col_link_next[u(j)];
            }
        }
    }
}
