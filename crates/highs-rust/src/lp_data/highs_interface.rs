//! Port of `highs/lp_data/HighsInterface.cpp`: the methods of
//! `HighsProfiling` (stage 7f: the LP solver object starts and stops its
//! sub-solver clocks; `solveCall` from stage 8c) and, from stage 8b, the
//! `Highs` methods that the class without solving needs: `reportModelStats`,
//! `getRangingInterface`, `aFormatOk`, `qFormatOk`, `clearZeroHessian`,
//! `optionChangeAction`, `validLinearObjective` and
//! `hasRepeatedLinearObjectivePriorities`. Stage 8c adds what `run` reaches:
//! `basisForSolution`, `zeroIterationCounts`, `callLpKktCheck`,
//! `invertRequirementError`, `handleInfCost`, `restoreInfCost`, the user
//! scaling (`userScale`, `userUnscale`, `userScaleModel`,
//! `userScaleSolution`), `processedBoundsFindsInfeasibility`,
//! `tryPdlpCleanup` and `reportProfiling`. Stage 8d adds the model-change
//! interface (`addColsInterface` to `appendBasicRowsToBasisInterface`,
//! with the file's static `deleteBasisEntries`, `deleteBasisCols`,
//! `deleteBasisRows`). The rest of the file (the basis and analysis
//! interface, IIS and multi-objective optimisation) is stage 8e.
//!
//! Not ported yet: `HighsProfiling::initialize` with MIP profiling (its
//! clock names come from `MipTimer.h`, Phase 11).

use crate::cxx::printf::{printf, Arg};
use crate::cxx::ub;
use crate::lp_data::hconst::*;
use crate::lp_data::hstruct::{HighsProfiling, HighsProfilingRecord};
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;
use std::cell::RefCell;
use std::rc::Rc;

/// `kMipClockSubMipSolve` (`mip/MipTimer.h`): the one MIP clock that
/// `start` reports.
const K_MIP_CLOCK_SUB_MIP_SOLVE: HighsInt = 87;

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

impl HighsProfiling {
    /// `initialize(timer, sub_solver, mip)`. `multi_threaded` is set by the
    /// caller, as in the original.
    pub fn initialize(&mut self, timer_: Rc<RefCell<HighsTimer>>, sub_solver: bool, mip: bool) {
        self.timer = Some(timer_);
        self.num_profiling_clock_ = K_TO_PRESOLVE_SOLVE_POSTSOLVE as HighsInt;
        self.name = vec![Vec::new(); u(self.num_profiling_clock_)];
        self.name[K_PRESOLVE_TIME as usize] = b"Presolve".to_vec();
        self.name[K_SOLVE_TIME as usize] = b"Solve".to_vec();
        self.name[K_POSTSOLVE_TIME as usize] = b"Postsolve".to_vec();
        self.sub_solver_ = sub_solver;
        if self.sub_solver_ {
            self.num_profiling_clock_ = K_TO_SUB_SOLVER as HighsInt;
            self.name.resize(u(self.num_profiling_clock_), Vec::new());
            self.name[K_SUB_SOLVER_DU_SIMPLEX_BASIS as usize] = b"Du simplex (basis)".to_vec();
            self.name[K_SUB_SOLVER_DU_SIMPLEX_NO_BASIS as usize] = b"Du simplex (no basis)".to_vec();
            self.name[K_SUB_SOLVER_PR_SIMPLEX_BASIS as usize] = b"Pr simplex (basis)".to_vec();
            self.name[K_SUB_SOLVER_PR_SIMPLEX_NO_BASIS as usize] = b"Pr simplex (no basis)".to_vec();
            self.name[K_SUB_SOLVER_HIPO as usize] = b"HiPO".to_vec();
            self.name[K_SUB_SOLVER_IPX as usize] = b"IPX".to_vec();
            self.name[K_SUB_SOLVER_HIPO_AC as usize] = b"HiPO (AC)".to_vec();
            self.name[K_SUB_SOLVER_IPX_AC as usize] = b"IPX (AC)".to_vec();
            self.name[K_SUB_SOLVER_PDLP as usize] = b"PDLP".to_vec();
            self.name[K_SUB_SOLVER_QP_ASM as usize] = b"QP ASM".to_vec();
            self.name[K_SUB_SOLVER_MIP as usize] = b"MIP".to_vec();
            self.name[K_SUB_SOLVER_SUB_MIP as usize] = b"Sub-MIP".to_vec();
        }
        // (assert(sub_solver) for mip)
        self.mip_ = sub_solver && mip;
        if self.mip_ {
            // initialiseMipProfilingNames (MipTimer.h) is Phase 11.
            ub::not_ported("HighsProfiling::initialize with MIP profiling");
            return;
        }
        let n = u(self.num_profiling_clock_);
        let thread_record = HighsProfilingRecord { num_call: vec![0; n], run_time: vec![0.0; n], start_time: vec![1.0; n] };
        let num_thread = self.num_thread();
        self.submip = vec![0; u(num_thread)];
        self.record = vec![thread_record.clone(); u(num_thread)];
        self.submip_record = vec![thread_record; u(num_thread)];
        self.initialized = true;
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.timer = None;
        self.multi_threaded = true;
        self.model_name_.clear();
        self.sub_solver_ = false;
        self.mip_ = false;
        self.num_profiling_clock_ = -1;
        self.name.clear();
        self.submip.clear();
        self.record.clear();
        self.submip_record.clear();
        self.initialized = false;
    }

    /// `numThread()`: one thread with the serial semantics of
    /// `highs::parallel` (R11).
    pub fn num_thread(&self) -> HighsInt {
        1
    }

    /// `myThread()`: thread 0 with the serial semantics (R11).
    pub fn my_thread(&self) -> HighsInt {
        0
    }

    /// `setSubMip(submip)`.
    pub fn set_sub_mip(&mut self, submip: bool) {
        let t = u(self.my_thread());
        self.submip[t] = submip as u8;
    }

    /// `isSubMip()`.
    pub fn is_sub_mip(&self) -> bool {
        self.submip[u(self.my_thread())] != 0
    }

    /// `validClock(profiling_clock)`.
    pub fn valid_clock(&self, profiling_clock: HighsInt) -> bool {
        profiling_clock >= 0 && profiling_clock < self.num_profiling_clock_
    }

    /// `getHighsProfilingRecord(record_type)`: the MIP or sub-MIP record.
    pub fn get_highs_profiling_record(&mut self, record_type: HighsInt) -> &mut HighsProfilingRecord {
        let thread = u(self.my_thread());
        if record_type == K_SUB_MIP_RECORD as HighsInt || (record_type == K_CHOOSE_RECORD as HighsInt && self.submip[thread] != 0) {
            return &mut self.submip_record[thread];
        }
        &mut self.record[thread]
    }

    fn read_timer(&self) -> f64 {
        self.timer.as_ref().expect("HighsProfiling::timer").borrow().read(0)
    }

    /// `start(profiling_clock, restart)`.
    pub fn start(&mut self, profiling_clock: HighsInt, restart: bool) {
        if !self.valid_clock(profiling_clock) {
            return;
        }
        if self.is_sub_mip() && profiling_clock >= K_TO_SUB_SOLVER as HighsInt {
            return;
        }
        let thread = self.my_thread();
        let time_start = self.read_timer();
        if profiling_clock == K_MIP_CLOCK_SUB_MIP_SOLVE {
            let submip = if self.submip[u(thread)] != 0 { b"T" } else { b"F" };
            printf(
                "HighsProfiling::start SubMipSolve on thread %2d with submip = %s\n",
                &[Arg::I(thread as i32 as i64), Arg::S(submip)],
            );
        }
        let clock_running = self.get_highs_profiling_record(K_CHOOSE_RECORD as HighsInt).start_time[u(profiling_clock)].is_sign_negative();
        if clock_running && profiling_clock != K_SUB_SOLVER_HIPO_AC as HighsInt && profiling_clock != K_SUB_SOLVER_IPX_AC as HighsInt {
            let submip = if self.submip[u(thread)] != 0 { b"T" } else { b"F" };
            printf(
                "HighsProfiling: clock running for thread %d when starting clock %d (%s) and subMip = %s\n",
                &[
                    Arg::I(thread as i32 as i64),
                    Arg::I(profiling_clock as i32 as i64),
                    Arg::S(&self.name[u(profiling_clock)]),
                    Arg::S(submip),
                ],
            );
        }
        let thread_record = self.get_highs_profiling_record(K_CHOOSE_RECORD as HighsInt);
        thread_record.start_time[u(profiling_clock)] = -time_start;
        if restart {
            thread_record.num_call[u(profiling_clock)] -= 1;
        }
    }

    /// `stop(profiling_clock)`.
    pub fn stop(&mut self, profiling_clock: HighsInt) {
        if !self.valid_clock(profiling_clock) {
            return;
        }
        if self.is_sub_mip() && profiling_clock >= K_TO_SUB_SOLVER as HighsInt {
            return;
        }
        let thread = self.my_thread();
        let time_stop = self.read_timer();
        let time_start = self.get_highs_profiling_record(K_CHOOSE_RECORD as HighsInt).start_time[u(profiling_clock)];
        let clock_running = time_start.is_sign_negative();
        if !clock_running {
            printf(
                "HighsProfiling: clock not running for thread %d when stopping clock %d (%s) \n",
                &[Arg::I(thread as i32 as i64), Arg::I(profiling_clock as i32 as i64), Arg::S(&self.name[u(profiling_clock)])],
            );
        } else {
            let thread_record = self.get_highs_profiling_record(K_CHOOSE_RECORD as HighsInt);
            thread_record.num_call[u(profiling_clock)] += 1;
            thread_record.run_time[u(profiling_clock)] += time_stop + time_start;
        }
        self.get_highs_profiling_record(K_CHOOSE_RECORD as HighsInt).start_time[u(profiling_clock)] = time_stop;
    }

    /// `read(profiling_clock, record_type)`.
    pub fn read(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> f64 {
        if !self.valid_clock(profiling_clock) {
            return -K_HIGHS_INF;
        }
        let current_running_time = if self.running(profiling_clock, record_type) {
            let start = self.get_highs_profiling_record(record_type).start_time[u(profiling_clock)];
            start + self.read_timer()
        } else {
            0.0
        };
        self.get_highs_profiling_record(record_type).run_time[u(profiling_clock)] + current_running_time
    }

    /// `numCall(profiling_clock, record_type)`.
    pub fn num_call(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> HighsInt {
        if !self.valid_clock(profiling_clock) {
            return -K_HIGHS_I_INF;
        }
        let this_call_counts = if self.running(profiling_clock, record_type) { 1 } else { 0 };
        self.get_highs_profiling_record(record_type).num_call[u(profiling_clock)] + this_call_counts
    }

    /// `running(profiling_clock, record_type)`.
    pub fn running(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> bool {
        if !self.valid_clock(profiling_clock) {
            return false;
        }
        self.get_highs_profiling_record(record_type).start_time[u(profiling_clock)].is_sign_negative()
    }

    /// `solveCall(model, submip)`: checks that the sub-MIP flag is as
    /// expected (called by the MIP solver, Phase 11).
    pub fn solve_call(&mut self, model: &[u8], submip: bool) {
        let printing = false;
        if self.num_profiling_clock_ <= K_TO_PRESOLVE_SOLVE_POSTSOLVE as HighsInt {
            return;
        }
        let local_submip_ok = self.is_sub_mip() == submip;
        let thread = self.my_thread();
        if !local_submip_ok {
            printf(
                "Solving %3s for %4sMIP on thread %d with isSubMip() = %4sMIP\n",
                &[
                    Arg::S(model),
                    Arg::S(if submip { b"sub-" } else { b"" }),
                    Arg::I(thread as i32 as i64),
                    Arg::S(if self.is_sub_mip() { b"sub-" } else { b"" }),
                ],
            );
        }
        if (thread != 0 || submip) && printing {
            if model == b"MIP" {
                printf(
                    "Solving MIP for %4sMIP on thread %d\n",
                    &[Arg::S(if submip { b"sub-" } else { b"" }), Arg::I(thread as i32 as i64)],
                );
            } else {
                printf(
                    "Solving %3s for %4sMIP on thread %d\n",
                    &[Arg::S(model), Arg::S(if submip { b"sub-" } else { b"" }), Arg::I(thread as i32 as i64)],
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Highs methods (stage 8b)

use crate::highs::Highs;
use crate::io::highs_io::{highs_int_to_plural, highs_log_dev, highs_log_user};
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_ranging::get_ranging_data;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsLinearObjective;
use crate::cxx;
use crate::cxx::libm;
use crate::cxx::printf::format_bytes;
use crate::lp_data::highs::{LpWhich, OptionsUndo};
use crate::lp_data::highs_lp_utils::{initialise_user_scale_data, user_scale_lp, user_scale_status};
use crate::lp_data::highs_model_utils::highs_status_from_highs_model_status;
use crate::lp_data::highs_solution::{get_kkt_failures_model, lp_kkt_check, report_kkt_failures};
use crate::lp_data::hstruct::{HighsBasis, HighsUserScaleData};
use crate::model::highs_hessian_utils::user_scale_hessian;
use crate::util::highs_int::HIGHSINT_FORMAT;

// Stage 8d
use crate::lp_data::highs::read_array;
use crate::lp_data::highs_lp_utils::{
    append_cols_to_lp_vectors, append_rows_to_lp_vectors, apply_scaling_to_lp_col, apply_scaling_to_lp_row, assess_bounds,
    assess_costs, change_lp_col_bounds, change_lp_costs, change_lp_integrality, change_lp_matrix_coeff, change_lp_row_bounds,
    delete_scale, get_sub_vectors, get_sub_vectors_transpose, SubVectorsOut,
};
use crate::lp_data::highs_status::interpret_call_status;
use crate::model::highs_hessian_utils::complete_hessian;
use crate::simplex::simplex_const::{
    LpAction, K_NONBASIC_FLAG_FALSE, K_NONBASIC_FLAG_TRUE, K_NONBASIC_MOVE_DN, K_NONBASIC_MOVE_UP,
    K_NONBASIC_MOVE_ZE,
};
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::{data_size, highs_is_infinity, limits, update_out_in_index, HighsIndexCollection};

/// `deleteBasisEntries(status, deleted_basic, deleted_nonbasic,
/// index_collection, entry_dim)`: removes the statuses of the deleted
/// entries and reports whether a basic or a nonbasic one was among them.
/// (The flags are set only when the collection is not empty; the callers
/// call it only for a deletion that removed entries.)
fn delete_basis_entries(
    status: &mut Vec<HighsBasisStatus>,
    deleted_basic: &mut bool,
    deleted_nonbasic: &mut bool,
    index_collection: &HighsIndexCollection,
    entry_dim: HighsInt,
) {
    let (from_k, to_k) = limits(index_collection);
    if from_k > to_k {
        return;
    }
    let mut delete_from_entry: HighsInt = 0;
    let mut delete_to_entry: HighsInt = 0;
    let mut keep_from_entry: HighsInt = 0;
    let mut keep_to_entry: HighsInt = -1;
    let mut current_set_entry: HighsInt = 0;
    let mut new_num_entry: HighsInt = 0;
    *deleted_basic = false;
    *deleted_nonbasic = false;
    for k in from_k..=to_k {
        update_out_in_index(
            index_collection,
            &mut delete_from_entry,
            &mut delete_to_entry,
            &mut keep_from_entry,
            &mut keep_to_entry,
            &mut current_set_entry,
        );
        // Account for the initial entries being kept
        if k == from_k {
            new_num_entry = delete_from_entry;
        }
        // Identify whether a basic or a nonbasic entry has been deleted
        for entry in delete_from_entry..=delete_to_entry {
            if status[u(entry)] == HighsBasisStatus::Basic {
                *deleted_basic = true;
            } else {
                *deleted_nonbasic = true;
            }
        }
        if delete_to_entry >= entry_dim - 1 {
            break;
        }
        for entry in keep_from_entry..=keep_to_entry {
            status[u(new_num_entry)] = status[u(entry)];
            new_num_entry += 1;
        }
        if keep_to_entry >= entry_dim - 1 {
            break;
        }
    }
    status.resize(u(new_num_entry), HighsBasisStatus::Lower);
}

/// `deleteBasisCols(basis, index_collection, original_num_col)`: the basis
/// stays valid unless a basic column is deleted.
fn delete_basis_cols(basis: &mut HighsBasis, index_collection: &HighsIndexCollection, original_num_col: HighsInt) {
    let mut deleted_basic = false;
    let mut deleted_nonbasic = false;
    delete_basis_entries(&mut basis.col_status, &mut deleted_basic, &mut deleted_nonbasic, index_collection, original_num_col);
    if deleted_basic {
        basis.valid = false;
    }
}

/// `deleteBasisRows(basis, index_collection, original_num_row)`: the basis
/// stays valid unless a nonbasic row is deleted.
fn delete_basis_rows(basis: &mut HighsBasis, index_collection: &HighsIndexCollection, original_num_row: HighsInt) {
    let mut deleted_basic = false;
    let mut deleted_nonbasic = false;
    delete_basis_entries(&mut basis.row_status, &mut deleted_basic, &mut deleted_nonbasic, index_collection, original_num_row);
    if deleted_nonbasic {
        basis.valid = false;
    }
}

/// `highsVarTypeUserDataNotNull` / `doubleUserDataNotNull(log_options,
/// user_data, name)`: logs and returns true for a null array.
pub(crate) fn user_data_is_null(log_options: &crate::io::highs_io::HighsLogOptions, is_null: bool, name: &str) -> bool {
    let mut null_data = false;
    if is_null {
        highs_log_user(log_options, HighsLogType::Error, "User-supplied %s are NULL\n", &[Arg::S(name.as_bytes())]);
        null_data = true;
    }
    null_data
}

/// The caller's output arrays of `getCols`/`getRows` (`None` is a null
/// pointer).
pub struct GetOut<'a> {
    pub cost: Option<&'a mut [f64]>,
    pub lower: Option<&'a mut [f64]>,
    pub upper: Option<&'a mut [f64]>,
    pub start: Option<&'a mut [HighsInt]>,
    pub index: Option<&'a mut [HighsInt]>,
    pub value: Option<&'a mut [f64]>,
}

/// An output array of `n` entries the original writes through a pointer:
/// the caller's slice if it holds them; otherwise (the original writes past
/// its end) a buffer of `n`, noted with `what`, whose first entries are
/// copied back by `finish_out`.
enum OutBuf<'a, T> {
    None,
    Caller(&'a mut [T]),
    Short(&'a mut [T], Vec<T>),
}

impl<'a, T: Copy + Default> OutBuf<'a, T> {
    fn new(v: Option<&'a mut [T]>, n: usize, what: &'static str) -> Self {
        match v {
            None => OutBuf::None,
            Some(s) if s.len() >= n => OutBuf::Caller(&mut s[..n]),
            Some(s) => {
                ub::note(what);
                OutBuf::Short(s, vec![T::default(); n])
            }
        }
    }
    fn slice(&mut self) -> Option<&mut [T]> {
        match self {
            OutBuf::None => None,
            OutBuf::Caller(s) => Some(&mut s[..]),
            OutBuf::Short(_, b) => Some(&mut b[..]),
        }
    }
    fn finish(self) {
        if let OutBuf::Short(s, b) = self {
            let n = s.len();
            s.copy_from_slice(&b[..n]);
        }
    }
}

/// `getSubVectors` (or its transpose) into the caller's arrays: a dry run
/// without outputs finds how many entries each array receives, so that a
/// caller's array that is too short is noted rather than overrun.
#[allow(clippy::too_many_arguments)]
fn get_sub_vectors_into(
    transpose: bool,
    index_collection: &HighsIndexCollection,
    data_dim: HighsInt,
    data0: Option<&[f64]>,
    data1: Option<&[f64]>,
    data2: Option<&[f64]>,
    matrix: &HighsSparseMatrix,
    num_sub_vector: &mut HighsInt,
    out: GetOut<'_>,
    sub_matrix_num_nz: &mut HighsInt,
) {
    let call = |o: &mut SubVectorsOut, n: &mut HighsInt, nz: &mut HighsInt| {
        if transpose {
            get_sub_vectors_transpose(index_collection, data_dim, data0, data1, data2, matrix, n, o, nz);
        } else {
            get_sub_vectors(index_collection, data_dim, data0, data1, data2, matrix, n, o, nz);
        }
    };
    let (mut n, mut nz) = (0, 0);
    call(&mut SubVectorsOut::default(), &mut n, &mut nz);
    let n = u(n.max(0));
    // The transpose writes indices and values only with the starts
    let nz = if transpose && out.start.is_none() { 0 } else { u(nz.max(0)) };
    let what = "getCols/getRows write past the end of an output array";
    let mut b0 = OutBuf::new(out.cost, n, what);
    let mut b1 = OutBuf::new(out.lower, n, what);
    let mut b2 = OutBuf::new(out.upper, n, what);
    let mut bs = OutBuf::new(out.start, n, what);
    let mut bi = OutBuf::new(out.index, nz, what);
    let mut bv = OutBuf::new(out.value, nz, what);
    {
        let mut o = SubVectorsOut {
            data0: b0.slice(),
            data1: b1.slice(),
            data2: b2.slice(),
            matrix_start: bs.slice(),
            matrix_index: bi.slice(),
            matrix_value: bv.slice(),
        };
        call(&mut o, num_sub_vector, sub_matrix_num_nz);
    }
    b0.finish();
    b1.finish();
    b2.finish();
    bs.finish();
    bi.finish();
    bv.finish();
}

/// The nonbasic status and move of a column (`col_sign` 1) or row
/// (`col_sign` -1: the moves of a row's logical are reversed) from its
/// bounds, keeping a definitive status of a boxed one, as
/// `setNonbasicStatusInterface` sets them.
fn nonbasic_status_and_move(lower: f64, upper: f64, status_in: HighsBasisStatus, is_col: bool) -> (HighsBasisStatus, i8) {
    let (up, dn) = if is_col { (K_NONBASIC_MOVE_UP, K_NONBASIC_MOVE_DN) } else { (K_NONBASIC_MOVE_DN, K_NONBASIC_MOVE_UP) };
    let mut status = status_in;
    let mv;
    if lower == upper {
        if status == HighsBasisStatus::Nonbasic {
            status = HighsBasisStatus::Lower;
        }
        mv = K_NONBASIC_MOVE_ZE;
    } else if !highs_is_infinity(-lower) {
        // Finite lower bound so boxed or lower
        if !highs_is_infinity(upper) {
            // Finite upper bound so boxed
            if status == HighsBasisStatus::Nonbasic {
                // No definitive status, so set to bound nearer to zero
                if lower.abs() < upper.abs() {
                    status = HighsBasisStatus::Lower;
                    mv = up;
                } else {
                    status = HighsBasisStatus::Upper;
                    mv = dn;
                }
            } else if status == HighsBasisStatus::Lower {
                mv = up;
            } else {
                mv = dn;
            }
        } else {
            // Lower (since upper bound is infinite)
            status = HighsBasisStatus::Lower;
            mv = up;
        }
    } else if !highs_is_infinity(upper) {
        // Upper
        status = HighsBasisStatus::Upper;
        mv = dn;
    } else {
        // FREE
        status = HighsBasisStatus::Zero;
        mv = K_NONBASIC_MOVE_ZE;
    }
    (status, mv)
}

impl Highs {
    /// `reportModelStats()` (private in the original; called by `run`, so
    /// gated from stage 8c on).
    #[allow(dead_code)]
    pub(crate) fn report_model_stats(&self) {
        let lp = &self.model_.lp_;
        let hessian = &self.model_.hessian_;
        let o = self.options_.borrow();
        let log_options = &o.log_options;
        if !log_options.output_flag() {
            return;
        }
        let mut num_integer: HighsInt = 0;
        let mut num_binary: HighsInt = 0;
        let mut num_semi_continuous: HighsInt = 0;
        let mut num_semi_integer: HighsInt = 0;
        for (i_col, &t) in lp.integrality_.iter().enumerate() {
            match t {
                HighsVarType::Integer => {
                    num_integer += 1;
                    if lp.col_lower_[i_col] == 0.0 && lp.col_upper_[i_col] == 1.0 {
                        num_binary += 1;
                    }
                }
                HighsVarType::SemiContinuous => num_semi_continuous += 1,
                HighsVarType::SemiInteger => num_semi_integer += 1,
                _ => {}
            }
        }
        let non_continuous = num_integer + num_semi_continuous + num_semi_integer != 0;
        let problem_type = if self.model_.is_qp() {
            if non_continuous {
                "MIQP"
            } else {
                "QP"
            }
        } else if non_continuous {
            "MIP"
        } else {
            "LP"
        };
        let a_num_nz = lp.a_matrix_.num_nz();
        let q_num_nz = if hessian.dim_ > 0 { hessian.num_nz() } else { 0 };
        let hf = |f: &str| f.replace("{H}", HIGHSINT_FORMAT);
        let hi = |v: HighsInt| Arg::I(v as i64);
        if log_options.log_dev_level() != 0 {
            let info = HighsLogType::Info;
            highs_log_dev(log_options, info, "%-4s      : %s\n", &[Arg::S(problem_type.as_bytes()), Arg::S(&lp.model_name_)]);
            highs_log_dev(log_options, info, &hf("Rows      : %{H}\n"), &[hi(lp.num_row_)]);
            highs_log_dev(log_options, info, &hf("Cols      : %{H}\n"), &[hi(lp.num_col_)]);
            if q_num_nz != 0 {
                highs_log_dev(log_options, info, &hf("Matrix Nz : %{H}\n"), &[hi(a_num_nz)]);
                highs_log_dev(log_options, info, &hf("Hessian Nz: %{H}\n"), &[hi(q_num_nz)]);
            } else {
                highs_log_dev(log_options, info, &hf("Nonzeros  : %{H}\n"), &[hi(a_num_nz)]);
            }
            if num_integer != 0 {
                highs_log_dev(log_options, info, &hf("Integer   : %{H} (%{H} binary)\n"), &[hi(num_integer), hi(num_binary)]);
            }
            if num_semi_continuous != 0 {
                highs_log_dev(log_options, info, &hf("SemiConts : %{H}\n"), &[hi(num_semi_continuous)]);
            }
            if num_semi_integer != 0 {
                highs_log_dev(log_options, info, &hf("SemiInt   : %{H}\n"), &[hi(num_semi_integer)]);
            }
        } else {
            // A std::stringstream: integers in decimal, names as bytes.
            let mut stats_line: Vec<u8> = problem_type.as_bytes().to_vec();
            if !lp.model_name_.is_empty() {
                stats_line.push(b' ');
                stats_line.extend_from_slice(&lp.model_name_);
            }
            let mut put = |v: &str| stats_line.extend_from_slice(v.as_bytes());
            put(&format!(
                " has {} row{}; {} col{}",
                lp.num_row_,
                highs_int_to_plural(lp.num_row_, false),
                lp.num_col_,
                highs_int_to_plural(lp.num_col_, false)
            ));
            if q_num_nz != 0 {
                put(&format!("; {} matrix nonzero{}", a_num_nz, highs_int_to_plural(a_num_nz, false)));
                put(&format!("; {} Hessian nonzero{}", q_num_nz, highs_int_to_plural(q_num_nz, false)));
            } else {
                put(&format!("; {} nonzero{}", a_num_nz, highs_int_to_plural(a_num_nz, false)));
            }
            if hessian.is_oracle() {
                put("; Hessian as oracle");
            }
            if num_integer != 0 {
                put(&format!("; {} integer variable{} ({} binary)", num_integer, highs_int_to_plural(num_integer, false), num_binary));
            }
            if num_semi_continuous != 0 {
                put(&format!(
                    "; {} semi-continuous variable{}",
                    num_semi_continuous,
                    highs_int_to_plural(num_semi_continuous, false)
                ));
            }
            if num_semi_integer != 0 {
                put(&format!("; {} semi-integer variable{}", num_semi_integer, highs_int_to_plural(num_semi_integer, false)));
            }
            highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&stats_line)]);
        }
    }

    /// `basisForSolution()`: a basis from a valid primal solution, set
    /// with `setBasis` (not a MIP unless solving the relaxation, and a
    /// valid solution: asserted).
    pub(crate) fn basis_for_solution(&mut self) -> HighsStatus {
        self.invalidate_basis();
        let mut num_basic: HighsInt = 0;
        let mut basis = HighsBasis::default();
        {
            let lp = &self.model_.lp_;
            let o = self.options_.borrow();
            let tol = o.primal_feasibility_tolerance;
            for i_col in 0..lp.num_col_ as usize {
                if (lp.col_lower_[i_col] - self.solution_.col_value[i_col]).abs() <= tol {
                    basis.col_status.push(HighsBasisStatus::Lower);
                } else if (lp.col_upper_[i_col] - self.solution_.col_value[i_col]).abs() <= tol {
                    basis.col_status.push(HighsBasisStatus::Upper);
                } else {
                    num_basic += 1;
                    basis.col_status.push(HighsBasisStatus::Basic);
                }
            }
            let num_basic_col = num_basic;
            for i_row in 0..lp.num_row_ as usize {
                if (lp.row_lower_[i_row] - self.solution_.row_value[i_row]).abs() <= tol {
                    basis.row_status.push(HighsBasisStatus::Lower);
                } else if (lp.row_upper_[i_row] - self.solution_.row_value[i_row]).abs() <= tol {
                    basis.row_status.push(HighsBasisStatus::Upper);
                } else {
                    num_basic += 1;
                    basis.row_status.push(HighsBasisStatus::Basic);
                }
            }
            let num_basic_row = num_basic - num_basic_col;
            highs_log_dev(
                &o.log_options,
                HighsLogType::Info,
                "LP has %d rows and solution yields %d possible basic variables (%d / %d; %d / %d)\n",
                &[
                    Arg::I(lp.num_row_ as i32 as i64),
                    Arg::I(num_basic as i32 as i64),
                    Arg::I(num_basic_col as i32 as i64),
                    Arg::I(lp.num_col_ as i32 as i64),
                    Arg::I(num_basic_row as i32 as i64),
                    Arg::I(lp.num_row_ as i32 as i64),
                ],
            );
        }
        self.set_basis(&basis, b"")
    }

    // ------------------------------------------------------------------
    // Stage 8d: the model-change interface

    /// `addColsInterface(ext_num_new_col, ext_col_cost, ext_col_lower,
    /// ext_col_upper, ext_num_new_nz, ext_a_start, ext_a_index,
    /// ext_a_value)`. The arrays are read where the original copies them;
    /// entries past the end of a slice (undefined there) are zero and
    /// noted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_cols_interface(
        &mut self,
        ext_num_new_col: HighsInt,
        ext_col_cost: Option<&[f64]>,
        ext_col_lower: Option<&[f64]>,
        ext_col_upper: Option<&[f64]>,
        ext_num_new_nz: HighsInt,
        ext_a_start: Option<&[HighsInt]>,
        ext_a_index: Option<&[HighsInt]>,
        ext_a_value: Option<&[f64]>,
    ) -> HighsStatus {
        let mut return_status = HighsStatus::Ok;
        let opt_rc = self.options_.clone();
        if ext_num_new_col < 0 {
            return HighsStatus::Error;
        }
        if ext_num_new_nz < 0 {
            return HighsStatus::Error;
        }
        if ext_num_new_col == 0 {
            return HighsStatus::Ok;
        }
        // Check that if nonzeros are to be added then the model has a
        // positive number of rows
        if self.model_.lp_.num_row_ <= 0 && ext_num_new_nz > 0 {
            return HighsStatus::Error;
        }
        let lp_num_col = self.model_.lp_.num_col_;
        // Record the new number of columns
        let new_num_col = lp_num_col + ext_num_new_col;
        let index_collection = HighsIndexCollection {
            dimension_: ext_num_new_col,
            is_interval_: true,
            from_: 0,
            to_: ext_num_new_col - 1,
            ..HighsIndexCollection::default()
        };
        let n = u(ext_num_new_col);
        // Take a copy of the cost and bounds that can be normalised
        let mut local_col_cost = read_array(ext_col_cost, n, "addCols reads past the end of the costs");
        let mut local_col_lower = read_array(ext_col_lower, n, "addCols reads past the end of the lower bounds");
        let mut local_col_upper = read_array(ext_col_upper, n, "addCols reads past the end of the upper bounds");
        let mut local_has_infinite_cost = false;
        let o = opt_rc.borrow();
        return_status = interpret_call_status(
            &o.log_options,
            assess_costs(&o, lp_num_col, &index_collection, &mut local_col_cost, &mut local_has_infinite_cost, o.infinite_cost),
            return_status,
            "assessCosts",
        );
        if return_status == HighsStatus::Error {
            return return_status;
        }
        // Assess the column bounds
        return_status = interpret_call_status(
            &o.log_options,
            assess_bounds(
                &o,
                b"Col",
                lp_num_col,
                &index_collection,
                &mut local_col_lower,
                &mut local_col_upper,
                o.infinite_bound,
                None,
                None,
            ),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::Error {
            return return_status;
        }
        // Form a column-wise HighsSparseMatrix of the new matrix columns
        let mut local_a_matrix = HighsSparseMatrix::new();
        local_a_matrix.name_ = b"local_a_matrix".to_vec();
        local_a_matrix.num_col_ = ext_num_new_col;
        local_a_matrix.num_row_ = self.model_.lp_.num_row_;
        local_a_matrix.format_ = MatrixFormat::Colwise;
        if ext_num_new_nz != 0 {
            let nnz = u(ext_num_new_nz);
            local_a_matrix.start_ = read_array(ext_a_start, n, "addCols reads past the end of the starts");
            local_a_matrix.start_.resize(n + 1, 0);
            local_a_matrix.start_[n] = ext_num_new_nz;
            local_a_matrix.index_ = read_array(ext_a_index, nnz, "addCols reads past the end of the indices");
            local_a_matrix.value_ = read_array(ext_a_value, nnz, "addCols reads past the end of the values");
            let sum_duplicates = false;
            // Assess the matrix rows
            return_status = interpret_call_status(
                &o.log_options,
                local_a_matrix.assess(&o.log_options, o.small_matrix_value, o.large_matrix_value, sum_duplicates, None, None),
                return_status,
                "local_a_matrix.assess",
            );
            if return_status == HighsStatus::Error {
                return return_status;
            }
        } else {
            // No nonzeros: complete the set-up of an empty column-wise matrix
            local_a_matrix.start_ = vec![0; n + 1];
        }
        // Now that data for new columns has been assessed and no errors can
        // occur, append the columns to the LP vectors and matrix
        let lp = &mut self.model_.lp_;
        append_cols_to_lp_vectors(lp, ext_num_new_col, &local_col_cost, &local_col_lower, &local_col_upper);
        lp.a_matrix_.add_cols(&local_a_matrix, None);
        if lp.scale_.has_scaling {
            let scale = &mut lp.scale_;
            // Extend the column scaling factors
            scale.col.resize(u(new_num_col), 0.0);
            for i_col in 0..ext_num_new_col {
                scale.col[u(lp_num_col + i_col)] = 1.0;
            }
            scale.num_col = new_num_col;
            // Apply the existing row scaling to the new columns
            local_a_matrix.apply_row_scale(scale);
            // Consider applying column scaling to the new columns
            local_a_matrix.consider_col_scaling(o.allowed_matrix_scale_factor, &mut scale.col[u(lp_num_col)..]);
        }
        drop(o);
        // Update the basis corresponding to new nonbasic columns
        if self.basis_.useful {
            self.append_nonbasic_cols_to_basis_interface(ext_num_new_col);
        }
        let lp = &mut self.model_.lp_;
        // Possibly add blank column names
        lp.add_col_names(b"", ext_num_new_col);
        // Increase the number of columns in the LP
        lp.num_col_ += ext_num_new_col;
        // Interpret possible introduction of infinite costs
        lp.has_infinite_cost_ = lp.has_infinite_cost_ || local_has_infinite_cost;
        // Deduce the consequences of adding new columns
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.add_cols(&self.model_.lp_, &local_a_matrix);
        // Extend any Hessian with zeros on the diagonal
        if self.model_.hessian_.dim_ != 0 {
            complete_hessian(self.model_.lp_.num_col_, &mut self.model_.hessian_);
        }
        return_status
    }

    /// `addRowsInterface(ext_num_new_row, ext_row_lower, ext_row_upper,
    /// ext_num_new_nz, ext_ar_start, ext_ar_index, ext_ar_value)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_rows_interface(
        &mut self,
        ext_num_new_row: HighsInt,
        ext_row_lower: Option<&[f64]>,
        ext_row_upper: Option<&[f64]>,
        ext_num_new_nz: HighsInt,
        ext_ar_start: Option<&[HighsInt]>,
        ext_ar_index: Option<&[HighsInt]>,
        ext_ar_value: Option<&[f64]>,
    ) -> HighsStatus {
        // addRows is fundamentally different from addCols, since the new
        // matrix data are held row-wise, so we have to insert data into the
        // column-wise matrix of the LP.
        if K_EXTEND_INVERT_WHEN_ADDING_ROWS && self.ekk_instance_.status_.has_nla {
            self.ekk_instance_
                .debug_nla_check_invert("Start of Highs::addRowsInterface", K_HIGHS_DEBUG_LEVEL_EXPENSIVE as HighsInt + 1);
        }
        let mut return_status = HighsStatus::Ok;
        let opt_rc = self.options_.clone();
        if ext_num_new_row < 0 {
            return HighsStatus::Error;
        }
        if ext_num_new_nz < 0 {
            return HighsStatus::Error;
        }
        if ext_num_new_row == 0 {
            return HighsStatus::Ok;
        }
        // Check that if nonzeros are to be added then the model has a
        // positive number of columns
        if self.model_.lp_.num_col_ <= 0 && ext_num_new_nz > 0 {
            return HighsStatus::Error;
        }
        let lp_num_row = self.model_.lp_.num_row_;
        // Record the new number of rows
        let new_num_row = lp_num_row + ext_num_new_row;
        let index_collection = HighsIndexCollection {
            dimension_: ext_num_new_row,
            is_interval_: true,
            from_: 0,
            to_: ext_num_new_row - 1,
            ..HighsIndexCollection::default()
        };
        let n = u(ext_num_new_row);
        // Take a copy of the bounds that can be normalised
        let mut local_row_lower = read_array(ext_row_lower, n, "addRows reads past the end of the lower bounds");
        let mut local_row_upper = read_array(ext_row_upper, n, "addRows reads past the end of the upper bounds");
        let o = opt_rc.borrow();
        return_status = interpret_call_status(
            &o.log_options,
            assess_bounds(
                &o,
                b"Row",
                lp_num_row,
                &index_collection,
                &mut local_row_lower,
                &mut local_row_upper,
                o.infinite_bound,
                None,
                None,
            ),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::Error {
            return return_status;
        }
        // Form a row-wise HighsSparseMatrix of the new matrix rows
        let mut local_ar_matrix = HighsSparseMatrix::new();
        local_ar_matrix.name_ = b"local_ar_matrix".to_vec();
        local_ar_matrix.num_col_ = self.model_.lp_.num_col_;
        local_ar_matrix.num_row_ = ext_num_new_row;
        local_ar_matrix.format_ = MatrixFormat::Rowwise;
        if ext_num_new_nz != 0 {
            let nnz = u(ext_num_new_nz);
            local_ar_matrix.start_ = read_array(ext_ar_start, n, "addRows reads past the end of the starts");
            local_ar_matrix.start_.resize(n + 1, 0);
            local_ar_matrix.start_[n] = ext_num_new_nz;
            local_ar_matrix.index_ = read_array(ext_ar_index, nnz, "addRows reads past the end of the indices");
            local_ar_matrix.value_ = read_array(ext_ar_value, nnz, "addRows reads past the end of the values");
            // Assess the matrix columns
            let sum_duplicates = false;
            return_status = interpret_call_status(
                &o.log_options,
                local_ar_matrix.assess(&o.log_options, o.small_matrix_value, o.large_matrix_value, sum_duplicates, None, None),
                return_status,
                "local_ar_matrix.assess",
            );
            if return_status == HighsStatus::Error {
                return return_status;
            }
        } else {
            // No nonzeros: complete the set-up of an empty row-wise matrix
            local_ar_matrix.start_ = vec![0; n + 1];
        }
        // Now that data for new rows has been assessed and no errors can
        // occur, append the rows to the LP vectors and matrix
        let lp = &mut self.model_.lp_;
        append_rows_to_lp_vectors(lp, ext_num_new_row, &local_row_lower, &local_row_upper);
        lp.a_matrix_.add_rows(&local_ar_matrix, None);
        if lp.scale_.has_scaling {
            let scale = &mut lp.scale_;
            // Extend the row scaling factors
            scale.row.resize(u(new_num_row), 0.0);
            for i_row in 0..ext_num_new_row {
                scale.row[u(lp_num_row + i_row)] = 1.0;
            }
            scale.num_row = new_num_row;
            // Apply the existing column scaling to the new rows
            local_ar_matrix.apply_col_scale(scale);
            // Consider applying row scaling to the new rows
            local_ar_matrix.consider_row_scaling(o.allowed_matrix_scale_factor, &mut scale.row[u(lp_num_row)..]);
        }
        drop(o);
        // Update the basis corresponding to new basic rows
        if self.basis_.useful {
            self.append_basic_rows_to_basis_interface(ext_num_new_row);
        }
        let lp = &mut self.model_.lp_;
        // Possibly add blank row names
        lp.add_row_names(b"", ext_num_new_row);
        // Increase the number of rows in the LP
        lp.num_row_ += ext_num_new_row;
        // Deduce the consequences of adding new rows
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.add_rows(&self.model_.lp_, &local_ar_matrix);
        return_status
    }

    /// `deleteColsInterface(index_collection)`: a mask is overwritten with
    /// the new indices of the kept columns (-1 for deleted ones) when
    /// columns were deleted.
    pub(crate) fn delete_cols_interface(&mut self, index_collection: &mut HighsIndexCollection) {
        let lp = &mut self.model_.lp_;
        lp.ensure_colwise();
        // Keep a copy of the original number of columns to check whether
        // any columns have been removed, and if there is mask to be updated
        let original_num_col = lp.num_col_;
        lp.delete_cols(index_collection);
        self.model_.hessian_.delete_cols(index_collection);
        // Bail out if no columns were actually deleted
        if self.model_.lp_.num_col_ == original_num_col {
            return;
        }
        // Nontrivial deletion so reset the model_status and update any
        // Highs basis
        self.model_status_ = HighsModelStatus::Notset;
        if self.basis_.useful {
            // Have a full set of column basis status values, so maintain
            // them, and only invalidate the basis if a basic column has been
            // deleted
            delete_basis_cols(&mut self.basis_, index_collection, original_num_col);
        }
        let lp = &mut self.model_.lp_;
        if lp.scale_.has_scaling {
            delete_scale(&mut lp.scale_.col, index_collection);
            lp.scale_.col.resize(u(lp.num_col_), 0.0);
            lp.scale_.num_col = lp.num_col_;
        }
        // Deduce the consequences of deleting columns
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.delete_cols();
        if index_collection.is_mask_ {
            // Set the mask values to indicate the new index value of the
            // remaining columns
            let mut new_col: HighsInt = 0;
            for col in 0..u(original_num_col) {
                if index_collection.mask_[col] == 0 {
                    index_collection.mask_[col] = new_col;
                    new_col += 1;
                } else {
                    index_collection.mask_[col] = -1;
                }
            }
        }
        self.model_.lp_.col_hash_.name2index.clear();
    }

    /// `deleteRowsInterface(index_collection)`.
    pub(crate) fn delete_rows_interface(&mut self, index_collection: &mut HighsIndexCollection) {
        let lp = &mut self.model_.lp_;
        lp.ensure_colwise();
        // Keep a copy of the original number of rows to check whether any
        // rows have been removed, and if there is mask to be updated
        let original_num_row = lp.num_row_;
        lp.delete_rows(index_collection);
        // Bail out if no rows were actually deleted
        if lp.num_row_ == original_num_row {
            return;
        }
        // Nontrivial deletion so reset the model_status and update any
        // Highs basis
        self.model_status_ = HighsModelStatus::Notset;
        if self.basis_.useful {
            // Have a full set of row basis status values, so maintain them,
            // and only invalidate the basis if a nonbasic row has been
            // deleted
            delete_basis_rows(&mut self.basis_, index_collection, original_num_row);
        }
        let lp = &mut self.model_.lp_;
        if lp.scale_.has_scaling {
            delete_scale(&mut lp.scale_.row, index_collection);
            lp.scale_.row.resize(u(lp.num_row_), 0.0);
            lp.scale_.num_row = lp.num_row_;
        }
        // Deduce the consequences of deleting rows
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.delete_rows();
        if index_collection.is_mask_ {
            let mut new_row: HighsInt = 0;
            for row in 0..u(original_num_row) {
                if index_collection.mask_[row] == 0 {
                    index_collection.mask_[row] = new_row;
                    new_row += 1;
                } else {
                    index_collection.mask_[row] = -1;
                }
            }
        }
        self.model_.lp_.row_hash_.name2index.clear();
    }

    /// `getColsInterface(index_collection, num_col, cost, lower, upper,
    /// num_nz, start, index, value)`.
    pub(crate) fn get_cols_interface(
        &self,
        index_collection: &HighsIndexCollection,
        num_col: &mut HighsInt,
        out: GetOut<'_>,
        num_nz: &mut HighsInt,
    ) {
        let lp = &self.model_.lp_;
        let transpose = !lp.a_matrix_.is_colwise();
        get_sub_vectors_into(
            transpose,
            index_collection,
            lp.num_col_,
            Some(&lp.col_cost_),
            Some(&lp.col_lower_),
            Some(&lp.col_upper_),
            &lp.a_matrix_,
            num_col,
            out,
            num_nz,
        );
    }

    /// `getRowsInterface(index_collection, num_row, lower, upper, num_nz,
    /// start, index, value)` (`out.cost` is not used).
    pub(crate) fn get_rows_interface(
        &self,
        index_collection: &HighsIndexCollection,
        num_row: &mut HighsInt,
        out: GetOut<'_>,
        num_nz: &mut HighsInt,
    ) {
        let lp = &self.model_.lp_;
        let transpose = lp.a_matrix_.is_colwise();
        // getRows has no cost output
        let out = GetOut { cost: None, ..out };
        get_sub_vectors_into(
            transpose,
            index_collection,
            lp.num_row_,
            None,
            Some(&lp.row_lower_),
            Some(&lp.row_upper_),
            &lp.a_matrix_,
            num_row,
            out,
            num_nz,
        );
    }

    /// `getCoeffInterface(ext_row, ext_col, value)` (indices in range:
    /// asserted).
    pub(crate) fn get_coeff_interface(&self, ext_row: HighsInt, ext_col: HighsInt, value: &mut f64) {
        let lp = &self.model_.lp_;
        *value = 0.0;
        let m = &lp.a_matrix_;
        let (vec, other) = if m.is_colwise() { (ext_col, ext_row) } else { (ext_row, ext_col) };
        for el in m.start_[u(vec)]..m.start_[u(vec) + 1] {
            if m.index_[u(el)] == other {
                *value = m.value_[u(el)];
                break;
            }
        }
    }

    /// `changeIntegralityInterface(index_collection, integrality)`.
    pub(crate) fn change_integrality_interface(
        &mut self,
        index_collection: &mut HighsIndexCollection,
        integrality: Option<&[HighsVarType]>,
    ) -> HighsStatus {
        let num_integrality = data_size(index_collection);
        // If a non-positive number of integrality (may) need changing
        // nothing needs to be done
        if num_integrality <= 0 {
            return HighsStatus::Ok;
        }
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        if user_data_is_null(&o.log_options, integrality.is_none(), "column integrality") {
            return HighsStatus::Error;
        }
        // Take a copy of the integrality that can be normalised
        let local_integrality =
            read_array(integrality, u(num_integrality), "changeColsIntegrality reads past the end of the integrality");
        let return_status = change_lp_integrality(&mut self.model_.lp_, index_collection, &local_integrality, &o);
        drop(o);
        // Deduce the consequences of new integrality
        self.invalidate_model_status();
        return_status
    }

    /// `changeCostsInterface(index_collection, cost)`.
    pub(crate) fn change_costs_interface(&mut self, index_collection: &mut HighsIndexCollection, cost: Option<&[f64]>) -> HighsStatus {
        let num_cost = data_size(index_collection);
        // If a non-positive number of costs (may) need changing nothing
        // needs to be done
        if num_cost <= 0 {
            return HighsStatus::Ok;
        }
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        if user_data_is_null(&o.log_options, cost.is_none(), "column costs") {
            return HighsStatus::Error;
        }
        // Take a copy of the cost that can be normalised
        let mut local_col_cost = read_array(cost, u(num_cost), "changeColsCost reads past the end of the costs");
        let mut return_status = HighsStatus::Ok;
        let mut local_has_infinite_cost = false;
        return_status = interpret_call_status(
            &o.log_options,
            assess_costs(&o, 0, index_collection, &mut local_col_cost, &mut local_has_infinite_cost, o.infinite_cost),
            return_status,
            "assessCosts",
        );
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let lp = &mut self.model_.lp_;
        change_lp_costs(lp, index_collection, &local_col_cost, o.infinite_cost);
        // Interpret possible introduction of infinite costs
        lp.has_infinite_cost_ = lp.has_infinite_cost_ || local_has_infinite_cost;
        drop(o);
        // Deduce the consequences of new costs
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::NewCosts);
        HighsStatus::Ok
    }

    /// `feasibleWrtBounds(columns)`: whether a feasible primal solution
    /// stays within the bounds of the columns (or rows).
    pub(crate) fn feasible_wrt_bounds(&self, columns: bool) -> bool {
        if self.info_.primal_solution_status != K_SOLUTION_STATUS_FEASIBLE as HighsInt {
            return false;
        }
        let lp = &self.model_.lp_;
        let primal_feasibility_tolerance = self.options_.borrow().primal_feasibility_tolerance;
        let value = if columns { &self.solution_.col_value } else { &self.solution_.row_value };
        let lower = if columns { &lp.col_lower_ } else { &lp.row_lower_ };
        let upper = if columns { &lp.col_upper_ } else { &lp.row_upper_ };
        let dim = if columns { lp.num_col_ } else { lp.num_row_ };
        for i_x in 0..u(dim) {
            let Some(&v) = value.get(i_x) else {
                ub::note("feasibleWrtBounds reads past the end of the solution");
                return false;
            };
            if v < lower[i_x] - primal_feasibility_tolerance {
                return false;
            }
            if v > upper[i_x] + primal_feasibility_tolerance {
                return false;
            }
        }
        true
    }

    /// `changeColBoundsInterface(index_collection, col_lower, col_upper)`.
    pub(crate) fn change_col_bounds_interface(
        &mut self,
        index_collection: &mut HighsIndexCollection,
        col_lower: Option<&[f64]>,
        col_upper: Option<&[f64]>,
    ) -> HighsStatus {
        self.change_bounds_interface(index_collection, col_lower, col_upper, true)
    }

    /// `changeRowBoundsInterface(index_collection, lower, upper)`.
    pub(crate) fn change_row_bounds_interface(
        &mut self,
        index_collection: &mut HighsIndexCollection,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
    ) -> HighsStatus {
        self.change_bounds_interface(index_collection, lower, upper, false)
    }

    /// The common body of `changeColBoundsInterface` and
    /// `changeRowBoundsInterface` (the same statements on the columns or
    /// the rows).
    fn change_bounds_interface(
        &mut self,
        index_collection: &mut HighsIndexCollection,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
        columns: bool,
    ) -> HighsStatus {
        let num_bounds = data_size(index_collection);
        // If a non-positive number of costs (may) need changing nothing
        // needs to be done
        if num_bounds <= 0 {
            return HighsStatus::Ok;
        }
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let (lower_name, upper_name) =
            if columns { ("column lower bounds", "column upper bounds") } else { ("row lower bounds", "row upper bounds") };
        let mut null_data = false;
        null_data = user_data_is_null(&o.log_options, lower.is_none(), lower_name) || null_data;
        null_data = user_data_is_null(&o.log_options, upper.is_none(), upper_name) || null_data;
        if null_data {
            return HighsStatus::Error;
        }
        // Take a copy of the cost that can be normalised
        let what = if columns {
            "changeColsBounds reads past the end of the bounds"
        } else {
            "changeRowsBounds reads past the end of the bounds"
        };
        let lower = read_array(lower, u(num_bounds), what);
        let upper = read_array(upper, u(num_bounds), what);
        let mut local_lower = lower.clone();
        let mut local_upper = upper.clone();
        // If changing the bounds for a set, ensure that the set and data
        // are in ascending order
        if index_collection.is_set_ {
            let n = index_collection.set_num_entries_;
            crate::util::highs_sort::sort_set_data(
                n,
                &mut index_collection.set_,
                Some(&lower),
                Some(&upper),
                None,
                Some(&mut local_lower),
                Some(&mut local_upper),
                None,
            );
        }
        let mut return_status = HighsStatus::Ok;
        return_status = interpret_call_status(
            &o.log_options,
            assess_bounds(
                &o,
                if columns { b"col" } else { b"row" },
                0,
                index_collection,
                &mut local_lower,
                &mut local_upper,
                o.infinite_bound,
                None,
                None,
            ),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::Error {
            return return_status;
        }
        drop(o);
        let lp = &mut self.model_.lp_;
        if columns {
            change_lp_col_bounds(lp, index_collection, &local_lower, &local_upper);
        } else {
            change_lp_row_bounds(lp, index_collection, &local_lower, &local_upper);
        }
        // Update HiGHS basis status and (any) simplex move status of
        // nonbasic variables whose bounds have changed
        self.set_nonbasic_status_interface(index_collection, columns);
        // Deduce the consequences of new bounds
        if !self.basis_.useful && self.feasible_wrt_bounds(columns) {
            // Retain the solution if there's no basis, and the solution is
            // feasible
            self.invalidate_model_status_and_info();
        } else {
            // Invalidate the solution
            self.invalidate_model_status_solution_and_info();
        }
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::NewBounds);
        return_status
    }

    /// `changeCoeffInterface(ext_row, ext_col, ext_new_value)` (indices in
    /// range and a value below `large_matrix_value`: checked by the
    /// caller).
    pub(crate) fn change_coeff_interface(&mut self, ext_row: HighsInt, ext_col: HighsInt, ext_new_value: f64) -> HighsStatus {
        let opt_rc = self.options_.clone();
        let lp = &mut self.model_.lp_;
        // Ensure that the LP is column-wise
        lp.ensure_colwise();
        let return_status = {
            let o = opt_rc.borrow();
            change_lp_matrix_coeff(&o.log_options, lp, ext_row, ext_col, ext_new_value, o.small_matrix_value)
        };
        // Deduce the consequences of a changed element
        let basic_column = match self.basis_.col_status.get(u(ext_col)) {
            Some(&s) => s == HighsBasisStatus::Basic,
            None => {
                ub::note("changeCoeff reads past the end of the basis's column statuses");
                false
            }
        };
        // For now, treat it as if it's a new row
        self.invalidate_model_status_solution_and_info();
        if basic_column {
            // Basis is retained, but is has to be viewed as alien, since
            // the basis matrix has changed
            self.basis_.was_alien = true;
            self.basis_.alien = true;
        }
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::NewRows);
        return_status
    }

    /// `scaleColInterface(col, scale_value)`.
    pub(crate) fn scale_col_interface(&mut self, col: HighsInt, scale_value: f64) -> HighsStatus {
        self.scale_interface(col, scale_value, true)
    }

    /// `scaleRowInterface(row, scale_value)`.
    pub(crate) fn scale_row_interface(&mut self, row: HighsInt, scale_value: f64) -> HighsStatus {
        self.scale_interface(row, scale_value, false)
    }

    /// The common body of `scaleColInterface` and `scaleRowInterface`.
    fn scale_interface(&mut self, ix: HighsInt, scale_value: f64, columns: bool) -> HighsStatus {
        let mut return_status = HighsStatus::Ok;
        let opt_rc = self.options_.clone();
        let lp = &mut self.model_.lp_;
        // Ensure that the LP is column-wise
        lp.ensure_colwise();
        let dim = if columns { lp.num_col_ } else { lp.num_row_ };
        if ix < 0 {
            return HighsStatus::Error;
        }
        if ix >= dim {
            return HighsStatus::Error;
        }
        if scale_value == 0.0 {
            return HighsStatus::Error;
        }
        let call_status = if columns { apply_scaling_to_lp_col(lp, ix, scale_value) } else { apply_scaling_to_lp_row(lp, ix, scale_value) };
        return_status = interpret_call_status(
            &opt_rc.borrow().log_options,
            call_status,
            return_status,
            if columns { "applyScalingToLpCol" } else { "applyScalingToLpRow" },
        );
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let num_col = self.model_.lp_.num_col_;
        if scale_value < 0.0 && self.basis_.valid {
            // Negative, so flip any nonbasic status
            let status = if columns { &mut self.basis_.col_status } else { &mut self.basis_.row_status };
            match status.get_mut(u(ix)) {
                Some(s) => {
                    if *s == HighsBasisStatus::Lower {
                        *s = HighsBasisStatus::Upper;
                    } else if *s == HighsBasisStatus::Upper {
                        *s = HighsBasisStatus::Lower;
                    }
                }
                None => ub::note("scaleCol/scaleRow reads past the end of the basis's statuses"),
            }
        }
        if self.ekk_instance_.status_.initialised_for_solve {
            let has_basis = self.ekk_instance_.status_.has_basis;
            let simplex_basis = &mut self.ekk_instance_.basis_;
            if scale_value < 0.0 && has_basis {
                // Negative, so flip any nonbasic status
                let var = if columns { ix } else { num_col + ix };
                match simplex_basis.nonbasic_move_.get_mut(u(var)) {
                    Some(m) => {
                        if *m == K_NONBASIC_MOVE_UP {
                            *m = K_NONBASIC_MOVE_DN;
                        } else if *m == K_NONBASIC_MOVE_DN {
                            *m = K_NONBASIC_MOVE_UP;
                        }
                    }
                    None => ub::note("scaleCol/scaleRow reads past the end of the simplex basis's moves"),
                }
            }
        }
        // Deduce the consequences of a scaled column or row
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(if columns { LpAction::ScaledCol } else { LpAction::ScaledRow });
        HighsStatus::Ok
    }

    /// `setNonbasicStatusInterface(index_collection, columns)`: the HiGHS
    /// basis statuses (and, with a simplex basis, the nonbasic flags and
    /// moves) of the nonbasic columns or rows of the collection, from their
    /// new bounds.
    pub(crate) fn set_nonbasic_status_interface(&mut self, index_collection: &HighsIndexCollection, columns: bool) {
        if !self.basis_.valid {
            return;
        }
        let has_simplex_basis = self.ekk_instance_.status_.has_basis;
        let lp = &self.model_.lp_;
        let highs_basis = &mut self.basis_;
        let simplex_basis = &mut self.ekk_instance_.basis_;
        let (from_k, to_k) = limits(index_collection);
        let ix_dim = if columns { lp.num_col_ } else { lp.num_row_ };
        let mut set_from_ix: HighsInt = 0;
        let mut set_to_ix: HighsInt = 0;
        let mut ignore_from_ix: HighsInt = 0;
        let mut ignore_to_ix: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;
        // Given a basic-nonbasic partition, all status settings are defined
        // by the bounds unless boxed, in which case any definitive (ie not
        // just kNonbasic) existing status is retained. Otherwise, set to
        // bound nearer to zero
        for _k in from_k..=to_k {
            update_out_in_index(
                index_collection,
                &mut set_from_ix,
                &mut set_to_ix,
                &mut ignore_from_ix,
                &mut ignore_to_ix,
                &mut current_set_entry,
            );
            for ix in set_from_ix..=set_to_ix {
                let status = if columns { &mut highs_basis.col_status } else { &mut highs_basis.row_status };
                if status[u(ix)] == HighsBasisStatus::Basic {
                    continue;
                }
                let (lower, upper) = if columns {
                    (lp.col_lower_[u(ix)], lp.col_upper_[u(ix)])
                } else {
                    (lp.row_lower_[u(ix)], lp.row_upper_[u(ix)])
                };
                let (new_status, mv) = nonbasic_status_and_move(lower, upper, status[u(ix)], columns);
                status[u(ix)] = new_status;
                if has_simplex_basis {
                    let var = if columns { ix } else { lp.num_col_ + ix };
                    if u(var) < simplex_basis.nonbasic_flag_.len() && u(var) < simplex_basis.nonbasic_move_.len() {
                        simplex_basis.nonbasic_flag_[u(var)] = K_NONBASIC_FLAG_TRUE;
                        simplex_basis.nonbasic_move_[u(var)] = mv;
                    } else {
                        ub::note("setNonbasicStatusInterface writes past the end of the simplex basis");
                    }
                }
            }
            if ignore_to_ix >= ix_dim - 1 {
                break;
            }
        }
    }

    /// `appendNonbasicColsToBasisInterface(ext_num_new_col)`: the new
    /// columns are nonbasic at the bound nearer to zero (with a simplex
    /// basis, its row entries move up).
    pub(crate) fn append_nonbasic_cols_to_basis_interface(&mut self, ext_num_new_col: HighsInt) {
        if ext_num_new_col == 0 {
            return;
        }
        if !self.basis_.useful {
            return;
        }
        let has_simplex_basis = self.ekk_instance_.status_.has_basis;
        let lp = &self.model_.lp_;
        let highs_basis = &mut self.basis_;
        let simplex_basis = &mut self.ekk_instance_.basis_;
        // Add nonbasic structurals
        let new_num_col = lp.num_col_ + ext_num_new_col;
        let new_num_tot = new_num_col + lp.num_row_;
        highs_basis.col_status.resize(u(new_num_col), HighsBasisStatus::Lower);
        if has_simplex_basis {
            simplex_basis.nonbasic_flag_.resize(u(new_num_tot), 0);
            simplex_basis.nonbasic_move_.resize(u(new_num_tot), 0);
            // Shift the row data in basicIndex, nonbasicFlag and
            // nonbasicMove if necessary
            for i_row in (0..lp.num_row_).rev() {
                match simplex_basis.basic_index_.get_mut(u(i_row)) {
                    Some(b) => {
                        if *b >= lp.num_col_ {
                            // This basic variable is a row, so shift its index
                            *b += ext_num_new_col;
                        }
                    }
                    None => ub::note("appendNonbasicColsToBasisInterface reads past the end of basicIndex"),
                }
                simplex_basis.nonbasic_flag_[u(new_num_col + i_row)] = simplex_basis.nonbasic_flag_[u(lp.num_col_ + i_row)];
                simplex_basis.nonbasic_move_[u(new_num_col + i_row)] = simplex_basis.nonbasic_move_[u(lp.num_col_ + i_row)];
            }
        }
        // Make any new columns nonbasic
        for i_col in lp.num_col_..new_num_col {
            let lower = lp.col_lower_[u(i_col)];
            let upper = lp.col_upper_[u(i_col)];
            let status;
            let mv;
            if lower == upper {
                // Fixed
                status = HighsBasisStatus::Lower;
                mv = K_NONBASIC_MOVE_ZE;
            } else if !highs_is_infinity(-lower) {
                // Finite lower bound so boxed or lower
                if !highs_is_infinity(upper) {
                    // Finite upper bound so boxed
                    if lower.abs() < upper.abs() {
                        status = HighsBasisStatus::Lower;
                        mv = K_NONBASIC_MOVE_UP;
                    } else {
                        status = HighsBasisStatus::Upper;
                        mv = K_NONBASIC_MOVE_DN;
                    }
                } else {
                    // Lower (since upper bound is infinite)
                    status = HighsBasisStatus::Lower;
                    mv = K_NONBASIC_MOVE_UP;
                }
            } else if !highs_is_infinity(upper) {
                // Upper
                status = HighsBasisStatus::Upper;
                mv = K_NONBASIC_MOVE_DN;
            } else {
                // FREE
                status = HighsBasisStatus::Zero;
                mv = K_NONBASIC_MOVE_ZE;
            }
            highs_basis.col_status[u(i_col)] = status;
            if has_simplex_basis {
                simplex_basis.nonbasic_flag_[u(i_col)] = K_NONBASIC_FLAG_TRUE;
                simplex_basis.nonbasic_move_[u(i_col)] = mv;
            }
        }
    }

    /// `appendBasicRowsToBasisInterface(ext_num_new_row)`: the new rows'
    /// logicals are basic.
    pub(crate) fn append_basic_rows_to_basis_interface(&mut self, ext_num_new_row: HighsInt) {
        if ext_num_new_row == 0 {
            return;
        }
        if !self.basis_.useful {
            return;
        }
        let has_simplex_basis = self.ekk_instance_.status_.has_basis;
        let lp = &self.model_.lp_;
        let highs_basis = &mut self.basis_;
        let simplex_basis = &mut self.ekk_instance_.basis_;
        // Add basic logicals: add the new rows to the Highs basis
        let new_num_row = lp.num_row_ + ext_num_new_row;
        highs_basis.row_status.resize(u(new_num_row), HighsBasisStatus::Lower);
        for i_row in lp.num_row_..new_num_row {
            highs_basis.row_status[u(i_row)] = HighsBasisStatus::Basic;
        }
        if has_simplex_basis {
            // Add the new rows to the simplex basis
            let new_num_tot = lp.num_col_ + new_num_row;
            simplex_basis.nonbasic_flag_.resize(u(new_num_tot), 0);
            simplex_basis.nonbasic_move_.resize(u(new_num_tot), 0);
            simplex_basis.basic_index_.resize(u(new_num_row), 0);
            for i_row in lp.num_row_..new_num_row {
                simplex_basis.nonbasic_flag_[u(lp.num_col_ + i_row)] = K_NONBASIC_FLAG_FALSE;
                simplex_basis.nonbasic_move_[u(lp.num_col_ + i_row)] = 0;
                simplex_basis.basic_index_[u(i_row)] = lp.num_col_ + i_row;
            }
        }
    }

    /// `zeroIterationCounts()`.
    pub(crate) fn zero_iteration_counts(&mut self) {
        self.info_.simplex_iteration_count = 0;
        self.info_.ipm_iteration_count = 0;
        self.info_.crossover_iteration_count = 0;
        self.info_.pdlp_iteration_count = 0;
        self.info_.qp_iteration_count = 0;
    }

    /// `getRangingInterface()` (moved forward from stage 8e: `writeSolution`
    /// calls it when the `ranging` option is on).
    pub(crate) fn get_ranging_interface(&mut self) -> HighsStatus {
        let mut solver_object = HighsLpSolverObject::new(
            &mut self.model_.lp_,
            &mut self.basis_,
            &mut self.solution_,
            &mut self.info_,
            &mut self.ekk_instance_,
            self.callback_.clone(),
            self.options_.clone(),
            self.timer_.clone(),
        );
        if let Some(p) = self.profiling_.clone() {
            solver_object.set_profiling(p);
        }
        solver_object.model_status_ = self.model_status_;
        let status = get_ranging_data(&mut self.ranging_, &mut solver_object);
        self.model_status_ = solver_object.model_status_;
        status
    }

    /// `aFormatOk(num_nz, format)`.
    pub(crate) fn a_format_ok(&self, num_nz: HighsInt, format: HighsInt) -> bool {
        if num_nz == 0 {
            return true;
        }
        let ok_format = format == MatrixFormat::Colwise as HighsInt || format == MatrixFormat::Rowwise as HighsInt;
        if !ok_format {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Non-empty Constraint matrix has illegal format = %d\n",
                &[Arg::I(format as i32 as i64)],
            );
        }
        ok_format
    }

    /// `qFormatOk(num_nz, format)`.
    pub(crate) fn q_format_ok(&self, num_nz: HighsInt, format: HighsInt) -> bool {
        if num_nz == 0 {
            return true;
        }
        let ok_format = format == HessianFormat::Triangular as HighsInt || format == HessianFormat::Square as HighsInt;
        if !ok_format {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Non-empty Hessian matrix has illegal format = %d\n",
                &[Arg::I(format as i32 as i64)],
            );
        }
        ok_format
    }

    /// `clearZeroHessian()`.
    #[allow(dead_code)] // called from stage 8d on
    pub(crate) fn clear_zero_hessian(&mut self) {
        let hessian = &mut self.model_.hessian_;
        if hessian.dim_ != 0 && hessian.num_nz() == 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Info,
                &"Hessian has dimension %{H} but no nonzeros, so is ignored\n".replace("{H}", HIGHSINT_FORMAT),
                &[Arg::I(hessian.dim_ as i64)],
            );
            hessian.clear();
        }
    }

    /// `callLpKktCheck(lp, message)` (`message` is empty by default) for
    /// the incumbent or the presolved LP.
    pub(crate) fn call_lp_kkt_check(&mut self, which: LpWhich, message: &str) {
        let lp = match which {
            LpWhich::Incumbent => &self.model_.lp_,
            LpWhich::Reduced => &self.presolve_.data_.reduced_lp_,
        };
        let o = self.options_.borrow();
        lp_kkt_check(&mut self.model_status_, &mut self.info_, lp, &self.solution_, &self.basis_, &o, message.as_bytes());
    }

    /// `invertRequirementError(method_name)` (no invert: asserted).
    #[allow(dead_code)] // called from stage 8e on
    pub(crate) fn invert_requirement_error(&self, method_name: &str) -> HighsStatus {
        highs_log_user(
            &self.options_.borrow().log_options,
            HighsLogType::Error,
            "No invertible representation for %s\n",
            &[Arg::S(method_name.as_bytes())],
        );
        HighsStatus::Error
    }

    /// `handleInfCost()`: fixes each variable with an infinite cost at the
    /// bound the cost drives it to, recording the changes in the LP's mods;
    /// the first pass checks that this is possible, so that the model is
    /// unmodified on an error.
    pub(crate) fn handle_inf_cost(&mut self) -> HighsStatus {
        let o = self.options_.borrow();
        let lp = &mut self.model_.lp_;
        if !lp.has_infinite_cost_ {
            return HighsStatus::Ok;
        }
        let inf_cost = o.infinite_cost;
        for k in 0..2 {
            // Pass twice: first checking that infinite costs can be
            // handled, then handling them, so that model is unmodified if
            // infinite costs cannot be handled
            for i_col in 0..lp.num_col_ as usize {
                let cost = lp.col_cost_[i_col];
                if cost > -inf_cost && cost < inf_cost {
                    continue;
                }
                let mut lower = lp.col_lower_[i_col];
                let mut upper = lp.col_upper_[i_col];
                if lp.is_mip() && lp.integrality_[i_col] == HighsVarType::Integer {
                    lower = lower.ceil();
                    upper = upper.floor();
                }
                if cost <= -inf_cost {
                    if lp.sense_ == ObjSense::Minimize {
                        // Minimizing with -inf cost so try to fix at upper
                        // bound
                        if upper < K_HIGHS_INF {
                            if k != 0 {
                                lp.col_lower_[i_col] = upper;
                            }
                        } else {
                            highs_log_user(
                                &o.log_options,
                                HighsLogType::Error,
                                "Cannot minimize with a cost on variable %d of %g and upper bound of %g\n",
                                &[Arg::I(i_col as i32 as i64), Arg::F(cost), Arg::F(upper)],
                            );
                            return HighsStatus::Error;
                        }
                    } else {
                        // Maximizing with -inf cost so try to fix at lower
                        // bound
                        if lower > -K_HIGHS_INF {
                            if k != 0 {
                                lp.col_upper_[i_col] = lower;
                            }
                        } else {
                            highs_log_user(
                                &o.log_options,
                                HighsLogType::Error,
                                "Cannot maximize with a cost on variable %d of %g and lower bound of %g\n",
                                &[Arg::I(i_col as i32 as i64), Arg::F(cost), Arg::F(lower)],
                            );
                            return HighsStatus::Error;
                        }
                    }
                } else if lp.sense_ == ObjSense::Minimize {
                    // Minimizing with inf cost so try to fix at lower bound
                    if lower > -K_HIGHS_INF {
                        if k != 0 {
                            lp.col_upper_[i_col] = lower;
                        }
                    } else {
                        highs_log_user(
                            &o.log_options,
                            HighsLogType::Error,
                            "Cannot minimize with a cost on variable %d of %g and lower bound of %g\n",
                            &[Arg::I(i_col as i32 as i64), Arg::F(cost), Arg::F(lower)],
                        );
                        return HighsStatus::Error;
                    }
                } else {
                    // Maximizing with inf cost so try to fix at upper bound
                    if upper < K_HIGHS_INF {
                        if k != 0 {
                            lp.col_lower_[i_col] = upper;
                        }
                    } else {
                        highs_log_user(
                            &o.log_options,
                            HighsLogType::Error,
                            "Cannot maximize with a cost on variable %d of %g and upper bound of %g\n",
                            &[Arg::I(i_col as i32 as i64), Arg::F(cost), Arg::F(upper)],
                        );
                        return HighsStatus::Error;
                    }
                }
                if k != 0 {
                    let mods = &mut lp.mods_;
                    mods.save_inf_cost_variable_index.push(i_col as HighsInt);
                    mods.save_inf_cost_variable_cost.push(cost);
                    mods.save_inf_cost_variable_lower.push(lower);
                    mods.save_inf_cost_variable_upper.push(upper);
                    lp.col_cost_[i_col] = 0.0;
                }
            }
        }
        // Infinite costs have been removed, but their presence in the
        // original model is known from mods.save_inf_cost_variable_*, so
        // set lp.has_infinite_cost_ to be false (See #1446)
        lp.has_infinite_cost_ = false;

        HighsStatus::Ok
    }

    /// `optionChangeAction()`.
    pub(crate) fn option_change_action(&mut self) -> HighsStatus {
        if self.iis_.valid_ && self.options_.borrow().iis_strategy != self.iis_.strategy_ {
            self.iis_.clear();
        }
        HighsStatus::Ok
    }

    /// `restoreInfCost(return_status)`.
    pub(crate) fn restore_inf_cost(&mut self, return_status: &mut HighsStatus) {
        let lp = &mut self.model_.lp_;
        let basis = &mut self.basis_;
        let num_inf_cost = lp.mods_.save_inf_cost_variable_index.len() as HighsInt;
        if num_inf_cost <= 0 {
            return;
        }
        for ix in 0..num_inf_cost as usize {
            let i_col = lp.mods_.save_inf_cost_variable_index[ix] as usize;
            let cost = lp.mods_.save_inf_cost_variable_cost[ix];
            let lower = lp.mods_.save_inf_cost_variable_lower[ix];
            let upper = lp.mods_.save_inf_cost_variable_upper[ix];
            let value = if self.solution_.value_valid { self.solution_.col_value[i_col] } else { 0.0 };
            if basis.valid {
                // (not basic: asserted)
                if lp.col_lower_[i_col] == lower {
                    basis.col_status[i_col] = HighsBasisStatus::Lower;
                } else {
                    basis.col_status[i_col] = HighsBasisStatus::Upper;
                }
            }
            // (the cost is zero: asserted)
            if value != 0.0 {
                self.info_.objective_function_value += value * cost;
            }
            lp.col_cost_[i_col] = cost;
            lp.col_lower_[i_col] = lower;
            lp.col_upper_[i_col] = upper;
        }
        // Infinite costs have been reintroduced, so reset to true the flag
        // that was set false in Highs::handleInfCost() (See #1446)
        lp.has_infinite_cost_ = true;

        if self.model_status_ == HighsModelStatus::Infeasible {
            // Model is infeasible with the infinite cost variables fixed at
            // appropriate values, so model status cannot be determined
            self.model_status_ = HighsModelStatus::Unknown;
            self.set_highs_model_status_and_clear_solution_and_basis(self.model_status_);
            *return_status = highs_status_from_highs_model_status(self.model_status_);
        }
    }

    /// `userScale(data)`: applies the user objective and bound scaling to
    /// the incumbent model and solution, unless it yields excessive values.
    pub(crate) fn user_scale(&mut self, data: &mut HighsUserScaleData) -> HighsStatus {
        {
            let o = self.options_.borrow();
            if o.user_objective_scale == 0 && o.user_bound_scale == 0 {
                return HighsStatus::Ok;
            }
            if self.model_.hessian_.is_oracle() {
                highs_log_user(
                    &o.log_options,
                    HighsLogType::Warning,
                    "Hessian is represented via an oracle, so user scaling cannot be applied\n",
                    &[],
                );
                return HighsStatus::Warning;
            }
            // User objective and bound scaling data are accumulated in the
            // HighsUserScaleData struct
            initialise_user_scale_data(&o, data);
        }
        // Determine whether user scaling yields excessively large cost,
        // Hessian values, column/row bounds or matrix values. If not, then
        // apply the user scaling to the model...
        if self.user_scale_model(data) == HighsStatus::Error {
            return HighsStatus::Error;
        }
        // ... and the solution
        self.user_scale_solution(data, false);
        // Indicate that the scaling has been applied
        data.applied = true;
        HighsStatus::Ok
    }

    /// `userUnscale(data)`.
    pub(crate) fn user_unscale(&mut self, data: &mut HighsUserScaleData) -> HighsStatus {
        if !data.applied {
            return HighsStatus::Ok;
        }
        // Unscale the incumbent model and solution
        let mut status = HighsStatus::Ok;
        // Flip the scaling sign
        data.user_objective_scale *= -1;
        data.user_bound_scale *= -1;
        let unscale_status = self.user_scale_model(data);
        if unscale_status == HighsStatus::Error {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Unexpected error removing user scaling from the incumbent model\n",
                &[],
            );
        }
        let update_kkt = true;
        let unscale_status = self.user_scale_solution(data, update_kkt);
        let o = self.options_.borrow();
        highs_log_user(
            &o.log_options,
            HighsLogType::Info,
            "After solving the user-scaled model, the unscaled solution has objective value %.12g\n",
            &[Arg::F(self.info_.objective_function_value)],
        );
        if self.model_status_ == HighsModelStatus::Optimal && unscale_status != HighsStatus::Ok {
            // KKT errors in the unscaled optimal solution, so log a warning
            // and return
            highs_log_user(
                &o.log_options,
                HighsLogType::Warning,
                "User scaled problem solved to optimality, but unscaled solution does not satisfy feasibility and optimality tolerances\n",
                &[],
            );
            status = HighsStatus::Warning;
        }
        status
    }

    /// `userScaleModel(data)`: checks for excessive values first, then
    /// applies the scaling.
    pub(crate) fn user_scale_model(&mut self, data: &mut HighsUserScaleData) -> HighsStatus {
        // Consider applying user objective and bound scaling to the model
        // by first identifying whether it causes any errors due to
        // creating extreme data values...
        user_scale_lp(&mut self.model_.lp_, data, false);
        user_scale_hessian(&mut self.model_.hessian_, data, false);
        let return_status = user_scale_status(&self.options_.borrow().log_options, data);
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        // ... and, if not, actually apply the scaling
        user_scale_lp(&mut self.model_.lp_, data, true);
        user_scale_hessian(&mut self.model_.hessian_, data, true);
        return_status
    }

    /// `userScaleSolution(data, update_kkt)` (`update_kkt` is false by
    /// default).
    pub(crate) fn user_scale_solution(&mut self, data: &HighsUserScaleData, update_kkt: bool) -> HighsStatus {
        let return_status = HighsStatus::Ok;
        if data.user_objective_scale == 0 && data.user_bound_scale == 0 {
            return HighsStatus::Ok;
        }
        let objective_scale_value = libm::pow(2.0, data.user_objective_scale as f64);
        let bound_scale_value = libm::pow(2.0, data.user_bound_scale as f64);
        let lp = &self.model_.lp_;
        let has_integrality = !lp.integrality_.is_empty();
        if self.info_.primal_solution_status != K_SOLUTION_STATUS_NONE as HighsInt && data.user_bound_scale != 0 {
            for i_col in 0..lp.num_col_ as usize {
                if has_integrality && lp.integrality_[i_col] != HighsVarType::Continuous {
                    continue;
                }
                self.solution_.col_value[i_col] *= bound_scale_value;
            }
            for i_row in 0..lp.num_row_ as usize {
                self.solution_.row_value[i_row] *= bound_scale_value;
            }
        }
        if self.info_.dual_solution_status != K_SOLUTION_STATUS_NONE as HighsInt && data.user_objective_scale != 0 {
            for i_col in 0..lp.num_col_ as usize {
                self.solution_.col_dual[i_col] *= objective_scale_value;
            }
            for i_row in 0..lp.num_row_ as usize {
                self.solution_.row_dual[i_row] *= objective_scale_value;
            }
        }
        if !update_kkt {
            return return_status;
        }
        // In scaling the objective function value, have to consider the
        // offset
        self.info_.objective_function_value *= bound_scale_value * objective_scale_value;
        if has_integrality {
            self.info_.mip_dual_bound *= bound_scale_value * objective_scale_value;
        }

        let opt_rc = self.options_.clone();
        let mut options_undo = OptionsUndo::default();
        // Remember to check primal feasibility using the tolerance used
        // when the model was solved
        if self.model_.is_mip() && !opt_rc.borrow().solve_relaxation {
            let mut o = opt_rc.borrow_mut();
            // options_.getMipPrimalFeasibilityTolerance()
            let value = o.mip_feasibility_tolerance;
            options_undo.set(&mut o, |o| &mut o.primal_feasibility_tolerance, value);
        }
        get_kkt_failures_model(&opt_rc.borrow(), &self.model_, &self.solution_, &self.basis_, &mut self.info_, None, false);
        // Restore the primal feasibility tolerance
        options_undo.reset(&mut opt_rc.borrow_mut());
        if report_kkt_failures(&self.model_.lp_, &opt_rc.borrow(), &self.info_, b"After removing user scaling") {
            HighsStatus::Warning
        } else {
            return_status
        }
    }

    /// `processedBoundsFindsInfeasibility()`: inward rounding of the bounds
    /// of integer variables is assessed (not applied), inconsistent bounds
    /// within the primal feasibility tolerance are rectified, and larger
    /// inconsistencies are reported as infeasibility.
    pub(crate) fn processed_bounds_finds_infeasibility(&mut self) -> bool {
        let o = self.options_.borrow();
        let log_options = &o.log_options;
        let lp = &mut self.model_.lp_;

        let mut num_true_infeasible_bound: HighsInt = 0;
        let mut num_ok_infeasible_bound: HighsInt = 0;
        let has_integrality = !lp.integrality_.is_empty();
        let mut performed_inward_integer_rounding: bool;
        let primal_feasibility_tolerance = o.primal_feasibility_tolerance;
        // The lambda for assessing infeasible bounds
        let infeasible_bound_ok = |type_: &str,
                                       i_x: usize,
                                       lower: &mut f64,
                                       upper: &mut f64,
                                       performed_inward_integer_rounding: bool,
                                       num_ok: &mut HighsInt,
                                       num_true: &mut HighsInt|
         -> bool {
            let range = *upper - *lower;
            // Should only be called if lower > upper, so range < 0
            if range >= 0.0 {
                return true;
            }
            if range > -primal_feasibility_tolerance {
                // Infeasibility is less than feasibility tolerance, so fix
                // bounds at lower (upper) if lower (upper) is an integer
                // otherwise fix at 0.5 * (lower + upper)
                *num_ok += 1;
                let report = *num_ok <= 10;
                let integer_lower = *lower == (*lower + 0.5).floor();
                let integer_upper = *upper == (*upper + 0.5).floor();
                if integer_lower {
                    if report {
                        highs_log_user(
                            log_options,
                            HighsLogType::Info,
                            "%s %d bounds [%g, %g] have infeasibility = %g so set upper bound to %g\n",
                            &[Arg::S(type_.as_bytes()), Arg::I(i_x as i32 as i64), Arg::F(*lower), Arg::F(*upper), Arg::F(range), Arg::F(*lower)],
                        );
                    }
                    *upper = *lower;
                } else if integer_upper {
                    if report {
                        highs_log_user(
                            log_options,
                            HighsLogType::Info,
                            "%s %d bounds [%g, %g] have infeasibility = %g so set lower bound to %g\n",
                            &[Arg::S(type_.as_bytes()), Arg::I(i_x as i32 as i64), Arg::F(*lower), Arg::F(*upper), Arg::F(range), Arg::F(*upper)],
                        );
                    }
                    *lower = *upper;
                } else {
                    let mid = 0.5 * (*lower + *upper);
                    if report {
                        highs_log_user(
                            log_options,
                            HighsLogType::Info,
                            "%s %d bounds [%g, %g] have infeasibility = %g so set both bounds to %g\n",
                            &[Arg::S(type_.as_bytes()), Arg::I(i_x as i32 as i64), Arg::F(*lower), Arg::F(*upper), Arg::F(range), Arg::F(mid)],
                        );
                    }
                    *lower = mid;
                    *upper = mid;
                }
                return true;
            }
            // Infeasibility is greater than feasibility tolerance, so report
            // this (up to 10 times)
            *num_true += 1;
            if *num_true <= 10 {
                highs_log_user(
                    log_options,
                    HighsLogType::Info,
                    "%s %d bounds [%g, %g] have excessive infeasibility = %g%s\n",
                    &[
                        Arg::S(type_.as_bytes()),
                        Arg::I(i_x as i32 as i64),
                        Arg::F(*lower),
                        Arg::F(*upper),
                        Arg::F(range),
                        Arg::S(if performed_inward_integer_rounding { b" after inward integer rounding" } else { b"" }),
                    ],
                );
            }
            false
        };

        let perform_inward_integer_rounding = !o.solve_relaxation;
        for i_col in 0..lp.num_col_ as usize {
            performed_inward_integer_rounding = false;
            let mut lower = lp.col_lower_[i_col];
            let mut upper = lp.col_upper_[i_col];
            if has_integrality {
                // Semi-variables cannot have inconsistent bounds
                if lp.integrality_[i_col] == HighsVarType::SemiContinuous || lp.integrality_[i_col] == HighsVarType::SemiInteger {
                    continue;
                }
                if perform_inward_integer_rounding && lp.integrality_[i_col] == HighsVarType::Integer {
                    // Assess bounds after inward integer rounding
                    let feastol = o.mip_feasibility_tolerance;
                    let integer_lower = (lower - feastol).ceil();
                    let integer_upper = (upper + feastol).floor();
                    performed_inward_integer_rounding = integer_lower > lower || integer_upper < upper;
                    lower = integer_lower;
                    upper = integer_upper;
                }
            }
            //
            if lower > upper
                && infeasible_bound_ok(
                    "Column",
                    i_col,
                    &mut lower,
                    &mut upper,
                    performed_inward_integer_rounding,
                    &mut num_ok_infeasible_bound,
                    &mut num_true_infeasible_bound,
                )
            {
                // Bound infeasibility is OK (less than the tolerance), so
                // can change the model data
                lp.col_lower_[i_col] = lower;
                lp.col_upper_[i_col] = upper;
            }
            // Note that any inward integer rounding can't be used to change
            // the model data
        }
        // Set performed_inward_integer_rounding = false since it's still
        // checked in infeasibleBoundOk
        performed_inward_integer_rounding = false;
        for i_row in 0..lp.num_row_ as usize {
            if lp.row_lower_[i_row] > lp.row_upper_[i_row] {
                let (mut lower, mut upper) = (lp.row_lower_[i_row], lp.row_upper_[i_row]);
                infeasible_bound_ok(
                    "Row",
                    i_row,
                    &mut lower,
                    &mut upper,
                    performed_inward_integer_rounding,
                    &mut num_ok_infeasible_bound,
                    &mut num_true_infeasible_bound,
                );
                lp.row_lower_[i_row] = lower;
                lp.row_upper_[i_row] = upper;
            }
        }
        if num_ok_infeasible_bound > 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "Model has %d small inconsistent bound(s): rectified\n",
                &[Arg::I(num_ok_infeasible_bound as i32 as i64)],
            );
        }
        if num_true_infeasible_bound > 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "Model has %d significant inconsistent bound(s): infeasible\n",
                &[Arg::I(num_true_infeasible_bound as i32 as i64)],
            );
        }
        num_true_infeasible_bound > 0
    }

    /// `validLinearObjective(linear_objective, iObj)`.
    pub(crate) fn valid_linear_objective(&self, linear_objective: &HighsLinearObjective, i_obj: HighsInt) -> bool {
        let o = self.options_.borrow();
        let linear_objective_coefficients_size = linear_objective.coefficients.len() as HighsInt;
        if linear_objective_coefficients_size != self.model_.lp_.num_col_ {
            let index = if i_obj >= 0 { i_obj.to_string() } else { String::new() };
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Coefficient vector for linear objective %s has size %d != %d = lp.num_col_\n",
                &[
                    Arg::S(index.as_bytes()),
                    Arg::I(linear_objective_coefficients_size as i32 as i64),
                    Arg::I(self.model_.lp_.num_col_ as i32 as i64),
                ],
            );
            return false;
        }
        if !o.blend_multi_objectives && self.has_repeated_linear_objective_priorities(Some(linear_objective)) {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Repeated priorities for lexicographic optimization is illegal\n",
                &[],
            );
            return false;
        }
        true
    }

    /// `hasRepeatedLinearObjectivePriorities(linear_objective)`.
    pub(crate) fn has_repeated_linear_objective_priorities(&self, linear_objective: Option<&HighsLinearObjective>) -> bool {
        let num_linear_objective = self.multi_linear_objective_.len() as HighsInt;
        if num_linear_objective <= 0 || (num_linear_objective <= 1 && linear_objective.is_none()) {
            return false;
        }
        for i_obj0 in 0..num_linear_objective as usize {
            let priority0 = self.multi_linear_objective_[i_obj0].priority;
            for i_obj1 in i_obj0 + 1..num_linear_objective as usize {
                let priority1 = self.multi_linear_objective_[i_obj1].priority;
                if priority1 == priority0 {
                    return true;
                }
            }
            if let Some(lo) = linear_objective {
                if lo.priority == priority0 {
                    return true;
                }
            }
        }
        false
    }

    /// `tryPdlpCleanup(pdlp_cleanup_iteration_limit,
    /// presolved_lp_pdlp_iteration_count)`: whether a PDLP clean-up is worth
    /// it, and its iteration limit. (Its caller holds a constant false.)
    pub(crate) fn try_pdlp_cleanup(&self, pdlp_cleanup_iteration_limit: &mut HighsInt, presolved_lp_pdlp_iteration_count: HighsInt) -> bool {
        let o = self.options_.borrow();
        let tolerance_margin = 1e2;
        let mut no_cleanup = false;
        let mut max_relative_violation: f64 = 0.0;
        // The lambda for updating no_cleanup and max_relative_violation
        let mut no_cleanup_fn = |kkt_name: &str, kkt_error: f64, kkt_tolerance: f64| {
            let use_kkt_tolerance = if o.kkt_tolerance != K_DEFAULT_KKT_TOLERANCE { o.kkt_tolerance } else { kkt_tolerance };
            let relative_violation = kkt_error / use_kkt_tolerance;
            if relative_violation > tolerance_margin {
                printf(
                    "KKT measure (%11.4g, %11.4g) gives relative violation of %11.4g for %s\n",
                    &[Arg::F(kkt_error), Arg::F(use_kkt_tolerance), Arg::F(relative_violation), Arg::S(kkt_name.as_bytes())],
                );
            }
            max_relative_violation = cxx::max(relative_violation, max_relative_violation);
            no_cleanup = max_relative_violation > tolerance_margin;
        };
        let i = &self.info_;
        no_cleanup_fn("Max relative primal infeasibility", i.max_relative_primal_infeasibility, o.primal_feasibility_tolerance);
        no_cleanup_fn("Max relative dual infeasibility", i.max_relative_dual_infeasibility, o.dual_feasibility_tolerance);
        no_cleanup_fn("Max relative primal residual error", i.max_relative_primal_residual_error, o.primal_residual_tolerance);
        no_cleanup_fn("Max relative dual residual error", i.max_relative_dual_residual_error, o.dual_residual_tolerance);
        no_cleanup_fn("Primal-dual objective error", i.primal_dual_objective_error, o.optimality_tolerance);
        if no_cleanup {
            highs_log_user(
                &o.log_options,
                HighsLogType::Info,
                "No PDLP cleanup due to KKT errors exceeding tolerances by a max factor = %g > %g = allowed margin\n",
                &[Arg::F(max_relative_violation), Arg::F(tolerance_margin)],
            );
            return false;
        }
        //
        // Force PDLP to be used with an iteration limit
        if presolved_lp_pdlp_iteration_count > 0 {
            // PDLP was used, so allow 10% of the iterations to clean up
            let ten_percent_pdlp_iteration_count = presolved_lp_pdlp_iteration_count / 10;
            *pdlp_cleanup_iteration_limit = cxx::max(10000 as HighsInt, ten_percent_pdlp_iteration_count);
        } else {
            // IPX without crossover was used, so can only guess what PDLP
            // iteration limit to use
            *pdlp_cleanup_iteration_limit = 1000;
        }
        true
    }

    /// `reportProfiling()`: the sub-solver profiling of the MIP solver. For
    /// an LP no MIP clock has run, so only the first line is logged.
    pub(crate) fn report_profiling(&self) {
        let profiling_rc = self.profiling_.clone().expect("profiling_");
        let profiling = profiling_rc.borrow();
        if !profiling.sub_solver_ {
            return;
        }
        let o = self.options_.borrow();
        let log_options = &o.log_options;
        let num_thread = profiling.num_thread();
        let mut mip_time: f64 = 0.0;
        let mut max_sumip_time: f64 = 0.0;
        let record = &profiling.record;
        let submip_record = &profiling.submip_record;
        for thread_num in 0..num_thread as usize {
            mip_time = cxx::max(record[thread_num].run_time[K_SUB_SOLVER_MIP as usize], mip_time);
            max_sumip_time = cxx::max(record[thread_num].run_time[K_SUB_SOLVER_SUB_MIP as usize], max_sumip_time);
        }

        let mut used_thread: Vec<HighsInt> = Vec::new();
        for thread_num in 0..num_thread as usize {
            let mut used = false;
            for ix in K_FROM_SUB_SOLVER as usize..K_TO_SUB_SOLVER as usize {
                if record[thread_num].num_call[ix] != 0 {
                    used = true;
                }
            }
            for ix in K_FROM_SUB_SOLVER as usize..K_TO_SUB_SOLVER as usize {
                if submip_record[thread_num].num_call[ix] != 0 {
                    used = true;
                }
            }
            if !used {
                continue;
            }
            used_thread.push(thread_num as HighsInt);
        }
        let num_threads_used = used_thread.len() as f64;
        let mut mip_used_sub_solver = vec![false; K_TO_SUB_SOLVER as usize];
        let mut submip_used_sub_solver = vec![false; K_TO_SUB_SOLVER as usize];
        let to_k = if max_sumip_time > 0.0 { 2 } else { 1 };
        let name = &profiling.name;
        let mut sum_sum_mip_sub_solve_time = 0.0;
        for k in 0..to_k {
            if k == 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::Info,
                    "\nMIP sub-solver profiling: number of threads used = %d\n",
                    &[Arg::I(num_threads_used as i32 as i64)],
                );
            } else {
                highs_log_user(log_options, HighsLogType::Info, "\nSub-MIP sub-solver profiling\n", &[]);
            }
            for thread_ix in 0..num_threads_used as usize {
                let thread_num = used_thread[thread_ix] as usize;
                let ideal_time = if k == 0 { mip_time } else { record[thread_num].run_time[K_SUB_SOLVER_SUB_MIP as usize] };
                if ideal_time <= 0.0 {
                    continue;
                }
                let rec = if k == 0 { &profiling.record } else { &profiling.submip_record };
                let used_sub_solver = if k == 0 { &mut mip_used_sub_solver } else { &mut submip_used_sub_solver };
                let num_call = &rec[thread_num].num_call;
                let run_time = &rec[thread_num].run_time;
                let mut ss = format_bytes(
                    "\nThread %d\nSolver                    Calls    Time       Time/call",
                    &[Arg::I(thread_num as i32 as i64)],
                );
                if ideal_time > 0.0 {
                    ss.extend_from_slice(if k == 0 { b"      MIP%" } else { b"  Sub-MIP%" });
                }
                highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
                let mut sum_mip_sub_solve_time = 0.0;
                for ix in K_FROM_SUB_SOLVER as usize..K_TO_SUB_SOLVER as usize {
                    if num_call[ix] == 0 {
                        continue;
                    }
                    used_sub_solver[ix] = true;
                    let mut ss = format_bytes(
                        "%-21s %9d %11.4e %11.4e",
                        &[
                            Arg::S(&name[ix]),
                            Arg::I(num_call[ix] as i32 as i64),
                            Arg::F(run_time[ix]),
                            Arg::F(run_time[ix] / (1.0 * num_call[ix] as f64)),
                        ],
                    );
                    if ideal_time > 0.0 && ix != K_SUB_SOLVER_MIP as usize {
                        sum_mip_sub_solve_time += run_time[ix];
                        ss.extend_from_slice(&format_bytes("     %5.1f", &[Arg::F(1e2 * run_time[ix] / ideal_time)]));
                    }
                    highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
                }
                sum_sum_mip_sub_solve_time += sum_mip_sub_solve_time;
                if ideal_time > 0.0 && sum_mip_sub_solve_time > 0.0 {
                    highs_log_user(
                        log_options,
                        HighsLogType::Info,
                        "TOTAL                           %11.4e                 %5.1f\n",
                        &[Arg::F(sum_mip_sub_solve_time), Arg::F(1e2 * sum_mip_sub_solve_time / ideal_time)],
                    );
                }
            }
        }
        if mip_time <= 0.0 {
            return;
        }
        if sum_sum_mip_sub_solve_time <= 0.0 {
            return;
        }
        // The lambda for a horizontal rule
        let hrule = || {
            let mut ss: Vec<u8> = b"=====================".to_vec();
            for _ in 0..num_threads_used as usize {
                ss.extend_from_slice(b"======");
            }
            highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
        };
        // Determine the sub-solver percentage breakdown over all threads
        // when solving MIPs
        highs_log_user(log_options, HighsLogType::Info, "\nPercent (sub-)MIP time by thread\n", &[]);
        for k in 0..to_k {
            let mut ss: Vec<u8>;
            if k == 0 {
                ss = b"\nMIP sub-solver       ".to_vec();
            } else {
                if max_sumip_time <= 0.0 {
                    continue;
                }
                ss = b"\nSub-MIP sub-solver   ".to_vec();
            }
            for thread_ix in 0..num_threads_used as usize {
                let thread_num = used_thread[thread_ix];
                ss.extend_from_slice(&format_bytes("%6d", &[Arg::I(thread_num as i32 as i64)]));
            }
            highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
            let used_sub_solver = if k == 0 { &mip_used_sub_solver } else { &submip_used_sub_solver };
            let rec = if k == 0 { &profiling.record } else { &profiling.submip_record };
            let mut total_pct = vec![0.0; num_threads_used as usize];
            for ix in K_FROM_SUB_SOLVER as usize + 1..K_TO_SUB_SOLVER as usize {
                if !used_sub_solver[ix] {
                    continue;
                }
                let mut ss = format_bytes("%-21s", &[Arg::S(&name[ix])]);
                for thread_ix in 0..num_threads_used as usize {
                    let thread_num = used_thread[thread_ix] as usize;
                    let ideal_time = if k == 0 { mip_time } else { profiling.record[thread_num].run_time[K_SUB_SOLVER_SUB_MIP as usize] };
                    let num_call = rec[thread_num].num_call[ix];
                    let run_time = rec[thread_num].run_time[ix];
                    if num_call != 0 && ideal_time > 0.0 {
                        let pct = 1e2 * run_time / ideal_time;
                        total_pct[thread_ix] += pct;
                        ss.extend_from_slice(&format_bytes(" %5.1f", &[Arg::F(pct)]));
                    } else {
                        ss.extend_from_slice(b"      ");
                    }
                }
                highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
            }
            hrule();
            let mut ss: Vec<u8> = b"Total                ".to_vec();
            for thread_ix in 0..num_threads_used as usize {
                if total_pct[thread_ix] != 0.0 {
                    ss.extend_from_slice(&format_bytes(" %5.1f", &[Arg::F(total_pct[thread_ix])]));
                } else {
                    ss.extend_from_slice(b"      ");
                }
            }
            highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
            hrule();
        }
    }
}
