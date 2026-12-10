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
//! `deleteBasisRows`). Stage 8e adds the rest: `formStandardFormLp`,
//! `getBasicVariablesInterface`, `basisSolveInterface`, the ray interfaces,
//! the IIS interface (`getIisInterfaceReturn`, `getIisInterface`,
//! `elasticityFilterReturn`, `elasticityFilter`, `extractIis`),
//! `HighsIllConditioning::clear`, `computeIllConditioning` with
//! `formIllConditioningLp0`/`1`, `returnFromLexicographicOptimization` and
//! `multiobjectiveSolve` (the file's static `comparison` is the sort's
//! order).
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
use crate::lp_data::highs_solution::{check_clean_node_basis, get_kkt_failures_model, lp_kkt_check, report_kkt_failures};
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

// Stage 8e
use crate::io::highs_io::{highs_bool_to_string, highs_format_to_string};
use crate::lp_data::highs::{put, put_all};
use crate::lp_data::highs_iis::*;
use crate::lp_data::highs_options::{HighsOptions, K_SIMPLEX_STRING};
use crate::lp_data::highs_solution::form_simplex_lp_basis_and_factor;
use crate::lp_data::hstruct::{HighsIllConditioning, HighsIllConditioningRecord, HighsSolution};
use crate::model::highs_hessian::HighsHessian;
use crate::simplex::hekk::HEkk;
use crate::simplex::simplex_const::K_NO_RAY_INDEX;
use crate::util::hvector::HVector;
use crate::lp_data::highs_lp::HighsLp;

/// `HighsIllConditioning::clear()`.
impl HighsIllConditioning {
    pub fn clear(&mut self) {
        self.record.clear();
    }
}

/// Bytes of the concatenated parts (`std::string` concatenation).
fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// Port only (H55): whether the `HEkk` instance's basic variables are
/// distinct variables whose nonbasic flags are clear.
fn ekk_basis_consistent(e: &HEkk) -> bool {
    let b = &e.basis_;
    let mut seen = vec![false; b.nonbasic_flag_.len()];
    b.basic_index_.iter().all(|&v| {
        let v = v as usize;
        v < seen.len() && b.nonbasic_flag_[v] == 0 && !std::mem::replace(&mut seen[v], true)
    })
}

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

    /// `formStandardFormLp()`: the incumbent LP as `min c^T x` subject to
    /// `A x = b`, `x >= 0`, with the offset, the costs and the right-hand
    /// side in the `standard_form_*` members. A free row is skipped (the
    /// original asserts there is none).
    pub(crate) fn form_standard_form_lp(&mut self) -> HighsStatus {
        self.clear_standard_form_lp();
        let lp = &mut self.model_.lp_;
        // Ensure that the incumbent LP and standard form LP matrices are
        // rowwise
        lp.a_matrix_.ensure_rowwise();
        let lp = &self.model_.lp_;
        let matrix = &lp.a_matrix_;
        // Original rows are processed before columns, so that any original
        // boxed rows can be transformed to pairs of one-sided rows,
        // requiring the standard form matrix to be row-wise. The original
        // columns are assumed to come before any new columns, so their
        // costs (as a minimization) must be defined befor costs of new
        // columns.
        // Determine the objective scaling, and apply it to any offset
        let sense = lp.sense_ as HighsInt;
        let sense_f = sense as f64;
        self.standard_form_offset_ = sense_f * lp.offset_;
        for i_col in 0..u(lp.num_col_) {
            self.standard_form_cost_.push(sense_f * lp.col_cost_[i_col]);
        }
        self.standard_form_matrix_.format_ = MatrixFormat::Rowwise;
        self.standard_form_matrix_.num_col_ = lp.num_col_;
        // Create a HighsSparseMatrix instance to store rows extracted from
        // the original constraint matrix
        let local_row_min_nnz = cxx::max(lp.num_col_, 2 as HighsInt);
        let mut local_row = HighsSparseMatrix::new();
        local_row.ensure_rowwise();
        local_row.num_row_ = 1;
        local_row.num_col_ = lp.num_col_;
        local_row.index_.resize(u(local_row_min_nnz), 0);
        local_row.value_.resize(u(local_row_min_nnz), 0.0);
        local_row.start_.resize(2, 0);
        local_row.start_[0] = 0;
        let mut num_fixed_row: HighsInt = 0;
        let mut num_boxed_row: HighsInt = 0;
        let mut num_lower_row: HighsInt = 0;
        let mut num_upper_row: HighsInt = 0;
        let mut num_free_row: HighsInt = 0;
        let mut num_fixed_col: HighsInt = 0;
        let mut num_boxed_col: HighsInt = 0;
        let mut num_lower_col: HighsInt = 0;
        let mut num_upper_col: HighsInt = 0;
        let mut num_free_col: HighsInt = 0;
        let mut slack_ix: Vec<HighsInt> = Vec::new();
        // getRow into local_row (its num_nz is local_row.start_[1])
        let get_row = |i_row: HighsInt, local_row: &mut HighsSparseMatrix| {
            let mut num_nz: HighsInt = 0;
            matrix.get_row(i_row, &mut num_nz, &mut local_row.index_, &mut local_row.value_);
            local_row.start_[1] = num_nz;
        };
        for i_row in 0..lp.num_row_ {
            let lower = lp.row_lower_[u(i_row)];
            let upper = lp.row_upper_[u(i_row)];
            if lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF {
                // (assert(0 == 1): compiled out)
                // Free row
                num_free_row += 1;
                continue;
            }
            if lower == upper {
                // Equality row
                num_fixed_row += 1;
                get_row(i_row, &mut local_row);
                self.standard_form_matrix_.add_rows(&local_row, None);
                self.standard_form_rhs_.push(upper);
                continue;
            } else if lower <= -K_HIGHS_INF {
                // Upper bounded row, so record the slack
                num_upper_row += 1;
                let standard_form_row = self.standard_form_rhs_.len() as HighsInt;
                slack_ix.push(standard_form_row + 1);
                get_row(i_row, &mut local_row);
                self.standard_form_matrix_.add_rows(&local_row, None);
                self.standard_form_rhs_.push(upper);
            } else if upper >= K_HIGHS_INF {
                // Lower bounded row, so record the slack
                num_lower_row += 1;
                let standard_form_row = self.standard_form_rhs_.len() as HighsInt;
                slack_ix.push(-(standard_form_row + 1));
                get_row(i_row, &mut local_row);
                self.standard_form_matrix_.add_rows(&local_row, None);
                self.standard_form_rhs_.push(lower);
            } else {
                // Boxed row, so record the lower slack
                num_boxed_row += 1;
                let mut standard_form_row = self.standard_form_rhs_.len() as HighsInt;
                slack_ix.push(-(standard_form_row + 1));
                get_row(i_row, &mut local_row);
                self.standard_form_matrix_.add_rows(&local_row, None);
                self.standard_form_rhs_.push(lower);
                // .. and upper slack, adding a copy of the row
                standard_form_row = self.standard_form_rhs_.len() as HighsInt;
                slack_ix.push(standard_form_row + 1);
                self.standard_form_matrix_.add_rows(&local_row, None);
                self.standard_form_rhs_.push(upper);
            }
        }
        // Add rows corresponding to boxed columns
        for i_col in 0..lp.num_col_ {
            let lower = lp.col_lower_[u(i_col)];
            let upper = lp.col_upper_[u(i_col)];
            if lower > -K_HIGHS_INF && upper < K_HIGHS_INF {
                // Boxed column
                //
                // x will be replaced by x = l + X (below) with X >= 0
                //
                // Introduce variable s >= 0 so that (with x >= l still)
                //
                // x = u - s => x + s = u
                self.standard_form_cost_.push(0.0);
                self.standard_form_matrix_.num_col_ += 1;
                local_row.num_col_ += 1;
                local_row.index_[0] = i_col;
                local_row.index_[1] = self.standard_form_matrix_.num_col_ - 1;
                local_row.value_[0] = 1.0;
                local_row.value_[1] = 1.0;
                local_row.start_[1] = 2;
                self.standard_form_matrix_.add_rows(&local_row, None);
                self.standard_form_rhs_.push(upper);
            }
        }
        // Finished with both matrices, row-wise, so ensure that the
        // incumbent matrix leaves col-wise, and that the standard form
        // matrix is col-wise so RHS shifts can be applied and more columns
        // can be added
        self.model_.lp_.a_matrix_.ensure_colwise();
        self.standard_form_matrix_.ensure_colwise();
        let lp = &self.model_.lp_;
        let sf = &mut self.standard_form_matrix_;
        let rhs = &mut self.standard_form_rhs_;
        // Work through the columns, ensuring that all have non-negativity
        // bounds
        for i_col in 0..u(lp.num_col_) {
            let cost = sense_f * lp.col_cost_[i_col];
            let lower = lp.col_lower_[i_col];
            let upper = lp.col_upper_[i_col];
            if lower > -K_HIGHS_INF {
                // Finite lower bound
                if upper < K_HIGHS_INF {
                    if lower == upper {
                        // Fixed column
                        num_fixed_col += 1;
                    } else {
                        // Boxed column
                        num_boxed_col += 1;
                    }
                } else {
                    // Lower column
                    num_lower_col += 1;
                }
                if lower != 0.0 {
                    // x >= l, so shift x-l = X >= 0, giving x = X + l
                    //
                    // Cost contribution c(X+l) = cX + cl
                    self.standard_form_offset_ += cost * lower;
                    // Constraint contribution a(X+l) = aX + al
                    for i_el in sf.start_[i_col]..sf.start_[i_col + 1] {
                        let i_el = u(i_el);
                        rhs[u(sf.index_[i_el])] -= sf.value_[i_el] * lower;
                    }
                }
            } else if upper < K_HIGHS_INF {
                // Upper column
                num_upper_col += 1;
                // Have to operate even if u=0, since cost and column values
                // are negated
                //
                // x <= u, so shift u-x = X >= 0, giving x = u - X
                //
                // Cost contribution c(u-X) = cu - cX
                self.standard_form_offset_ += cost * upper;
                self.standard_form_cost_[i_col] = -cost;
                // Constraint contribution a(u-X) = -aX + au
                for i_el in sf.start_[i_col]..sf.start_[i_col + 1] {
                    let i_el = u(i_el);
                    rhs[u(sf.index_[i_el])] -= sf.value_[i_el] * upper;
                    sf.value_[i_el] = -sf.value_[i_el];
                }
            } else {
                // Free column
                num_free_col += 1;
                // Represent as x = x+ - x-
                //
                // where original column is now x+ >= 0
                //
                // and x- >= 0 has negation of its cost and matrix column
                self.standard_form_cost_.push(-cost);
                for i_el in sf.start_[i_col]..sf.start_[i_col + 1] {
                    let i_el = u(i_el);
                    let index = sf.index_[i_el];
                    sf.index_.push(index);
                    let value = -sf.value_[i_el];
                    sf.value_.push(value);
                }
                let len = sf.index_.len() as HighsInt;
                sf.start_.push(len);
            }
        }
        // Now add the slack variables
        for &i_row in &slack_ix {
            self.standard_form_cost_.push(0.0);
            if i_row > 0 {
                sf.index_.push(i_row - 1);
                sf.value_.push(1.0);
            } else {
                sf.index_.push(-i_row - 1);
                sf.value_.push(-1.0);
            }
            let len = sf.index_.len() as HighsInt;
            sf.start_.push(len);
        }
        // Now set correct values for the dimensions of
        // this->standard_form_matrix_
        sf.num_col_ = self.standard_form_cost_.len() as i32 as HighsInt;
        sf.num_row_ = self.standard_form_rhs_.len() as i32 as HighsInt;
        self.standard_form_valid_ = true;
        highs_log_user(
            &self.options_.borrow().log_options,
            HighsLogType::Info,
            "Standard form LP obtained for LP with (free / lower / upper / boxed / fixed) variables (%d / %d / %d / %d / %d) and constraints (%d / %d / %d / %d / %d) \n",
            &[
                Arg::I(num_free_col as i32 as i64),
                Arg::I(num_lower_col as i32 as i64),
                Arg::I(num_upper_col as i32 as i64),
                Arg::I(num_boxed_col as i32 as i64),
                Arg::I(num_fixed_col as i32 as i64),
                Arg::I(num_free_row as i32 as i64),
                Arg::I(num_lower_row as i32 as i64),
                Arg::I(num_upper_row as i32 as i64),
                Arg::I(num_boxed_row as i32 as i64),
                Arg::I(num_fixed_row as i32 as i64),
            ],
        );
        HighsStatus::Ok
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
        let mut local_lower = read_array(lower, u(num_bounds), what);
        let mut local_upper = read_array(upper, u(num_bounds), what);
        // LP embedding submits strictly ascending sets. Keep sorting for
        // arbitrary order and repeated indices as in the public API.
        if index_collection.is_set_
            && index_collection.set_[..u(index_collection.set_num_entries_)]
                .windows(2).any(|pair| pair[0] >= pair[1])
        {
            let lower = local_lower.clone();
            let upper = local_upper.clone();
            crate::util::highs_sort::sort_set_data(
                index_collection.set_num_entries_,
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

    /// `getBasicVariablesInterface(basic_variables)`: forms an invert for
    /// the current basis if there is none (`formSimplexLpBasisAndFactor`
    /// with `only_from_known_basis`), then writes the basic variables
    /// (columns as their index, rows as `-(1 + row)`).
    pub(crate) fn get_basic_variables_interface(&mut self, basic_variables: &mut [HighsInt]) -> HighsStatus {
        let mut return_status = HighsStatus::Ok;
        let num_row = self.model_.lp_.num_row_;
        let num_col = self.model_.lp_.num_col_;
        // For an LP with no rows the solution is vacuous
        if num_row == 0 {
            return return_status;
        }
        if !self.basis_.valid {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "getBasicVariables called without a HiGHS basis\n", &[]);
            return HighsStatus::Error;
        }
        if !self.ekk_instance_.status_.has_invert {
            // The LP has no invert to use, so have to set one up, but only
            // for the current basis, so return_value is the rank deficiency.
            let call_status = {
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
                let only_from_known_basis = true;
                form_simplex_lp_basis_and_factor(&mut solver_object, only_from_known_basis)
            };
            return_status = interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "formSimplexLpBasisAndFactor");
            if return_status != HighsStatus::Ok {
                // (Port only: a failed factorization of a singular basis
                // leaves the HEkk basis inconsistent, H55)
                if self.ekk_instance_.status_.has_basis && !ekk_basis_consistent(&self.ekk_instance_) {
                    ub::note("H55: formSimplexLpBasisAndFactor leaves the HEkk basis inconsistent");
                }
                return return_status;
            }
        }
        // (has_invert: asserted)
        let basic_index = &self.ekk_instance_.basis_.basic_index_;
        if basic_index.len() < u(num_row) {
            ub::note("getBasicVariables reads past the HEkk instance's basic variables");
            return return_status;
        }
        let what = "getBasicVariables writes past the end of basic_variables";
        for row in 0..u(num_row) {
            let var = basic_index[row];
            let v = if var < num_col { var } else { -(1 + var - num_col) };
            put(basic_variables, row, v, what);
        }
        return_status
    }

    /// `basisSolveInterface(rhs, solution_vector, solution_num_nz,
    /// solution_indices, transpose)`: FTRAN (or BTRAN) of `rhs` with the
    /// invert, in the unscaled space of the incumbent LP. When
    /// `solution_indices` is given, `solution_num_nz` must be too (the
    /// original writes through it); and the original's branch for a
    /// solution with unknown nonzeros (a count above `num_row`, which the
    /// solves never leave) would write through a null pointer.
    pub(crate) fn basis_solve_interface(
        &mut self,
        rhs: &[f64],
        solution_vector: &mut [f64],
        solution_num_nz: Option<&mut HighsInt>,
        solution_indices: Option<&mut [HighsInt]>,
        transpose: bool,
    ) -> HighsStatus {
        let return_status = HighsStatus::Ok;
        let num_row = self.model_.lp_.num_row_;
        // For an LP with no rows the solution is vacuous
        if num_row == 0 {
            return return_status;
        }
        // EKK must have an INVERT, but simplex NLA may need the pointer to
        // its LP to be refreshed so that it can use its scale factors
        // Reset the simplex NLA LP and scale pointers for the unscaled LP
        self.ekk_instance_.set_nla_pointers_for_lp_and_scale_with(&self.model_.lp_);
        if self.ekk_instance_.basis_.basic_index_.len() < u(num_row) {
            ub::note("basisSolveInterface: an invert of another dimension than the LP");
            return return_status;
        }
        // Set up solve vector with suitably scaled RHS
        let mut solve_vector = HVector::default();
        solve_vector.setup(num_row);
        solve_vector.clear();
        let mut rhs_num_nz: HighsInt = 0;
        for i_row in 0..u(num_row) {
            if rhs[i_row] != 0.0 {
                solve_vector.index[u(rhs_num_nz)] = i_row as HighsInt;
                rhs_num_nz += 1;
                solve_vector.array[i_row] = rhs[i_row];
            }
        }
        solve_vector.count = rhs_num_nz;
        //
        // Note that solve_vector.count is just used to determine whether
        // hyper-sparse solves should be used. The indices of the nonzeros
        // in the solution are always accumulated. There's no switch (such
        // as setting solve_vector.count = num_row+1) to not do this.
        //
        // Get expected_density from analysis during simplex solve.
        let expected_density = 1.0;
        {
            let ekk = &self.ekk_instance_;
            let lp = &self.model_.lp_;
            if transpose {
                ekk.simplex_nla_.btran(lp, &ekk.basis_.basic_index_, &mut solve_vector, expected_density, ekk.factor_clock());
            } else {
                ekk.simplex_nla_.ftran(lp, &ekk.basis_.basic_index_, &mut solve_vector, expected_density, ekk.factor_clock());
            }
        }
        let what = "basisSolveInterface writes past the end of an output array";
        let nr = u(num_row);
        if solution_vector.len() < nr {
            ub::note(what);
        }
        // Extract the solution
        match solution_indices {
            None => {
                // Nonzeros in the solution not required
                if solve_vector.count > num_row {
                    // Solution nonzeros not known
                    for i_row in 0..nr {
                        put(solution_vector, i_row, solve_vector.array[i_row], what);
                    }
                } else {
                    // Solution nonzeros are known
                    for i_row in 0..nr {
                        put(solution_vector, i_row, 0.0, what);
                    }
                    for i_x in 0..u(solve_vector.count) {
                        let i_row = u(solve_vector.index[i_x]);
                        put(solution_vector, i_row, solve_vector.array[i_row], what);
                    }
                }
            }
            Some(solution_indices) => {
                // Nonzeros in the solution are required
                if solve_vector.count > num_row {
                    // Solution nonzeros not known: the original sets the
                    // pointer solution_num_nz to null and writes through it
                    ub::note("basisSolveInterface writes through a null solution_num_nz");
                } else {
                    // Solution nonzeros are known
                    for i_row in 0..nr {
                        put(solution_vector, i_row, 0.0, what);
                    }
                    for i_x in 0..u(solve_vector.count) {
                        let i_row = u(solve_vector.index[i_x]);
                        put(solution_vector, i_row, solve_vector.array[i_row], what);
                        put(solution_indices, i_x, i_row as HighsInt, what);
                    }
                    match solution_num_nz {
                        Some(n) => *n = solve_vector.count,
                        None => ub::note("basisSolveInterface writes through a null solution_num_nz"),
                    }
                }
            }
        }
        HighsStatus::Ok
    }

    /// `zeroIterationCounts()`.
    pub(crate) fn zero_iteration_counts(&mut self) {
        self.info_.simplex_iteration_count = 0;
        self.info_.ipm_iteration_count = 0;
        self.info_.crossover_iteration_count = 0;
        self.info_.pdlp_iteration_count = 0;
        self.info_.qp_iteration_count = 0;
    }

    /// `getDualRayInterface(has_dual_ray, dual_ray_value)`: copies the
    /// known dual ray, or computes it from its record with the invert; with
    /// neither (and a model that is not optimal), first solves the
    /// feasibility problem (zero costs, no Hessian, relaxation, presolve
    /// off, simplex, no "unbounded or infeasible") with `run`, then
    /// restores the costs, the Hessian and the options.
    pub(crate) fn get_dual_ray_interface(&mut self, has_dual_ray: &mut bool, mut dual_ray_value: Option<&mut [f64]>) -> HighsStatus {
        let mut return_status = HighsStatus::Ok;
        let num_row = self.model_.lp_.num_row_;
        // For an LP with no rows the dual ray is vacuous
        if num_row == 0 {
            return return_status;
        }
        let mut has_invert = self.ekk_instance_.status_.has_invert;
        if !self.ekk_instance_.ray_records_set_ {
            ub::note("getDualRay reads the uninitialised dual ray record");
        }
        *has_dual_ray = self.ekk_instance_.dual_ray_record_.index != K_NO_RAY_INDEX;

        // Declare identifiers to save column costs, integrality, any
        // Hessian and the presolve setting, and a flag to know when they
        // should be recovered
        let col_cost: Vec<f64>;
        let mut hessian = HighsHessian::new();
        let mut solve_feasibility_problem = false;
        let is_qp = self.model_.is_qp();
        let opt_rc = self.options_.clone();

        if let Some(dual_ray_value) = dual_ray_value.as_deref_mut() {
            // User wants a dual ray whatever
            if !*has_dual_ray || !has_invert {
                // No dual ray is known, or no INVERT to compute it
                //
                // No point in trying to get a dual ray if the model status
                // is optimal
                if self.model_status_ == HighsModelStatus::Optimal {
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Model status is optimal, so no dual ray is available\n", &[]);
                    return return_status;
                }
                highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Solving LP to try to compute dual ray\n", &[]);
                // Save the column costs, any Hessian, the relaxation,
                // presolve and solver settings, so that the feasibility
                // problem is solved to yield a basic solution
                col_cost = self.model_.lp_.col_cost_.clone();
                if is_qp {
                    hessian = self.model_.hessian_.clone();
                }
                solve_feasibility_problem = true;
                // Zero the costs and Hessian
                let num_col = self.model_.lp_.num_col_;
                let zero_costs: Vec<f64> = vec![0.0; u(num_col)];
                // Take a copy of the primal ray record, since this will be
                // cleared by calling changeColsCost
                let primal_ray_record = self.ekk_instance_.primal_ray_record_.get_ray_record();
                let _status = self.change_cols_cost_by_range(0, num_col - 1, Some(&zero_costs));
                // (kOk: asserted.)
                // Reinstate the primal ray record
                self.ekk_instance_.primal_ray_record_.set_ray_record(&primal_ray_record);
                if is_qp {
                    let zero_hessian = HighsHessian::new();
                    self.pass_hessian(zero_hessian);
                }
                //
                let mut options_undo = OptionsUndo::default();
                {
                    let mut o = opt_rc.borrow_mut();
                    options_undo.set(&mut o, |o| &mut o.solve_relaxation, true);
                    options_undo.set(&mut o, |o| &mut o.presolve, K_HIGHS_OFF_STRING.to_string());
                    options_undo.set(&mut o, |o| &mut o.solver, K_SIMPLEX_STRING.to_string());
                    options_undo.set(&mut o, |o| &mut o.allow_unbounded_or_infeasible, false);
                }
                let call_status = self.run();
                // Restore the column costs, any Hessian, the relaxation,
                // presolve and solver settings
                options_undo.reset(&mut opt_rc.borrow_mut());

                self.model_.lp_.col_cost_ = col_cost;
                if is_qp {
                    self.model_.hessian_ = hessian;
                }
                if call_status != HighsStatus::Ok {
                    return_status = call_status;
                }
                *has_dual_ray = self.ekk_instance_.dual_ray_record_.index != K_NO_RAY_INDEX;
                has_invert = self.ekk_instance_.status_.has_invert;
                // (has_invert: asserted)
            }
            if *has_dual_ray {
                if !self.ekk_instance_.dual_ray_record_.value.is_empty() {
                    // Dual ray is already computed
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Copying known dual ray\n", &[]);
                    let value = &self.ekk_instance_.dual_ray_record_.value;
                    if value.len() < u(num_row) {
                        ub::note("getDualRay reads past the known dual ray");
                    }
                    let k = u(num_row).min(value.len());
                    put_all(dual_ray_value, &value[..k], "getDualRay writes past the end of dual_ray_value");
                } else if has_invert {
                    // Dual ray is known and can be calculated
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Solving linear system to compute dual ray\n", &[]);
                    let i_row = self.ekk_instance_.dual_ray_record_.index;
                    let mut rhs: Vec<f64> = vec![0.0; u(num_row)];
                    if i_row < 0 || i_row >= num_row {
                        ub::note("getDualRay: a dual ray record outside the rows");
                        return return_status;
                    }
                    rhs[u(i_row)] = self.ekk_instance_.dual_ray_record_.sign as f64;
                    self.basis_solve_interface(&rhs, dual_ray_value, None, None, true);
                    // Now save the dual ray itself
                    let n = u(num_row).min(dual_ray_value.len());
                    let mut saved: Vec<f64> = vec![0.0; u(num_row)];
                    saved[..n].copy_from_slice(&dual_ray_value[..n]);
                    self.ekk_instance_.dual_ray_record_.value = saved;
                } else {
                    // Dual ray is known but cannot be calculated
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "No LP invertible representation to compute dual ray\n", &[]);
                    return_status = HighsStatus::Error;
                }
            } else {
                highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "No dual ray found\n", &[]);
                return_status = HighsStatus::Ok;
            }
        }
        if solve_feasibility_problem {
            // Feasibility problem has been solved, so any objective-related
            // information has been lost. Reverting the objective function
            // via Highs calls clears info_, so better to just copy the data
            // directly and set the info_ entries that are no longer valid
            //
            // The relaxation for an infeasible MIP may be feasible - so no
            // ray is generated - so make sure (#2415) that the primal
            // solution status is reset
            self.info_.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
            // Modify the objective-related information
            self.info_.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
            self.info_.objective_function_value = 0.0;
            self.info_.invalidate_dual_kkt();
            if *has_dual_ray {
                // (Primal infeasibilities and an infeasible model status:
                // asserted.)
            } else {
                // If someone has tried to get a dual ray for a feasible
                // problem - or if the relaxation is feasible - then any
                // model and primal KKT status of the original model has
                // been lost
                self.info_.invalidate_primal_kkt();
                self.model_status_ = HighsModelStatus::Notset;
            }
        }
        return_status
    }

    /// `getPrimalRayInterface(has_primal_ray, primal_ray_value)`: copies
    /// the known primal ray, or computes it from its record (the pivotal
    /// column, FTRAN'd and scattered over the basic columns); with neither
    /// (and a model that is not optimal), first solves with `run`
    /// (relaxation, presolve off, simplex, no "unbounded or infeasible").
    pub(crate) fn get_primal_ray_interface(&mut self, has_primal_ray: &mut bool, mut primal_ray_value: Option<&mut [f64]>) -> HighsStatus {
        let mut return_status = HighsStatus::Ok;
        let num_row = self.model_.lp_.num_row_;
        let num_col = self.model_.lp_.num_col_;
        let opt_rc = self.options_.clone();
        // For an LP with no rows the primal ray is vacuous
        if num_row == 0 {
            return return_status;
        }
        if self.model_.is_qp() {
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Cannot find primal ray for unbounded QP\n", &[]);
            return HighsStatus::Error;
        }
        let mut has_invert = self.ekk_instance_.status_.has_invert;
        if !self.ekk_instance_.ray_records_set_ {
            ub::note("getPrimalRay reads the uninitialised primal ray record");
        }
        *has_primal_ray = self.ekk_instance_.primal_ray_record_.index != K_NO_RAY_INDEX;

        let mut solve_unboundedness_problem = false;

        if let Some(primal_ray_value) = primal_ray_value.as_deref_mut() {
            // User wants a primal ray whatever
            if !*has_primal_ray || !has_invert {
                // No primal ray is known, or no INVERT to compute it
                //
                // No point in trying to get a primal ray if the model
                // status is optimal
                if self.model_status_ == HighsModelStatus::Optimal {
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Model status is optimal, so no primal ray is available\n", &[]);
                    return return_status;
                }
                highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Solving LP to try to compute primal ray\n", &[]);
                solve_unboundedness_problem = true;
                let mut options_undo = OptionsUndo::default();
                {
                    let mut o = opt_rc.borrow_mut();
                    options_undo.set(&mut o, |o| &mut o.solve_relaxation, true);
                    options_undo.set(&mut o, |o| &mut o.presolve, K_HIGHS_OFF_STRING.to_string());
                    options_undo.set(&mut o, |o| &mut o.solver, K_SIMPLEX_STRING.to_string());
                    options_undo.set(&mut o, |o| &mut o.allow_unbounded_or_infeasible, false);
                }
                let call_status = self.run();
                // Restore the relaxation, presolve and solver settings
                options_undo.reset(&mut opt_rc.borrow_mut());
                if call_status != HighsStatus::Ok {
                    return_status = call_status;
                }
                *has_primal_ray = self.ekk_instance_.primal_ray_record_.index != K_NO_RAY_INDEX;
                has_invert = self.ekk_instance_.status_.has_invert;
                // (has_invert: asserted)
            }
            if *has_primal_ray {
                let what = "getPrimalRay writes past the end of primal_ray_value";
                if !self.ekk_instance_.primal_ray_record_.value.is_empty() {
                    // Primal ray is already computed
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Copying known primal ray\n", &[]);
                    let value = &self.ekk_instance_.primal_ray_record_.value;
                    if value.len() < u(num_col) {
                        ub::note("getPrimalRay reads past the known primal ray");
                    }
                    let k = u(num_col).min(value.len());
                    put_all(primal_ray_value, &value[..k], what);
                    return return_status;
                } else if has_invert {
                    // Primal ray is known and can be calculated
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Solving linear system to compute primal ray\n", &[]);
                    let col = self.ekk_instance_.primal_ray_record_.index;
                    // (The column is nonbasic: asserted.)
                    if col < 0 || col >= num_col + num_row {
                        ub::note("getPrimalRay: a primal ray record outside the variables");
                        return return_status;
                    }
                    // Get this pivotal column
                    let mut rhs: Vec<f64> = vec![0.0; u(num_row)];
                    let mut column: Vec<f64> = vec![0.0; u(num_row)];
                    self.model_.lp_.ensure_colwise();
                    let primal_ray_sign = self.ekk_instance_.primal_ray_record_.sign;
                    {
                        let lp = &self.model_.lp_;
                        if col < num_col {
                            let c = u(col);
                            for i_el in lp.a_matrix_.start_[c]..lp.a_matrix_.start_[c + 1] {
                                let i_el = u(i_el);
                                rhs[u(lp.a_matrix_.index_[i_el])] = primal_ray_sign as f64 * lp.a_matrix_.value_[i_el];
                            }
                        } else {
                            rhs[u(col - num_col)] = primal_ray_sign as f64;
                        }
                    }
                    self.basis_solve_interface(&rhs, &mut column, None, None, false);
                    // Now zero primal_ray_value and scatter the column
                    // according to the basic variables.
                    for i_col in 0..u(num_col) {
                        put(primal_ray_value, i_col, 0.0, what);
                    }
                    for i_row in 0..u(num_row) {
                        let i_col = self.ekk_instance_.basis_.basic_index_[i_row];
                        if i_col < num_col {
                            put(primal_ray_value, u(i_col), column[i_row], what);
                        }
                    }
                    if col < num_col {
                        put(primal_ray_value, u(col), -primal_ray_sign as f64, what);
                    }
                    // Now save the primal ray itself
                    let n = u(num_col).min(primal_ray_value.len());
                    let mut saved: Vec<f64> = vec![0.0; u(num_col)];
                    saved[..n].copy_from_slice(&primal_ray_value[..n]);
                    self.ekk_instance_.primal_ray_record_.value = saved;
                }
            } else {
                highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "No primal ray found\n", &[]);
                return_status = HighsStatus::Ok;
            }
        }
        let is_mip = self.model_.is_mip();
        if solve_unboundedness_problem {
            if is_mip {
                // Unboundedness LP has been solved, but that will give dual
                // solution status kInfeasible which, for a MIP is not
                // correct
                self.info_.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
                self.info_.invalidate_dual_kkt();
            }
            // (With a primal ray: dual infeasibilities and an unbounded
            // model status, asserted.)
        }
        return_status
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

    /// `getIisInterfaceReturn(return_status, original_options,
    /// original_callback_active)`: restores the options and the callbacks,
    /// forms and checks the IIS LP, sets the IIS statuses and reports.
    /// `original` is `None` where the original passes the object's own
    /// `options_` and `callback_.active` (its assignment is then a
    /// self-assignment, which `HighsOptions::operator=` skips).
    pub(crate) fn get_iis_interface_return(&mut self, return_status: HighsStatus, original: Option<(&HighsOptions, &[bool])>) -> HighsStatus {
        let opt_rc = self.options_.clone();
        // Restore options and callbacks
        let original_callback_active: Vec<bool> = match original {
            Some((original_options, active)) => {
                opt_rc.borrow_mut().assign(original_options);
                active.to_vec()
            }
            None => self.callback_.borrow().active.clone(),
        };
        let original_options: HighsOptions = match original {
            Some((o, _)) => o.clone(),
            None => opt_rc.borrow().clone(),
        };
        for i in K_CALLBACK_MIN..=K_CALLBACK_MAX {
            if original_callback_active[i as usize] {
                self.start_callback(i);
            }
        }

        // Exit early if there was an error
        if return_status == HighsStatus::Error {
            // Report final results
            self.iis_.report_final(&original_options);
            return return_status;
        }
        // (valid_: asserted)

        // A valid HighsIis instance is one for which the information is
        // known to be correct
        //
        // In the case of a system that's feasible this will give empty
        // HighsIis::col_index_ and HighsIis::row_index_
        //
        // If the system is infeasible, then it's possible that only an IS
        // (not an IIS) has been formed. This will be identified by the
        // HighsIis::col_bound_ and HighsIis::row_bound_ of the columns and
        // rows in HighsIis::col_index_ and HighsIis::row_index_ being
        // kIisStatusMaybeInConflict, rather than kIisStatusInConflict
        //
        // The columns and rows not in HighsIis::col_index_ and
        // HighsIis::row_index_ have HighsIis::col_bound_ and
        // HighsIis::row_bound_ values set to kIisStatusNotInConflict

        // If the IIS process has identified infeasibility, then set
        if self.iis_.status_ >= K_IIS_MODEL_STATUS_TIME_LIMIT {
            self.model_status_ = HighsModelStatus::Infeasible;
        }

        let has_is = !self.iis_.col_index_.is_empty() || !self.iis_.row_index_.is_empty();

        let mut opts: HighsOptions = opt_rc.borrow().clone();
        opts.time_limit = K_HIGHS_INF;
        opts.simplex_iteration_limit = K_HIGHS_I_INF;
        opts.objective_bound = K_HIGHS_INF;

        if has_is {
            // Construct the HighsIis LP
            self.iis_.set_lp(&self.model_.lp_);
            // Check that the LP data are OK (correspond to original model
            // reduced to HighsIis col/row and bound data).
            let lp_data_ok = self.iis_.lp_data_ok(&self.model_.lp_, &opts);
            if !lp_data_ok {
                // Report final results
                self.iis_.report_final(&original_options);
                return HighsStatus::Error;
            }
            // Check that the HighsIis LP has the property of being
            // infeasible and, if a true IIS is claimed, optimal/unbounded if
            // any bound is relaxed
            let lp_ok = self.iis_.lp_ok(&opts);
            if !lp_ok {
                // If we fail to prove infeasibility mark candidate set as
                // invalid and return with a warning
                self.iis_.valid_ = false;
                if self.iis_.status_ != K_IIS_MODEL_STATUS_TIME_LIMIT {
                    self.iis_.status_ = K_IIS_MODEL_STATUS_UNKNOWN;
                }
                // Report final results
                self.iis_.report_final(&original_options);
                return HighsStatus::Warning;
            }
        } else {
            // (A status of at most kIisModelStatusReducible and no bounds:
            // asserted.)
        }
        // Construct the ISS status vectors for cols and rows of original
        // model
        self.iis_.set_status(&self.model_.lp_);
        // Check consistency of the col/row_index_ and col/row_status_
        let index_status_ok = self.iis_.index_status_ok(&self.model_.lp_);
        if !index_status_ok {
            self.iis_.report_final(&original_options);
            return HighsStatus::Error;
        }

        // Report final results
        self.iis_.report_final(&original_options);
        return_status
    }

    /// `getIisInterface()`: the IIS of the incumbent model, by the trivial
    /// tests, the row value bounds, a re-solve to establish infeasibility,
    /// the elasticity filter and the deletion filter, as the option
    /// `iis_strategy` asks.
    pub(crate) fn get_iis_interface(&mut self) -> HighsStatus {
        let opt_rc = self.options_.clone();
        if self.model_status_ == HighsModelStatus::Optimal || self.model_status_ == HighsModelStatus::Unbounded {
            // Strange to call getIis for a model that's known to be feasible
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Calling Highs::getIis for a model that is known to be feasible\n", &[]);
            self.iis_.clear();
            // No IIS exists, so validate the empty HighsIis instance
            self.iis_.valid_ = true;
            self.iis_.status_ = K_IIS_MODEL_STATUS_FEASIBLE;
            return self.get_iis_interface_return(HighsStatus::Ok, None);
        }
        // Early exit for existing valid IIS
        if self.iis_.valid_ {
            return self.get_iis_interface_return(HighsStatus::Ok, None);
        }
        // Clear IIS
        self.iis_.clear();
        // Check for trivial IIS: empty infeasible row or inconsistent bounds
        if self.iis_.trivial(&self.model_.lp_, &opt_rc.borrow()) {
            return self.get_iis_interface_return(HighsStatus::Ok, None);
        }
        let num_row = self.model_.lp_.num_row_;
        if num_row == 0 {
            // For an LP with no rows, the only scope for infeasibility is
            // inconsistent columns bounds - which has already been assessed,
            // so validate the empty HighsIis instance
            self.iis_.valid_ = true;
            return self.get_iis_interface_return(HighsStatus::Ok, None);
        }
        // Look for infeasible rows based on row value bounds
        if self.iis_.row_value_bounds(&self.model_.lp_, &opt_rc.borrow()) {
            return self.get_iis_interface_return(HighsStatus::Ok, None);
        }
        // Don't continue with more expensive techniques if using the IIS
        // light strategy
        if opt_rc.borrow().iis_strategy == K_IIS_STRATEGY_LIGHT as HighsInt {
            return self.get_iis_interface_return(HighsStatus::Ok, None);
        }
        // Clear IIS
        self.iis_.clear();
        // Save original options
        let original_options: HighsOptions = opt_rc.borrow().clone();
        // Save original active callbacks and disable all except for
        // kCallbackLogging and kCallbackSimplexInterrupt
        let original_callback_active: Vec<bool> = self.callback_.borrow().active.clone();
        for i in K_CALLBACK_MIN..=K_CALLBACK_MAX {
            let active = self.callback_.borrow().active[i as usize];
            if i != K_CALLBACK_LOGGING && i != K_CALLBACK_SIMPLEX_INTERRUPT && active {
                self.stop_callback(i);
            }
        }
        // Zero out all clocks and set time_limit to iis_time_limit
        self.zero_all_clocks();
        let iis_time_limit = opt_rc.borrow().iis_time_limit;
        self.set_option_value_double("time_limit", iis_time_limit);
        // Disallow kIterationLimit and kObjectiveBound model statuses
        self.set_option_value_int("simplex_iteration_limit", K_HIGHS_I_INF);
        self.set_option_value_double("objective_bound", K_HIGHS_INF);
        // Disallow kUnboundedOrInfeasible model status
        self.set_option_value_bool("allow_unbounded_or_infeasible", false);
        // Run model with new options if needed
        if matches!(
            self.model_status_,
            HighsModelStatus::Notset
                | HighsModelStatus::IterationLimit
                | HighsModelStatus::ObjectiveBound
                | HighsModelStatus::Interrupt
                | HighsModelStatus::TimeLimit
                | HighsModelStatus::UnboundedOrInfeasible
        ) {
            let status_string = self.model_status_to_string(self.model_status_);
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "Model status is %s. Resolving to establish infeasibility before computing IIS\n\n",
                &[Arg::S(status_string.as_bytes())],
            );
            let mut simplex_time = -self.get_run_time();
            let mut simplex_iterations = -self.info_.simplex_iteration_count;
            let _run_status = self.optimize_model();
            simplex_time += self.get_run_time();
            simplex_iterations = simplex_iterations.wrapping_add(self.info_.simplex_iteration_count);
            self.iis_.info_.update(simplex_time, simplex_iterations);
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "\n", &[]);
        }
        let original = Some((&original_options, &original_callback_active[..]));
        if self.model_status_ == HighsModelStatus::Optimal || self.model_status_ == HighsModelStatus::Unbounded {
            // Model became feasible
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Model became feasible\n", &[]);
            // No IIS exists, so validate the empty HighsIis instance
            self.iis_.valid_ = true;
            self.iis_.status_ = K_IIS_MODEL_STATUS_FEASIBLE;
            self.iis_.strategy_ = opt_rc.borrow().iis_strategy;
            return self.get_iis_interface_return(HighsStatus::Ok, original);
        } else if self.model_status_ == HighsModelStatus::TimeLimit {
            // Time limit reached
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "Time limit reached prior to establishing infeasibility\n", &[]);
            self.iis_.status_ = K_IIS_MODEL_STATUS_TIME_LIMIT;
            self.iis_.strategy_ = opt_rc.borrow().iis_strategy;
            return self.get_iis_interface_return(HighsStatus::Error, original);
        } else if self.model_status_ != HighsModelStatus::Infeasible {
            // kModelEmpty, kModelError, kSolveError, kMemoryLimit, kUnknown
            // model status
            let status_string = self.model_status_to_string(self.model_status_);
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Can not compute IIS for a model with status %s\n",
                &[Arg::S(status_string.as_bytes())],
            );
            self.iis_.strategy_ = opt_rc.borrow().iis_strategy;
            return self.get_iis_interface_return(HighsStatus::Error, original);
        }
        // (model status infeasible: asserted)

        // Construct an IS from ray or lp
        //
        // (ray_option = kIisStrategyFromRay & iis_strategy is disabled: a
        // constant false, so the re-solve without presolve and the dual ray
        // computation are dead code)
        let ray_option = false;
        let lp_option = (K_IIS_STRATEGY_FROM_LP as HighsInt & opt_rc.borrow().iis_strategy) != 0;
        if !self.ekk_instance_.ray_records_set_ {
            ub::note("getIis reads the uninitialised dual ray record");
        }
        let _has_dual_ray = self.ekk_instance_.dual_ray_record_.index != K_NO_RAY_INDEX;
        let mut return_status = HighsStatus::Ok;
        if ray_option {
            // (dead code)
        } else if lp_option {
            // Full LP option chosen or no dual ray to use
            // Apply the elasticity filter to the whole model in order to
            // determine an infeasible subset of rows
            return_status = self.elasticity_filter(-1.0, -1.0, 1.0, None, None, None, true);
        }
        // Do not continue if not using kIisStrategyIrreducible
        if (K_IIS_STRATEGY_IRREDUCIBLE as HighsInt & opt_rc.borrow().iis_strategy) == 0 {
            return self.get_iis_interface_return(return_status, original);
        }
        // If neither ray and lp options were requested or if they fail to
        // produce a valid IS, make one consisting of all constraints
        if !self.iis_.valid_ || self.iis_.status_ != K_IIS_MODEL_STATUS_REDUCIBLE {
            self.iis_.valid_ = true;
            self.iis_.status_ = K_IIS_MODEL_STATUS_REDUCIBLE;
            for i_row in 0..self.model_.lp_.num_row_ {
                self.iis_.row_index_.push(i_row);
            }
        }

        // (row_index_ is not empty: asserted)
        // A subset of infeasible rows, so at least have a reducible
        // infeasibility set

        //  Attempt to compute a true IIS
        //
        //  To do this the matrix must be column-wise
        self.model_.lp_.a_matrix_.ensure_colwise();
        let callback_rc = self.callback_.clone();
        return_status = {
            let o = opt_rc.borrow();
            let callback = callback_rc.borrow();
            self.iis_.deduce(&self.model_.lp_, &o, &callback, &self.basis_)
        };

        // (The analysis of the LP solution data is reported only under
        // kIisDevReport.)
        self.get_iis_interface_return(return_status, original)
    }

    /// `elasticityFilterReturn(return_status, original_model_name,
    /// original_model_status, original_num_col, original_num_row,
    /// original_sense, original_col_cost, original_col_lower,
    /// original_col_upper, original_integrality)`: deletes the elastic rows
    /// and columns, restores the costs, sense, bounds, integrality and
    /// name, and (if all went well) the feasibility objective and the
    /// primal solution's row activities.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn elasticity_filter_return(
        &mut self,
        return_status: HighsStatus,
        original_model_name: &[u8],
        original_model_status: HighsModelStatus,
        original_num_col: HighsInt,
        original_num_row: HighsInt,
        original_sense: ObjSense,
        original_col_cost: &[f64],
        original_col_lower: &[f64],
        original_col_upper: &[f64],
        original_integrality: &[HighsVarType],
    ) -> HighsStatus {
        // The IIS is cleared by restoring the original LP, so save it
        let iis = self.iis_.clone();
        let objective_function_value = self.info_.objective_function_value;
        // Delete any additional rows and columns, and restore the original
        // column costs and bounds
        let num_row = self.model_.lp_.num_row_;
        let _run_status = self.delete_rows_by_range(original_num_row, num_row - 1);
        // (kOk: asserted)
        let num_col = self.model_.lp_.num_col_;
        let _run_status = self.delete_cols_by_range(original_num_col, num_col - 1);
        // (kOk: asserted)
        //
        // Now that deleteRows and deleteCols may yield a valid basis, the
        // lack of dual values triggers an assert in getKktFailures.
        // Ultimately (#2081) the dual values will be available but, for
        // now, make the basis invalid.
        self.basis_.valid = false;

        let _run_status = self.change_cols_cost_by_range(0, original_num_col - 1, Some(original_col_cost));
        let _run_status = self.change_objective_sense(original_sense);
        let _run_status = self.change_cols_bounds_by_range(0, original_num_col - 1, Some(original_col_lower), Some(original_col_upper));
        // (kOk: asserted)

        let iis_strategy = self.options_.borrow().iis_strategy;
        if (K_IIS_STRATEGY_RELAXATION as HighsInt & iis_strategy) != 0 && !original_integrality.is_empty() {
            self.change_cols_integrality_by_range(0, original_num_col - 1, Some(original_integrality));
        }
        // Revert the model name
        self.pass_model_name(original_model_name);
        // (The dimensions are the original ones: asserted.)

        // Clear solver data
        self.invalidate_solver_data();

        if return_status == HighsStatus::Ok {
            // Solution is invalidated by deleting rows and columns, but
            // primal values are correct. Have to recompute row activities,
            // though
            let lp = &self.model_.lp_;
            if self.solution_.col_value.len() < u(lp.num_col_) {
                ub::note("elasticityFilterReturn reads past the solution's column values");
            } else {
                lp.a_matrix_.product_quad(&mut self.solution_.row_value, &self.solution_.col_value, 0);
            }
            self.solution_.value_valid = true;
            // Set the feasibility objective and any KKT failures
            self.info_.objective_function_value = objective_function_value;
            let o = self.options_.borrow();
            get_kkt_failures_model(&o, &self.model_, &self.solution_, &self.basis_, &mut self.info_, None, false);
            self.info_.valid = true;
        }

        // Revert model status
        self.model_status_ = original_model_status;

        // Restore IIS
        self.iis_ = iis;

        return_status
    }

    /// The `solveLp` lambda of `elasticityFilter`: `optimizeModel` with
    /// output off, recording the time and iterations in `iis.info_`.
    fn elasticity_solve_lp(&mut self, iis: &mut HighsIis) -> HighsStatus {
        let opt_rc = self.options_.clone();
        let mut options_undo = OptionsUndo::default();
        options_undo.set_cell(&opt_rc.borrow().output_flag, false);
        let mut simplex_time = -self.get_run_time();
        let mut simplex_iterations = -self.info_.simplex_iteration_count;
        let run_status = self.optimize_model();
        simplex_time += self.get_run_time();
        simplex_iterations = simplex_iterations.wrapping_add(self.info_.simplex_iteration_count);
        iis.info_.update(simplex_time, simplex_iterations);
        options_undo.reset(&mut opt_rc.borrow_mut());
        run_status
    }

    /// `elasticityFilter(global_lower_penalty, global_upper_penalty,
    /// global_rhs_penalty, local_lower_penalty, local_upper_penalty,
    /// local_rhs_penalty, get_iis)`: solves the feasibility relaxation (the
    /// e-LP with elastic variables for column and row bounds, priced by the
    /// penalties; a negative penalty keeps the bound); with `get_iis`, goes
    /// on as the elasticity filter, fixing the positive elastic variables
    /// until the e-LP is infeasible, which gives an infeasible subset of
    /// rows. The local penalty arrays, when given, are read for every column
    /// (row); a shorter slice is noted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn elasticity_filter(
        &mut self,
        global_lower_penalty: f64,
        global_upper_penalty: f64,
        global_rhs_penalty: f64,
        local_lower_penalty: Option<&[f64]>,
        local_upper_penalty: Option<&[f64]>,
        local_rhs_penalty: Option<&[f64]>,
        get_iis: bool,
    ) -> HighsStatus {
        // Solve the feasibility relaxation problem for the given penalties,
        // continuing to act as the elasticity filter if get_iis is true,
        // resulting in an infeasibility subset for further refinement as an
        // IIS
        //
        // Construct the e-LP:
        //
        // Constraints L <= Ax <= U; l <= x <= u
        //
        // Transformed to
        //
        // L <= Ax + e_L - e_U <= U,
        //
        // l <=  x + e_l - e_u <= u,
        //
        // where the elastic variables are not used if the corresponding
        // bound is infinite or the local/global penalty is negative.
        //
        // x is free, and the objective is the linear function of the
        // elastic variables given by the local/global penalties
        //
        // col_of_ecol lists the column indices corresponding to the entries
        // in bound_of_col_of_ecol_is_lower so that the results can be
        // interpreted
        //
        // row_of_ecol lists the row indices corresponding to the entries in
        // bound_of_row_of_ecol_is_lower so that the results can be
        // interpreted
        let opt_rc = self.options_.clone();
        let mut col_of_ecol: Vec<HighsInt> = Vec::new();
        let mut row_of_ecol: Vec<HighsInt> = Vec::new();
        let mut bound_of_row_of_ecol_is_lower: Vec<bool> = Vec::new();
        let mut bound_of_col_of_ecol_is_lower: Vec<bool> = Vec::new();
        let mut erow_lower: Vec<f64> = Vec::new();
        let mut erow_upper: Vec<f64> = Vec::new();
        let mut erow_start: Vec<HighsInt> = Vec::new();
        let mut erow_index: Vec<HighsInt> = Vec::new();
        let mut erow_value: Vec<f64> = Vec::new();
        // Accumulate names for ecols and erows, re-using ecol_name for the
        // names of row ecols after defining the names of col ecols
        let mut ecol_name: Vec<Vec<u8>> = Vec::new();
        let mut erow_name: Vec<Vec<u8>> = Vec::new();
        let mut ecol_cost: Vec<f64> = Vec::new();
        let mut ecol_lower: Vec<f64>;
        let mut ecol_upper: Vec<f64>;
        let mut evar_ix: HighsInt = self.model_.lp_.num_col_;
        // (write_model is a constant false)
        // Take copies of the original model name, dimensions and column
        // data vectors, as they will be modified in forming the e-LP
        let original_model_name: Vec<u8> = self.model_.lp_.model_name_.clone();
        let original_model_status = *self.get_model_status();
        let original_sense = self.model_.lp_.sense_;
        let original_num_col = self.model_.lp_.num_col_;
        let original_num_row = self.model_.lp_.num_row_;
        let original_col_cost: Vec<f64> = self.model_.lp_.col_cost_.clone();
        let original_col_lower: Vec<f64> = self.model_.lp_.col_lower_.clone();
        let original_col_upper: Vec<f64> = self.model_.lp_.col_upper_.clone();
        let original_integrality: Vec<HighsVarType> = self.model_.lp_.integrality_.clone();
        let mut iis: HighsIis = self.iis_.clone();
        // The penalty arrays are read for every column (row)
        let local_lower_penalty: Option<Vec<f64>> =
            local_lower_penalty.map(|v| read_array(Some(v), u(original_num_col), "elasticityFilter reads past the end of local_lower_penalty"));
        let local_upper_penalty: Option<Vec<f64>> =
            local_upper_penalty.map(|v| read_array(Some(v), u(original_num_col), "elasticityFilter reads past the end of local_upper_penalty"));
        let local_rhs_penalty: Option<Vec<f64>> =
            local_rhs_penalty.map(|v| read_array(Some(v), u(original_num_row), "elasticityFilter reads past the end of local_rhs_penalty"));
        // Clear solver data
        self.invalidate_solver_data();
        // Give the model a new name to avoid confusing logging when the
        // elastic LP is solved
        let mut elastic_name = original_model_name.clone();
        elastic_name.extend_from_slice(b"_elastic");
        self.pass_model_name(&elastic_name);
        // Zero the column costs
        let zero_costs: Vec<f64> = vec![0.0; u(original_num_col)];
        let num_col = self.model_.lp_.num_col_;
        let _run_status = self.change_cols_cost_by_range(0, num_col - 1, Some(&zero_costs));
        // Change the sense to minimize
        let _run_status = self.change_objective_sense(ObjSense::Minimize);

        let mip_relaxation_iis = get_iis && self.model_.lp_.is_mip() && (K_IIS_STRATEGY_RELAXATION as HighsInt & opt_rc.borrow().iis_strategy) != 0;
        if mip_relaxation_iis {
            // Set any integrality to continuous
            let all_continuous: Vec<HighsVarType> = vec![HighsVarType::Continuous; u(original_num_col)];
            let num_col = self.model_.lp_.num_col_;
            let _run_status = self.change_cols_integrality_by_range(0, num_col - 1, Some(&all_continuous));
        }

        // For the columns
        let has_local_lower_penalty = local_lower_penalty.is_some();
        let has_global_elastic_lower = global_lower_penalty >= 0.0;
        let has_elastic_lower = has_local_lower_penalty || has_global_elastic_lower;
        let has_local_upper_penalty = local_upper_penalty.is_some();
        let has_global_elastic_upper = global_upper_penalty >= 0.0;
        let has_elastic_upper = has_local_upper_penalty || has_global_elastic_upper;
        let has_elastic_columns = has_elastic_lower || has_elastic_upper;
        // For the rows
        let has_local_rhs_penalty = local_rhs_penalty.is_some();
        let has_global_elastic_rhs = global_rhs_penalty >= 0.0;
        let has_elastic_rows = has_local_rhs_penalty || has_global_elastic_rhs;
        // (has_elastic_columns || has_elastic_rows: asserted)

        let col_ecol_offset = self.model_.lp_.num_col_;
        if has_elastic_columns {
            // Accumulate bounds to be used for columns
            let mut col_lower: Vec<f64> = Vec::new();
            let mut col_upper: Vec<f64> = Vec::new();
            // When defining names, need to know the column number
            let lp = &self.model_.lp_;
            let has_col_names = !lp.col_names_.is_empty();
            erow_start.push(0);
            for i_col in 0..lp.num_col_ {
                let c = u(i_col);
                let lower = lp.col_lower_[c];
                let upper = lp.col_upper_[c];
                // Original bounds used unless e-variable introduced
                col_lower.push(lower);
                col_upper.push(upper);
                // Free columns have no erow
                if lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF {
                    continue;
                }

                // Get the penalty for violating the lower bounds on this
                // column
                let lower_penalty = match &local_lower_penalty {
                    Some(v) => v[c],
                    None => global_lower_penalty,
                };
                // Negative lower penalty and infinite upper bound implies
                // that the bounds cannot be violated
                if lower_penalty < 0.0 && upper >= K_HIGHS_INF {
                    continue;
                }

                // Get the penalty for violating the upper bounds on this
                // column
                let upper_penalty = match &local_upper_penalty {
                    Some(v) => v[c],
                    None => global_upper_penalty,
                };
                // Infinite upper bound and negative lower penalty implies
                // that the bounds cannot be violated
                if lower <= -K_HIGHS_INF && upper_penalty < 0.0 {
                    continue;
                }
                erow_lower.push(lower);
                erow_upper.push(upper);
                if has_col_names {
                    erow_name.push(cat(&[b"row_", i_col.to_string().as_bytes(), b"_", &lp.col_names_[c], b"_erow"]));
                }
                // Define the entry for x[iCol]
                erow_index.push(i_col);
                erow_value.push(1.0);
                if lower > -K_HIGHS_INF && lower_penalty >= 0.0 {
                    // New e_l variable
                    col_of_ecol.push(i_col);
                    if has_col_names {
                        ecol_name.push(cat(&[b"col_", i_col.to_string().as_bytes(), b"_", &lp.col_names_[c], b"_lower"]));
                    }
                    // Save the original lower bound on this column and free
                    // its lower bound
                    bound_of_col_of_ecol_is_lower.push(true);
                    col_lower[c] = -K_HIGHS_INF;
                    erow_index.push(evar_ix);
                    erow_value.push(1.0);
                    ecol_cost.push(lower_penalty);
                    evar_ix += 1;
                }
                if upper < K_HIGHS_INF && upper_penalty >= 0.0 {
                    // New e_u variable
                    col_of_ecol.push(i_col);
                    if has_col_names {
                        ecol_name.push(cat(&[b"col_", i_col.to_string().as_bytes(), b"_", &lp.col_names_[c], b"_upper"]));
                    }
                    // Save the original upper bound on this column and free
                    // its upper bound
                    bound_of_col_of_ecol_is_lower.push(false);
                    col_upper[c] = K_HIGHS_INF;
                    erow_index.push(evar_ix);
                    erow_value.push(-1.0);
                    ecol_cost.push(upper_penalty);
                    evar_ix += 1;
                }
                erow_start.push(erow_index.len() as HighsInt);
                // (row_nz is 2 or 3: asserted)
            }
            let num_new_col = col_of_ecol.len() as HighsInt;
            let num_new_row = erow_start.len() as HighsInt - 1;
            let num_new_nz = erow_start[u(num_new_row)];
            // (kIisDevReport: the counts are printed)
            // Apply the original column bound changes
            let num_col = self.model_.lp_.num_col_;
            let _run_status = self.change_cols_bounds_by_range(0, num_col - 1, Some(&col_lower), Some(&col_upper));
            // Add the new columns
            ecol_lower = vec![0.0; u(num_new_col)];
            ecol_upper = vec![K_HIGHS_INF; u(num_new_col)];
            let _run_status = self.add_cols(num_new_col, Some(&ecol_cost), Some(&ecol_lower), Some(&ecol_upper), 0, None, None, None);
            // Add the new rows
            let _run_status = self.add_rows(num_new_row, Some(&erow_lower), Some(&erow_upper), num_new_nz, Some(&erow_start), Some(&erow_index), Some(&erow_value));
            if has_col_names {
                for i_col in 0..num_new_col {
                    self.pass_col_name(col_ecol_offset + i_col, &ecol_name[u(i_col)]);
                }
                for i_row in 0..num_new_row {
                    self.pass_row_name(original_num_row + i_row, &erow_name[u(i_row)]);
                }
            }
        }
        let row_ecol_offset = self.model_.lp_.num_col_;
        if has_elastic_rows {
            // Add the columns corresponding to the e_L and e_U variables
            // for the constraints
            ecol_name.clear();
            ecol_cost.clear();
            let mut ecol_start: Vec<HighsInt> = Vec::new();
            let mut ecol_index: Vec<HighsInt> = Vec::new();
            let mut ecol_value: Vec<f64> = Vec::new();
            ecol_start.push(0);
            let lp = &self.model_.lp_;
            let has_row_names = !lp.row_names_.is_empty();
            for i_row in 0..original_num_row {
                let r = u(i_row);
                // Get the penalty for violating the bounds on this row
                let penalty = match &local_rhs_penalty {
                    Some(v) => v[r],
                    None => global_rhs_penalty,
                };
                // Negative penalty implies that the bounds cannot be
                // violated
                if penalty < 0.0 {
                    continue;
                }
                let lower = lp.row_lower_[r];
                let upper = lp.row_upper_[r];
                if lower > -K_HIGHS_INF {
                    // Create an e-var for the row lower bound
                    row_of_ecol.push(i_row);
                    if has_row_names {
                        ecol_name.push(cat(&[b"row_", i_row.to_string().as_bytes(), b"_", &lp.row_names_[r], b"_lower"]));
                    }
                    bound_of_row_of_ecol_is_lower.push(true);
                    // Define the sub-matrix column
                    ecol_index.push(i_row);
                    ecol_value.push(1.0);
                    ecol_start.push(ecol_index.len() as HighsInt);
                    ecol_cost.push(penalty);
                    evar_ix += 1;
                }
                if upper < K_HIGHS_INF {
                    // Create an e-var for the row upper bound
                    row_of_ecol.push(i_row);
                    if has_row_names {
                        ecol_name.push(cat(&[b"row_", i_row.to_string().as_bytes(), b"_", &lp.row_names_[r], b"_upper"]));
                    }
                    bound_of_row_of_ecol_is_lower.push(false);
                    // Define the sub-matrix column
                    ecol_index.push(i_row);
                    ecol_value.push(-1.0);
                    ecol_start.push(ecol_index.len() as HighsInt);
                    ecol_cost.push(penalty);
                    evar_ix += 1;
                }
            }
            let num_new_col = ecol_start.len() as HighsInt - 1;
            let num_new_nz = ecol_start[u(num_new_col)];
            ecol_lower = vec![0.0; u(num_new_col)];
            ecol_upper = vec![K_HIGHS_INF; u(num_new_col)];
            // (sizes: asserted)
            let _run_status = self.add_cols(
                num_new_col,
                Some(&ecol_cost),
                Some(&ecol_lower),
                Some(&ecol_upper),
                num_new_nz,
                Some(&ecol_start),
                Some(&ecol_index),
                Some(&ecol_value),
            );
            if has_row_names {
                for i_col in 0..num_new_col {
                    self.pass_col_name(row_ecol_offset + i_col, &ecol_name[u(i_col)]);
                }
            }
        }
        let _ = (evar_ix, &erow_name);

        // Initial logging
        if get_iis {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "Running elasticity filter to identify an infeasible subset of rows\n",
                &[],
            );
            iis.report_iteration(&opt_rc.borrow(), 0, 0, true);
        }
        // Working with a copy of the IIS so clear this->iis_
        self.iis_.clear();
        // Solve the elastic LP
        let run_status = self.elasticity_solve_lp(&mut iis);
        macro_rules! ret {
            ($status:expr) => {
                return self.elasticity_filter_return(
                    $status,
                    &original_model_name,
                    original_model_status,
                    original_num_col,
                    original_num_row,
                    original_sense,
                    &original_col_cost,
                    &original_col_lower,
                    &original_col_upper,
                    &original_integrality,
                )
            };
        }
        if run_status != HighsStatus::Ok {
            // Failed to establish feasibility or infeasibility due to
            // unknown error or hitting a time limit
            if self.model_status_ == HighsModelStatus::TimeLimit {
                iis.status_ = K_IIS_MODEL_STATUS_TIME_LIMIT;
                if get_iis {
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "Elasticity filter failed because time limit was reached\n", &[]);
                }
            } else {
                iis.status_ = K_IIS_MODEL_STATUS_UNKNOWN;
                if get_iis {
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Error,
                        "Elasticity filter failed because it encountered an unknown model status\n",
                        &[],
                    );
                }
            }
            iis.valid_ = false;
            self.iis_ = iis;
            ret!(HighsStatus::Error);
        }
        // (kIisDevReport: the solution is written)
        // (Model status optimal or unbounded: asserted)
        iis.valid_ = true;
        iis.status_ = if self.info_.objective_function_value > 0.0 { K_IIS_MODEL_STATUS_REDUCIBLE } else { K_IIS_MODEL_STATUS_FEASIBLE };
        if !get_iis {
            self.iis_ = iis;
            ret!(HighsStatus::Ok);
        }
        // If getting an (I)IS, assume no elastic columns, so no additional
        // rows (asserted)

        // Now fix e-variables that are positive and re-solve until e-LP is
        // infeasible
        let mut loop_k: HighsInt = 0;
        let mut row_set: std::collections::BTreeSet<HighsInt> = std::collections::BTreeSet::new();

        loop {
            loop_k += 1;
            // (kIisDevReport: the pass is printed)
            let mut num_fixed: HighsInt = 0;
            let primal_feasibility_tolerance = opt_rc.borrow().primal_feasibility_tolerance;
            if has_elastic_columns {
                for e_col in 0..col_of_ecol.len() {
                    let k = u(col_ecol_offset) + e_col;
                    let Some(&value) = self.solution_.col_value.get(k) else {
                        ub::note("elasticityFilter reads past the solution's column values");
                        break;
                    };
                    if value > primal_feasibility_tolerance {
                        self.change_col_bounds(k as HighsInt, 0.0, 0.0);
                        num_fixed += 1;
                    }
                }
            }
            if has_elastic_rows {
                for e_col in 0..row_of_ecol.len() {
                    let i_row = row_of_ecol[e_col];
                    let k = u(row_ecol_offset) + e_col;
                    let Some(&value) = self.solution_.col_value.get(k) else {
                        ub::note("elasticityFilter reads past the solution's column values");
                        break;
                    };
                    if value > primal_feasibility_tolerance {
                        self.change_col_bounds(k as HighsInt, 0.0, 0.0);
                        num_fixed += 1;
                        row_set.insert(i_row);
                    }
                }
            }

            if num_fixed == 0 {
                // No elastic variables were positive, so problem is
                // feasible
                iis.status_ = K_IIS_MODEL_STATUS_FEASIBLE;
                iis.report_iteration(&opt_rc.borrow(), loop_k, row_set.len() as HighsInt, true);
                break;
            }
            let run_status = self.elasticity_solve_lp(&mut iis);
            let model_status = *self.get_model_status();
            if run_status != HighsStatus::Ok {
                // Solve failed
                if model_status == HighsModelStatus::TimeLimit {
                    iis.status_ = K_IIS_MODEL_STATUS_TIME_LIMIT;
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "Elasticity filter failed because time limit was reached\n", &[]);
                } else {
                    iis.status_ = K_IIS_MODEL_STATUS_UNKNOWN;
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Error,
                        "Elasticity filter failed because it encountered an unknown model status\n",
                        &[],
                    );
                }
                iis.valid_ = false;
                self.iis_ = iis;
                ret!(HighsStatus::Error);
            }
            // (kIisDevReport: the solution is written)
            let terminate = model_status == HighsModelStatus::Infeasible;
            iis.report_iteration(&opt_rc.borrow(), loop_k, row_set.len() as HighsInt, terminate);
            if terminate {
                break;
            }
        }
        let mut num_enforced_col_ecol: HighsInt = 0;
        let mut num_enforced_row_ecol: HighsInt = 0;
        {
            let lp = &self.model_.lp_;
            if has_elastic_columns {
                for e_col in 0..col_of_ecol.len() {
                    if lp.col_upper_[u(col_ecol_offset) + e_col] == 0.0 {
                        num_enforced_col_ecol += 1;
                        // (kIisDevReport: the column is printed)
                    }
                }
            }
            if has_elastic_rows {
                for e_col in 0..row_of_ecol.len() {
                    let i_row = row_of_ecol[e_col];
                    if lp.col_upper_[u(row_ecol_offset) + e_col] == 0.0 {
                        num_enforced_row_ecol += 1;
                        if iis.row_index_.last() != Some(&i_row) {
                            iis.row_index_.push(i_row);
                        }
                        // (kIisDevReport: the row is printed)
                    }
                }
            }
        }
        let _ = (num_enforced_col_ecol, num_enforced_row_ecol, &bound_of_col_of_ecol_is_lower);
        let num_iis_row = iis.row_index_.len() as HighsInt;
        if iis.status_ == K_IIS_MODEL_STATUS_FEASIBLE {
            // (No enforced elastic variables and no IIS rows: asserted)
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Elasticity filter failed to reproduce infeasibility\n", &[]);
        } else {
            // (row_set.size() is a size_t passed to %d)
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "Elasticity filter after %d passes found an infeasible subset of %d rows\n",
                &[Arg::I(loop_k as i32 as i64), Arg::I(row_set.len() as i32 as i64)],
            );
        }

        iis.valid_ = true;
        iis.strategy_ = opt_rc.borrow().iis_strategy;
        if iis.status_ == K_IIS_MODEL_STATUS_FEASIBLE {
            self.iis_ = iis;
            ret!(HighsStatus::Ok);
        }

        // Model is infeasible because there are (at least) a positive
        // number of rows in the infeasibility set. Hence the IIS status is
        // reducible (asserted, with num_iis_row > 0)

        // Have to be able to map from original row indices to position in
        // iis.row_index_
        let mut in_row_index: Vec<HighsInt> = vec![-1; u(original_num_row)];
        for i_x in 0..u(num_iis_row) {
            in_row_index[u(iis.row_index_[i_x])] = i_x as HighsInt;
        }

        // Determine the columns with nonzeros in the row subset
        let lp = &self.model_.lp_;
        let m = &lp.a_matrix_;
        let mut nonzero_in_row_index: Vec<bool> = vec![false; u(original_num_col)];
        if m.is_colwise() {
            for i_col in 0..u(original_num_col) {
                for i_el in m.start_[i_col]..m.start_[i_col + 1] {
                    if in_row_index[u(m.index_[u(i_el)])] >= 0 {
                        nonzero_in_row_index[i_col] = true;
                    }
                }
            }
        } else {
            for i_x in 0..u(num_iis_row) {
                let i_row = u(iis.row_index_[i_x]);
                for i_el in m.start_[i_row]..m.start_[i_row + 1] {
                    nonzero_in_row_index[u(m.index_[u(i_el)])] = true;
                }
            }
        }
        // Now form iis.col_index_ and iis.col_bound_
        // (col_index_ is empty: asserted)
        for i_col in 0..u(original_num_col) {
            if nonzero_in_row_index[i_col] {
                iis.col_index_.push(i_col as HighsInt);
                if lp.col_lower_[i_col] > -K_HIGHS_INF {
                    if lp.col_upper_[i_col] < K_HIGHS_INF {
                        // Boxed
                        iis.col_bound_.push(K_IIS_BOUND_STATUS_BOXED);
                    } else {
                        // LB
                        iis.col_bound_.push(K_IIS_BOUND_STATUS_LOWER);
                    }
                } else if lp.col_upper_[i_col] < K_HIGHS_INF {
                    // UB
                    iis.col_bound_.push(K_IIS_BOUND_STATUS_UPPER);
                } else {
                    // Free
                    iis.col_bound_.push(K_IIS_BOUND_STATUS_FREE);
                }
            }
        }
        // Now, go through the elastic columns for the rows, identifying the
        // bound that is required
        iis.row_bound_ = vec![-1; u(num_iis_row)];
        for e_col in 0..row_of_ecol.len() {
            let i_row = row_of_ecol[e_col];
            if lp.col_upper_[u(row_ecol_offset) + e_col] == 0.0 {
                let i_x = u(in_row_index[u(i_row)]);
                if iis.row_bound_[i_x] == -1 {
                    // Unassigned
                    iis.row_bound_[i_x] = if bound_of_row_of_ecol_is_lower[e_col] { K_IIS_BOUND_STATUS_LOWER } else { K_IIS_BOUND_STATUS_UPPER };
                } else {
                    // Mark row as boxed when encountered twice, indicating
                    // both elastic variables were enforced
                    iis.row_bound_[i_x] = K_IIS_BOUND_STATUS_BOXED;
                }
            }
        }
        // (row_bound_ sizes and values: asserted)
        self.iis_ = iis;
        ret!(HighsStatus::Ok)
    }

    /// `extractIis(num_iis_col, num_iis_row, iis_col_index, iis_row_index,
    /// iis_col_bound, iis_row_bound)` (each array may be null; a valid IIS
    /// is asserted). Private in the original, and called by nothing there.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_iis(
        &self,
        num_iis_col: &mut HighsInt,
        num_iis_row: &mut HighsInt,
        iis_col_index: Option<&mut [HighsInt]>,
        iis_row_index: Option<&mut [HighsInt]>,
        iis_col_bound: Option<&mut [HighsInt]>,
        iis_row_bound: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        *num_iis_col = self.iis_.col_index_.len() as HighsInt;
        *num_iis_row = self.iis_.row_index_.len() as HighsInt;
        let what = "extractIis writes past the end of an output array";
        if let Some(o) = iis_col_index {
            put_all(o, &self.iis_.col_index_, what);
        }
        if let Some(o) = iis_col_bound {
            put_all(o, &self.iis_.col_bound_[..u(*num_iis_col).min(self.iis_.col_bound_.len())], what);
        }
        if let Some(o) = iis_row_index {
            put_all(o, &self.iis_.row_index_, what);
        }
        if let Some(o) = iis_row_bound {
            put_all(o, &self.iis_.row_bound_[..u(*num_iis_row).min(self.iis_.row_bound_.len())], what);
        }
        HighsStatus::Ok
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
        if which == LpWhich::Incumbent && self.ekk_instance_.node_reoptimization
            && self.model_status_ == HighsModelStatus::Optimal
            && check_clean_node_basis(&mut self.info_, lp, &self.solution_, &self.basis_, &o)
        {
            self.ekk_instance_.node_reopt_stats.clean_kkt_checks += 1;
            return;
        }
        lp_kkt_check(&mut self.model_status_, &mut self.info_, lp, &self.solution_, &self.basis_, &o, message.as_bytes());
    }

    /// `invertRequirementError(method_name)` (no invert: asserted).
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

    /// `computeIllConditioning(ill_conditioning, constraint, method,
    /// ill_conditioning_bound)`: solves an LP with a `Highs` object of its
    /// own (default options but output off; `run`) that finds the
    /// combination of basis rows (or columns) nearest to singular, and
    /// reports it.
    pub(crate) fn compute_ill_conditioning(
        &mut self,
        ill_conditioning: &mut HighsIllConditioning,
        constraint: bool,
        method: HighsInt,
        ill_conditioning_bound: f64,
    ) -> HighsStatus {
        let k_zero_multiplier = 1e-6;
        ill_conditioning.clear();
        let mut conditioning = Highs::new();
        // (dev_conditioning is a constant false)
        conditioning.set_option_value_bool("output_flag", false); // dev_conditioning);
        let mut basic_var: Vec<HighsInt> = Vec::new();
        // Form the ill-conditioning LP according to method
        {
            let ill_conditioning_lp = &mut conditioning.model_.lp_;
            if method == 0 {
                self.form_ill_conditioning_lp0(ill_conditioning_lp, &mut basic_var, constraint);
            } else {
                self.form_ill_conditioning_lp1(ill_conditioning_lp, &mut basic_var, constraint, ill_conditioning_bound);
            }
        }
        // (assessLp(ill_conditioning_lp, options_) == kOk: asserted, so not
        // called in the release build)
        //
        // (Port only: with a basis of another number of basic variables
        // than rows, the LP's dimensions are inconsistent, and the
        // transposition and the solve read outside its arrays.)
        if basic_var.len() != u(self.model_.lp_.num_row_) {
            ub::note("computeIllConditioning with a basis whose number of basic variables is not the number of rows");
            return HighsStatus::Error;
        }
        // Solve the ill-conditioning analysis LP
        let return_status = conditioning.run();
        let model_status = *conditioning.get_model_status();
        let type_: &str = if constraint { "Constraint" } else { "Column" };
        let failed = return_status != HighsStatus::Ok
            || (method == 0 && model_status != HighsModelStatus::Optimal)
            || (method == 1 && (model_status != HighsModelStatus::Optimal && model_status != HighsModelStatus::Infeasible));
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let log_options = &o.log_options;
        if failed {
            highs_log_user(log_options, HighsLogType::Info, "\n%s view ill-conditioning analysis has failed\n", &[Arg::S(type_.as_bytes())]);
            return HighsStatus::Error;
        }
        if method == 1 && model_status == HighsModelStatus::Infeasible {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "\n%s view ill-conditioning bound of %g is insufficient for analysis: try %g\n",
                &[Arg::S(type_.as_bytes()), Arg::F(ill_conditioning_bound), Arg::F(1e1 * ill_conditioning_bound)],
            );
            return HighsStatus::Ok;
        }
        // Extract and normalise the multipliers
        let solution = &conditioning.solution_;
        let incumbent_lp = &self.model_.lp_;
        let num_row = u(incumbent_lp.num_row_);
        if solution.col_value.len() < num_row {
            ub::note("computeIllConditioning reads past the solution of the ill-conditioning LP");
            return HighsStatus::Ok;
        }
        let mut multiplier_norm = 0.0;
        for i_row in 0..num_row {
            multiplier_norm += solution.col_value[i_row].abs();
        }
        // (multiplier_norm > 0: asserted)
        let measure_numerator = if method == 0 {
            conditioning.get_info().objective_function_value
        } else {
            let k = conditioning.get_num_row() - 1;
            match solution.row_value.get(k as usize) {
                Some(&v) => v,
                None => {
                    ub::note("computeIllConditioning reads past the row values of the ill-conditioning LP");
                    return HighsStatus::Ok;
                }
            }
        };
        let ill_conditioning_measure = measure_numerator / multiplier_norm;
        highs_log_user(
            log_options,
            HighsLogType::Info,
            "\n%s view ill-conditioning analysis: 1-norm distance of basis matrix from singularity is estimated to be %g\n",
            &[Arg::S(type_.as_bytes()), Arg::F(ill_conditioning_measure)],
        );
        let mut abs_list: Vec<(f64, HighsInt)> = Vec::new();
        for i_row in 0..num_row {
            let abs_multiplier = solution.col_value[i_row].abs() / multiplier_norm;
            if abs_multiplier <= k_zero_multiplier {
                continue;
            }
            abs_list.push((abs_multiplier, i_row as HighsInt));
        }
        // std::sort of pairs: by the multiplier, then the row (a total
        // order unless a multiplier is NaN)
        if abs_list.iter().any(|p| p.0.is_nan()) {
            ub::note("computeIllConditioning sorts NaN multipliers with std::sort");
            return HighsStatus::Ok;
        }
        abs_list.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        // Report on ill-conditioning multipliers
        let mut ss: Vec<u8> = Vec::new();
        let has_row_names = incumbent_lp.row_names_.len() as HighsInt == incumbent_lp.num_row_;
        let has_col_names = incumbent_lp.col_names_.len() as HighsInt == incumbent_lp.num_col_;
        let coefficient_zero_tolerance = 1e-8;
        // ss << double: std::defaultfloat with precision 6, "%g"
        let g = |v: f64| format_bytes("%g", &[Arg::F(v)]);
        let print_coefficient = |ss: &mut Vec<u8>, multiplier: f64, first: bool| {
            if multiplier.abs() < coefficient_zero_tolerance {
                ss.extend_from_slice(b"+ 0");
            } else if (multiplier - 1.0).abs() < coefficient_zero_tolerance {
                ss.extend_from_slice(if first { b"" } else { b"+ " });
            } else if (multiplier + 1.0).abs() < coefficient_zero_tolerance {
                ss.extend_from_slice(if first { b"-" } else { b"- " });
            } else if multiplier < 0.0 {
                ss.extend_from_slice(if first { b"-" } else { b"- " });
                ss.extend_from_slice(&g(-multiplier));
                ss.push(b' ');
            } else {
                ss.extend_from_slice(if first { b"" } else { b"+ " });
                ss.extend_from_slice(&g(multiplier));
                ss.push(b' ');
            }
        };

        for i_x in (0..abs_list.len()).rev() {
            let i_row = abs_list[i_x].1;
            let record = HighsIllConditioningRecord { index: i_row, multiplier: solution.col_value[u(i_row)] / multiplier_norm };
            ill_conditioning.record.push(record);
        }
        let incumbent_matrix = &incumbent_lp.a_matrix_;
        let log = |ss: &[u8]| highs_log_user(log_options, HighsLogType::Info, "%s\n", &[Arg::S(ss)]);
        if constraint {
            let mut num_nz: HighsInt;
            let mut index: Vec<HighsInt> = vec![0; u(incumbent_lp.num_col_)];
            let mut value: Vec<f64> = vec![0.0; u(incumbent_lp.num_col_)];
            for i_x in 0..ill_conditioning.record.len() {
                ss.clear();
                let mut newline = false;
                let i_row = ill_conditioning.record[i_x].index;
                let multiplier = ill_conditioning.record[i_x].multiplier;
                // Extract the row corresponding to this constraint
                num_nz = 0;
                incumbent_matrix.get_row(i_row, &mut num_nz, &mut index, &mut value);
                let row_name: Vec<u8> = if has_row_names { incumbent_lp.row_names_[u(i_row)].clone() } else { cat(&[b"R", i_row.to_string().as_bytes()]) };
                ss.extend_from_slice(b"(Mu=");
                ss.extend_from_slice(&g(multiplier));
                ss.extend_from_slice(b")");
                ss.extend_from_slice(&row_name);
                ss.extend_from_slice(b": ");
                let lower = incumbent_lp.row_lower_[u(i_row)];
                let upper = incumbent_lp.row_upper_[u(i_row)];
                if lower > -K_HIGHS_INF && lower != upper {
                    ss.extend_from_slice(&g(incumbent_lp.row_lower_[u(i_row)]));
                    ss.extend_from_slice(b" <= ");
                }
                for i_el in 0..num_nz {
                    if newline {
                        ss.extend_from_slice(b"  ");
                        newline = false;
                    }
                    let i_col = index[u(i_el)];
                    print_coefficient(&mut ss, value[u(i_el)], i_el == 0);
                    let col_name: Vec<u8> = if has_col_names { incumbent_lp.col_names_[u(i_col)].clone() } else { cat(&[b"C", i_col.to_string().as_bytes()]) };
                    ss.extend_from_slice(&col_name);
                    ss.push(b' ');
                    let length_ss = ss.len() as HighsInt;
                    if length_ss > 72 && i_el < num_nz - 1 {
                        log(&ss);
                        ss.clear();
                        newline = true;
                    }
                }
                if upper < K_HIGHS_INF {
                    if lower == upper {
                        ss.extend_from_slice(b"= ");
                    } else {
                        ss.extend_from_slice(b"<= ");
                    }
                    ss.extend_from_slice(&g(upper));
                }
                if !ss.is_empty() {
                    log(&ss);
                }
            }
        } else {
            for rec in &ill_conditioning.record {
                ss.clear();
                let mut newline = false;
                let multiplier = rec.multiplier;
                let i_col = basic_var[u(rec.index)];
                if i_col < incumbent_lp.num_col_ {
                    let c = u(i_col);
                    let col_name: Vec<u8> = if has_col_names { incumbent_lp.col_names_[c].clone() } else { cat(&[b"C", i_col.to_string().as_bytes()]) };
                    ss.extend_from_slice(b"(Mu=");
                    ss.extend_from_slice(&g(multiplier));
                    ss.extend_from_slice(b")");
                    ss.extend_from_slice(&col_name);
                    ss.extend_from_slice(b": ");
                    for i_el in incumbent_matrix.start_[c]..incumbent_matrix.start_[c + 1] {
                        if newline {
                            ss.extend_from_slice(b"  ");
                            newline = false;
                        } else if i_el > incumbent_matrix.start_[c] {
                            ss.extend_from_slice(b" | ");
                        }
                        let i_row = incumbent_matrix.index_[u(i_el)];
                        print_coefficient(&mut ss, incumbent_matrix.value_[u(i_el)], true);
                        let row_name: Vec<u8> = if has_row_names { incumbent_lp.row_names_[u(i_row)].clone() } else { cat(&[b"R", i_row.to_string().as_bytes()]) };
                        ss.extend_from_slice(&row_name);
                        let length_ss = ss.len() as HighsInt;
                        if length_ss > 72 && i_el < incumbent_matrix.start_[c + 1] - 1 {
                            ss.extend_from_slice(b" | ");
                            log(&ss);
                            ss.clear();
                            newline = true;
                        }
                    }
                } else {
                    let i_row = i_col - incumbent_lp.num_col_;
                    let col_name: Vec<u8> =
                        if has_row_names { cat(&[b"Slack_", &incumbent_lp.row_names_[u(i_row)]]) } else { cat(&[b"Slack_R", i_row.to_string().as_bytes()]) };
                    ss.extend_from_slice(b"(Mu=");
                    ss.extend_from_slice(&g(multiplier));
                    ss.extend_from_slice(b")");
                    ss.extend_from_slice(&col_name);
                    ss.extend_from_slice(b": ");
                }
                if !ss.is_empty() {
                    log(&ss);
                }
            }
        }
        HighsStatus::Ok
    }

    /// `formIllConditioningLp0(ill_conditioning_lp, basic_var,
    /// constraint)`: minimise the infeasibilities of `[B^T; e^T] y = [0;
    /// 1]` (constraint view) or `[B; e^T] y = [0; 1]` (column view), `y`
    /// free. The basis is the HiGHS basis; the incumbent matrix is made
    /// column-wise.
    pub(crate) fn form_ill_conditioning_lp0(&mut self, ill_conditioning_lp: &mut HighsLp, basic_var: &mut Vec<HighsInt>, constraint: bool) {
        let incumbent_lp = &mut self.model_.lp_;
        // Conditioning LP minimizes the infeasibilities of
        //
        // [B^T]y = [0]; y free - for constraint view
        // [e^T]    [1]
        //
        // [ B ]y = [0]; y free - for column view
        // [e^T]    [1]
        //
        ill_conditioning_lp.num_row_ = incumbent_lp.num_row_ + 1;
        for _ in 0..incumbent_lp.num_row_ {
            ill_conditioning_lp.row_lower_.push(0.0);
            ill_conditioning_lp.row_upper_.push(0.0);
        }
        ill_conditioning_lp.row_lower_.push(1.0);
        ill_conditioning_lp.row_upper_.push(1.0);
        incumbent_lp.a_matrix_.ensure_colwise();
        let incumbent_lp = &self.model_.lp_;
        let incumbent_matrix = &incumbent_lp.a_matrix_;
        let basis = &self.basis_;
        let ill_conditioning_matrix = &mut ill_conditioning_lp.a_matrix_;
        ill_conditioning_matrix.num_row_ = ill_conditioning_lp.num_row_;
        // Form the basis matrix and
        //
        // * For constraint view, add the column e, and transpose the
        // * resulting matrix
        //
        // * For column view, add a unit entry to each column
        //
        let ill_conditioning_lp_e_row = ill_conditioning_lp.num_row_ - 1;
        for i_col in 0..incumbent_lp.num_col_ {
            let c = u(i_col);
            if basis.col_status[c] != HighsBasisStatus::Basic {
                continue;
            }
            // Basic column goes into conditioning LP, possibly with unit
            // coefficient for constraint e^Ty=1
            basic_var.push(i_col);
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(-K_HIGHS_INF);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            for i_el in incumbent_matrix.start_[c]..incumbent_matrix.start_[c + 1] {
                ill_conditioning_matrix.index_.push(incumbent_matrix.index_[u(i_el)]);
                ill_conditioning_matrix.value_.push(incumbent_matrix.value_[u(i_el)]);
            }
            if !constraint {
                ill_conditioning_matrix.index_.push(ill_conditioning_lp_e_row);
                ill_conditioning_matrix.value_.push(1.0);
            }
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
        }
        for i_row in 0..incumbent_lp.num_row_ {
            if basis.row_status[u(i_row)] != HighsBasisStatus::Basic {
                continue;
            }
            // Basic slack goes into conditioning LP
            basic_var.push(incumbent_lp.num_col_ + i_row);
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(-K_HIGHS_INF);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            ill_conditioning_matrix.index_.push(i_row);
            ill_conditioning_matrix.value_.push(-1.0);
            if !constraint {
                ill_conditioning_matrix.index_.push(ill_conditioning_lp_e_row);
                ill_conditioning_matrix.value_.push(1.0);
            }
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
        }
        if constraint {
            // Add the column e, and transpose the resulting matrix
            for i_row in 0..incumbent_lp.num_row_ {
                ill_conditioning_matrix.index_.push(i_row);
                ill_conditioning_matrix.value_.push(1.0);
            }
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_matrix.num_row_ = incumbent_lp.num_row_;
            ill_conditioning_matrix.num_col_ = incumbent_lp.num_row_ + 1;
            ill_conditioning_matrix.ensure_rowwise();
            ill_conditioning_matrix.format_ = MatrixFormat::Colwise;
        }
        // Now add the variables to measure the infeasibilities
        for i_row in 0..incumbent_lp.num_row_ {
            // Adding x_+ with cost 1
            ill_conditioning_lp.col_cost_.push(1.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            ill_conditioning_matrix.index_.push(i_row);
            ill_conditioning_matrix.value_.push(1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            // Subtracting x_- with cost 1
            ill_conditioning_lp.col_cost_.push(1.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            ill_conditioning_matrix.index_.push(i_row);
            ill_conditioning_matrix.value_.push(-1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
        }
        ill_conditioning_lp.num_col_ = 3 * incumbent_lp.num_row_;
        ill_conditioning_matrix.num_col_ = ill_conditioning_lp.num_col_;
        ill_conditioning_matrix.num_row_ = ill_conditioning_lp.num_row_;
    }

    /// `formIllConditioningLp1(ill_conditioning_lp, basic_var, constraint,
    /// ill_conditioning_bound)`: the LP of Klotz (2014) with the bound on
    /// the residual.
    pub(crate) fn form_ill_conditioning_lp1(&mut self, ill_conditioning_lp: &mut HighsLp, basic_var: &mut Vec<HighsInt>, constraint: bool, ill_conditioning_bound: f64) {
        let incumbent_num_row = self.model_.lp_.num_row_;
        //
        // Using notation from Klotz14
        //
        // For constraint view, conditioning LP minimizes the
        // infeasibilities of c7
        //
        // c4: B^Ty         -   s +   t   = 0
        // c1:    y - u + w               = 0
        // c7:        u + w               = 0
        // c6: e^Ty                       = 1
        // c5:               e^Ts + e^Tt <= eps
        // y free; u, w, s, t >= 0
        //
        // Column view uses B rather than B^T
        //
        // Set up offsets
        //
        let c4_offset: HighsInt = 0;
        let c1_offset: HighsInt = incumbent_num_row;
        let c7_offset: HighsInt = 2 * incumbent_num_row;
        let c6_offset: HighsInt = 3 * incumbent_num_row;
        let c5_offset: HighsInt = 3 * incumbent_num_row + 1;
        for _ in 0..c6_offset {
            ill_conditioning_lp.row_lower_.push(0.0);
            ill_conditioning_lp.row_upper_.push(0.0);
        }
        self.model_.lp_.a_matrix_.ensure_colwise();
        let incumbent_lp = &self.model_.lp_;
        let incumbent_matrix = &incumbent_lp.a_matrix_;
        let basis = &self.basis_;
        let ill_conditioning_matrix = &mut ill_conditioning_lp.a_matrix_;
        // Form the basis matrix and
        //
        // * For constraint view, add the identity matrix and vector of
        // * ones, and transpose the resulting matrix
        //
        // * For column view, add an identity matrix column and unit entry
        // * below each column
        //
        ill_conditioning_lp.num_col_ = 0;
        for i_col in 0..incumbent_lp.num_col_ {
            let c = u(i_col);
            if basis.col_status[c] != HighsBasisStatus::Basic {
                continue;
            }
            // Basic column goes into ill-conditioning LP, possibly with
            // identity matrix column for constraint y - u + w = 0 and unit
            // entry for e^Ty = 1
            basic_var.push(i_col);
            ill_conditioning_lp.col_names_.push(cat(&[b"y_", ill_conditioning_lp.num_col_.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(-K_HIGHS_INF);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            for i_el in incumbent_matrix.start_[c]..incumbent_matrix.start_[c + 1] {
                ill_conditioning_matrix.index_.push(incumbent_matrix.index_[u(i_el)]);
                ill_conditioning_matrix.value_.push(incumbent_matrix.value_[u(i_el)]);
            }
            if !constraint {
                // Add identity matrix column for constraint y - u + w = 0
                ill_conditioning_matrix.index_.push(c1_offset + ill_conditioning_lp.num_col_);
                ill_conditioning_matrix.value_.push(1.0);
                // Add unit entry for e^Ty = 1
                ill_conditioning_matrix.index_.push(c6_offset);
                ill_conditioning_matrix.value_.push(1.0);
            }
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
        }

        for i_row in 0..incumbent_num_row {
            if basis.row_status[u(i_row)] != HighsBasisStatus::Basic {
                continue;
            }
            // Basic slack goes into conditioning LP
            basic_var.push(incumbent_lp.num_col_ + i_row);
            ill_conditioning_lp.col_names_.push(cat(&[b"y_", ill_conditioning_lp.num_col_.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(-K_HIGHS_INF);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            ill_conditioning_matrix.index_.push(i_row);
            ill_conditioning_matrix.value_.push(-1.0);
            if !constraint {
                // Add identity matrix column for constraint y - u + w = 0
                ill_conditioning_matrix.index_.push(c1_offset + ill_conditioning_lp.num_col_);
                ill_conditioning_matrix.value_.push(1.0);
                // Add unit entry for e^Ty = 1
                ill_conditioning_matrix.index_.push(c6_offset);
                ill_conditioning_matrix.value_.push(1.0);
            }
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
        }
        // (num_col_ == incumbent_num_row: asserted)
        if constraint {
            // Add the identity matrix for constraint y - u + w = 0
            for i_row in 0..incumbent_num_row {
                ill_conditioning_matrix.index_.push(i_row);
                ill_conditioning_matrix.value_.push(1.0);
                let len = ill_conditioning_matrix.index_.len() as HighsInt;
                ill_conditioning_matrix.start_.push(len);
            }
            // Add the square zero matrix of c7
            for _ in 0..incumbent_num_row {
                let len = ill_conditioning_matrix.index_.len() as HighsInt;
                ill_conditioning_matrix.start_.push(len);
            }
            // Add the vector of ones for e^Ty = 1
            for i_row in 0..incumbent_num_row {
                ill_conditioning_matrix.index_.push(i_row);
                ill_conditioning_matrix.value_.push(1.0);
            }
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);

            // Transpose the resulting matrix
            ill_conditioning_matrix.num_col_ = c6_offset + 1;
            ill_conditioning_matrix.num_row_ = incumbent_num_row;
            ill_conditioning_matrix.ensure_rowwise();
            ill_conditioning_matrix.format_ = MatrixFormat::Colwise;
            ill_conditioning_matrix.num_col_ = incumbent_num_row;
            ill_conditioning_matrix.num_row_ = c6_offset + 1;
        }

        // (num_col_ == incumbent_num_row: asserted)
        ill_conditioning_lp.num_row_ = 3 * incumbent_num_row + 2;

        // Now add the variables u and w
        for i_row in 0..incumbent_num_row {
            // Adding u with cost 0
            ill_conditioning_lp.col_names_.push(cat(&[b"u_", i_row.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            // Contribution to c1: y - u + w = 0
            ill_conditioning_matrix.index_.push(c1_offset + i_row);
            ill_conditioning_matrix.value_.push(-1.0);
            // Contribution to c7: u + w = 0
            ill_conditioning_matrix.index_.push(c7_offset + i_row);
            ill_conditioning_matrix.value_.push(1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
            // Adding w with cost 0
            ill_conditioning_lp.col_names_.push(cat(&[b"w_", i_row.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            // Contribution to c1: y - u + w = 0
            ill_conditioning_matrix.index_.push(c1_offset + i_row);
            ill_conditioning_matrix.value_.push(1.0);
            // Contribution to c7: u + w = 0
            ill_conditioning_matrix.index_.push(c7_offset + i_row);
            ill_conditioning_matrix.value_.push(1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
        }
        // Now add the variables s and t
        for i_row in 0..incumbent_num_row {
            // Adding s with cost 0
            ill_conditioning_lp.col_names_.push(cat(&[b"s_", i_row.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            // Contribution to c4: B^Ty - s + t = 0
            ill_conditioning_matrix.index_.push(c4_offset + i_row);
            ill_conditioning_matrix.value_.push(-1.0);
            // Contribution to c5: e^Ts + e^Tt <= eps
            ill_conditioning_matrix.index_.push(c5_offset);
            ill_conditioning_matrix.value_.push(1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
            // Adding t with cost 0
            ill_conditioning_lp.col_names_.push(cat(&[b"t_", i_row.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(0.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            // Contribution to c4: B^Ty - s + t = 0
            ill_conditioning_matrix.index_.push(c4_offset + i_row);
            ill_conditioning_matrix.value_.push(1.0);
            // Contribution to c5: e^Ts + e^Tt <= eps
            ill_conditioning_matrix.index_.push(c5_offset);
            ill_conditioning_matrix.value_.push(1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
        }
        // Add the bounds for c6: e^Ty = 1
        ill_conditioning_lp.row_lower_.push(1.0);
        ill_conditioning_lp.row_upper_.push(1.0);
        // Add the bounds for c5: e^Ts + e^Tt <= eps
        // (ill_conditioning_bound > 0: asserted)
        ill_conditioning_lp.row_lower_.push(-K_HIGHS_INF);
        ill_conditioning_lp.row_upper_.push(ill_conditioning_bound);
        // (row bound sizes: asserted)

        // Now add the variables to measure the infeasibilities in
        //
        // c7: u + w = r^+ - r^-
        for i_row in 0..incumbent_num_row {
            // Adding r^+ with cost 1
            ill_conditioning_lp.col_names_.push(cat(&[b"IfsPlus_", i_row.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(1.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            ill_conditioning_matrix.index_.push(c7_offset + i_row);
            ill_conditioning_matrix.value_.push(-1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
            // Adding r^- with cost 1
            ill_conditioning_lp.col_names_.push(cat(&[b"IfsMinus_", i_row.to_string().as_bytes()]));
            ill_conditioning_lp.col_cost_.push(1.0);
            ill_conditioning_lp.col_lower_.push(0.0);
            ill_conditioning_lp.col_upper_.push(K_HIGHS_INF);
            ill_conditioning_matrix.index_.push(c7_offset + i_row);
            ill_conditioning_matrix.value_.push(1.0);
            let len = ill_conditioning_matrix.index_.len() as HighsInt;
            ill_conditioning_matrix.start_.push(len);
            ill_conditioning_lp.num_col_ += 1;
        }
        // (dimensions: asserted)
        ill_conditioning_matrix.num_col_ = ill_conditioning_lp.num_col_;
        ill_conditioning_matrix.num_row_ = ill_conditioning_lp.num_row_;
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

    /// `returnFromLexicographicOptimization(return_status,
    /// original_lp_num_row)`: deletes the objective constraints and keeps
    /// the model status and info of the last solve, without a basis or dual
    /// solution.
    pub(crate) fn return_from_lexicographic_optimization(&mut self, return_status: HighsStatus, original_lp_num_row: HighsInt) -> HighsStatus {
        // Save model_status_ and info_ since they are cleared by calling
        // deleteRows
        let model_status = self.model_status_;
        let info = self.info_.clone();
        let num_linear_objective = self.multi_linear_objective_.len();
        if num_linear_objective > 1 {
            let num_row = self.model_.lp_.num_row_;
            self.delete_rows_by_range(original_lp_num_row, num_row - 1);
            // Recover model_status_ and info_, and then account for lack of
            // basis or dual solution
            self.model_status_ = model_status;
            self.info_ = info;
            self.info_.objective_function_value = 0.0;
            self.info_.basis_validity = K_BASIS_VALIDITY_INVALID as HighsInt;
            self.info_.invalidate_dual_kkt();
            self.solution_.value_valid = true;
            let num_col = self.model_.lp_.num_col_;
            self.model_.lp_.col_cost_ = vec![0.0; u(num_col)];
            self.model_.lp_.has_infinite_cost_ = false;
        }
        return_status
    }

    /// `multiobjectiveSolve()`: blends the linear objectives by weight and
    /// solves once, or optimises them lexicographically by priority, each
    /// optimum (within its tolerances) becoming a constraint for the next.
    pub(crate) fn multiobjective_solve(&mut self) -> HighsStatus {
        let coeff_logging_size_limit: HighsInt = 10;
        let num_linear_objective = self.multi_linear_objective_.len();
        let opt_rc = self.options_.clone();

        // (num_linear_objective > 0: asserted)
        for i_obj in 0..num_linear_objective {
            if self.multi_linear_objective_[i_obj].coefficients.len() != u(self.model_.lp_.num_col_) {
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Error,
                    "Multiple linear objective coefficient vector %d has size incompatible with model\n",
                    &[Arg::I(i_obj as i32 as i64)],
                );
                return HighsStatus::Error;
            }
        }

        let num_col = self.model_.lp_.num_col_;
        {
            let o = opt_rc.borrow();
            highs_log_user(
                &o.log_options,
                HighsLogType::Info,
                "Solving with %d multiple linear objectives, %s\n",
                &[
                    Arg::I(num_linear_objective as i32 as i64),
                    Arg::S(if o.blend_multi_objectives { b"blending objectives by weight" } else { b"using lexicographic optimization by priority" }),
                ],
            );
            highs_log_user(
                &o.log_options,
                HighsLogType::Info,
                "Ix      weight      offset     abs_tol     rel_tol    priority%s\n",
                &[Arg::S(if num_col < coeff_logging_size_limit { b"   coefficients" } else { b"" })],
            );
            for i_obj in 0..num_linear_objective {
                let linear_objective = &self.multi_linear_objective_[i_obj];
                let mut multi_objective_log: Vec<u8> = highs_format_to_string(
                    "%2d %11.6g %11.6g %11.6g %11.6g %11d  ",
                    &[
                        Arg::I(i_obj as i32 as i64),
                        Arg::F(linear_objective.weight),
                        Arg::F(linear_objective.offset),
                        Arg::F(linear_objective.abs_tolerance),
                        Arg::F(linear_objective.rel_tolerance),
                        Arg::I(linear_objective.priority as i32 as i64),
                    ],
                );
                if num_col < coeff_logging_size_limit {
                    for i_col in 0..num_col {
                        multi_objective_log.extend_from_slice(&highs_format_to_string(
                            "%s c_{%1d} = %g",
                            &[Arg::S(if i_col == 0 { b"" } else { b"," }), Arg::I(i_col as i32 as i64), Arg::F(linear_objective.coefficients[u(i_col)])],
                        ));
                    }
                }
                multi_objective_log.push(b'\n');
                highs_log_user(&o.log_options, HighsLogType::Info, "%s", &[Arg::S(&multi_objective_log)]);
            }
        }
        // Solving with a different objective, but don't call
        // this->clearSolver() since this loses the current solution - that
        // may have been provided by the user (#2419). Just clear the dual
        // data.
        //
        self.clear_solver_dual_data();
        if opt_rc.borrow().blend_multi_objectives {
            // Objectives are blended by weight and minimized
            let lp = &mut self.model_.lp_;
            lp.offset_ = 0.0;
            lp.col_cost_ = vec![0.0; u(lp.num_col_)];
            for multi_linear_objective in &self.multi_linear_objective_ {
                lp.offset_ += multi_linear_objective.weight * multi_linear_objective.offset;
                for i_col in 0..u(lp.num_col_) {
                    lp.col_cost_[i_col] += multi_linear_objective.weight * multi_linear_objective.coefficients[i_col];
                }
            }
            lp.sense_ = ObjSense::Minimize;
            // The costs have changed, so determine whether any are infinite
            lp.has_infinite_cost_ = lp.has_infinite_cost(opt_rc.borrow().infinite_cost);

            let mut multi_objective_log: Vec<u8> = highs_format_to_string("Solving with blended objective", &[]);
            if lp.num_col_ < coeff_logging_size_limit {
                multi_objective_log.extend_from_slice(&highs_format_to_string(
                    ": %s %g",
                    &[Arg::S(if lp.sense_ == ObjSense::Minimize { b"min" } else { b"max" }), Arg::F(lp.offset_)],
                ));
                for i_col in 0..lp.num_col_ {
                    multi_objective_log.extend_from_slice(&highs_format_to_string(" + (%g) x[%d]", &[Arg::F(lp.col_cost_[u(i_col)]), Arg::I(i_col as i32 as i64)]));
                }
            }
            multi_objective_log.push(b'\n');
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "%s", &[Arg::S(&multi_objective_log)]);
            return self.optimize_model();
        }

        // Objectives are applied lexicographically
        if self.model_.is_qp() && num_linear_objective > 1 {
            // Lexicographic optimization with a single linear objective is
            // trivially standard optimization, so is OK
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Cannot perform non-trivial lexicographic optimization for QP\n",
                &[],
            );
            return HighsStatus::Error;
        }
        // Check whether there are repeated linear objective priorities
        if self.has_repeated_linear_objective_priorities(None) {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Repeated priorities for lexicographic optimization is illegal\n",
                &[],
            );
            return HighsStatus::Error;
        }
        let mut priority_objective: Vec<(HighsInt, HighsInt)> = Vec::with_capacity(num_linear_objective);
        for i_obj in 0..num_linear_objective {
            priority_objective.push((self.multi_linear_objective_[i_obj].priority, i_obj as HighsInt));
        }
        // std::sort by comparison (x1.first > x2.first): the priorities are
        // distinct (checked above), so the order is total
        priority_objective.sort_by(|a, b| b.0.cmp(&a.0));
        // Clear LP objective
        {
            let lp = &mut self.model_.lp_;
            lp.offset_ = 0.0;
            lp.col_cost_ = vec![0.0; u(lp.num_col_)];
            lp.has_infinite_cost_ = false;
        }
        let original_lp_num_row = self.model_.lp_.num_row_;
        let mut index: Vec<HighsInt> = vec![0; u(num_col)];
        let mut value: Vec<f64> = vec![0.0; u(num_col)];
        // Use the solution of one MIP to provide an integer feasible
        // solution of the next
        let mut solution = HighsSolution::default();
        for i_ix in 0..num_linear_objective {
            let priority = priority_objective[i_ix].0;
            let i_obj = u(priority_objective[i_ix].1);
            // Use this objective
            let linear_objective = self.multi_linear_objective_[i_obj].clone();
            {
                let lp = &mut self.model_.lp_;
                lp.offset_ = linear_objective.offset;
                lp.col_cost_ = linear_objective.coefficients.clone();
                // The costs have changed, so determine whether any are
                // infinite
                lp.has_infinite_cost_ = lp.has_infinite_cost(opt_rc.borrow().infinite_cost);
                lp.sense_ = if linear_objective.weight > 0.0 { ObjSense::Minimize } else { ObjSense::Maximize };
            }
            if self.model_.lp_.is_mip() && solution.value_valid {
                let set_solution_status = self.set_solution(&solution);
                if set_solution_status == HighsStatus::Error {
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Error,
                        "Failure to use one MIP to provide an integer feasible solution of the next\n",
                        &[],
                    );
                    return self.return_from_lexicographic_optimization(HighsStatus::Error, original_lp_num_row);
                }
                let (mut valid, mut integral, mut feasible) = (false, false, false);
                let _assess_primal_solution = self.assess_primal_solution(&mut valid, &mut integral, &mut feasible);
                if !valid || !integral || !feasible {
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Warning,
                        "Failure to use one MIP to provide an integer feasible solution of the next: status is valid = %s, integral = %s, feasible = %s\n",
                        &[
                            Arg::S(highs_bool_to_string(valid, 2).as_bytes()),
                            Arg::S(highs_bool_to_string(integral, 2).as_bytes()),
                            Arg::S(highs_bool_to_string(feasible, 2).as_bytes()),
                        ],
                    );
                }
            }
            {
                let lp = &self.model_.lp_;
                let mut multi_objective_log: Vec<u8> = highs_format_to_string("Solving with objective %d", &[Arg::I(i_obj as i32 as i64)]);
                if lp.num_col_ < coeff_logging_size_limit {
                    multi_objective_log.extend_from_slice(&highs_format_to_string(
                        ": %s %g",
                        &[Arg::S(if lp.sense_ == ObjSense::Minimize { b"min" } else { b"max" }), Arg::F(lp.offset_)],
                    ));
                    for i_col in 0..lp.num_col_ {
                        multi_objective_log.extend_from_slice(&highs_format_to_string(" + (%g) x[%d]", &[Arg::F(lp.col_cost_[u(i_col)]), Arg::I(i_col as i32 as i64)]));
                    }
                }
                multi_objective_log.push(b'\n');
                highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "%s", &[Arg::S(&multi_objective_log)]);
            }
            let optimize_model_status = self.optimize_model();
            if optimize_model_status == HighsStatus::Error {
                return self.return_from_lexicographic_optimization(HighsStatus::Error, original_lp_num_row);
            }
            if self.model_status_ != HighsModelStatus::Optimal {
                let status_string = self.model_status_to_string(self.model_status_);
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Warning,
                    "After priority %d solve, model status is %s\n",
                    &[Arg::I(priority as i32 as i64), Arg::S(status_string.as_bytes())],
                );
                return self.return_from_lexicographic_optimization(HighsStatus::Warning, original_lp_num_row);
            }
            if i_ix == num_linear_objective - 1 {
                break;
            }
            if self.model_.lp_.is_mip() {
                // Save the solution to provide an integer feasible solution
                // of the next MIP
                solution.col_value = self.solution_.col_value.clone();
                solution.value_valid = true;
            }
            // Add the constraint
            let mut nnz: HighsInt = 0;
            let lp = &self.model_.lp_;
            for i_col in 0..lp.num_col_ {
                let cost = lp.col_cost_[u(i_col)];
                if cost != 0.0 {
                    index[u(nnz)] = i_col;
                    value[u(nnz)] = cost;
                    nnz += 1;
                }
            }
            let objective = self.info_.objective_function_value;
            let mut lower_bound = -K_HIGHS_INF;
            let mut upper_bound = K_HIGHS_INF;
            if lp.sense_ == ObjSense::Minimize {
                // Minimizing, so set a greater upper bound than the objective
                if linear_objective.abs_tolerance >= 0.0 {
                    upper_bound = objective + linear_objective.abs_tolerance;
                }
                if linear_objective.rel_tolerance >= 0.0 {
                    if objective >= 0.0 {
                        // Guarantees objective of at least (1+t).f^*
                        //
                        // so ((1+t).f^*-f^*)/f^* = t
                        upper_bound = cxx::min(objective * (1.0 + linear_objective.rel_tolerance), upper_bound);
                    } else if objective < 0.0 {
                        // Guarantees objective of at least (1-t).f^*
                        //
                        // so ((1-t).f^*-f^*)/f^* = -t
                        upper_bound = cxx::min(objective * (1.0 - linear_objective.rel_tolerance), upper_bound);
                    }
                }
                upper_bound -= lp.offset_;
            } else {
                // Maximizing, so set a lesser lower bound than the objective
                if linear_objective.abs_tolerance >= 0.0 {
                    lower_bound = objective - linear_objective.abs_tolerance;
                }
                if linear_objective.rel_tolerance >= 0.0 {
                    if objective >= 0.0 {
                        // Guarantees objective of at most (1-t).f^*
                        //
                        // so ((1-t).f^*-f^*)/f^* = -t
                        lower_bound = cxx::max(objective * (1.0 - linear_objective.rel_tolerance), lower_bound);
                    } else if objective < 0.0 {
                        // Guarantees objective of at least (1+t).f^*
                        //
                        // so ((1+t).f^*-f^*)/f^* = t
                        lower_bound = cxx::max(objective * (1.0 + linear_objective.rel_tolerance), lower_bound);
                    }
                }
                lower_bound -= lp.offset_;
            }
            if lower_bound == -K_HIGHS_INF && upper_bound == K_HIGHS_INF {
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Warning,
                    "After priority %d solve, no objective constraint due to absolute tolerance being %g < 0, and relative tolerance being %g < 0\n",
                    &[Arg::I(priority as i32 as i64), Arg::F(linear_objective.abs_tolerance), Arg::F(linear_objective.rel_tolerance)],
                );
            }
            let mut multi_objective_log: Vec<u8> = highs_format_to_string("Add constraint for objective %d: ", &[Arg::I(i_obj as i32 as i64)]);
            if nnz < coeff_logging_size_limit {
                multi_objective_log.extend_from_slice(&highs_format_to_string("%g <= ", &[Arg::F(lower_bound)]));
                for i_el in 0..u(nnz) {
                    multi_objective_log.extend_from_slice(&highs_format_to_string(
                        "%s(%g) x[%d]",
                        &[Arg::S(if i_el > 0 { b" + " } else { b"" }), Arg::F(value[i_el]), Arg::I(index[i_el] as i32 as i64)],
                    ));
                }
                multi_objective_log.extend_from_slice(&highs_format_to_string(" <= %g\n", &[Arg::F(upper_bound)]));
            } else {
                multi_objective_log.extend_from_slice(&highs_format_to_string("Bounds [%g, %g]\n", &[Arg::F(lower_bound), Arg::F(upper_bound)]));
            }
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "%s", &[Arg::S(&multi_objective_log)]);
            let _add_row_status = self.add_row(lower_bound, upper_bound, nnz, Some(&index), Some(&value));
            // (kOk: asserted)
        }
        self.return_from_lexicographic_optimization(HighsStatus::Ok, original_lp_num_row)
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
