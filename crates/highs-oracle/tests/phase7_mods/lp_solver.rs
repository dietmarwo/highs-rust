//! Stage 7f: the LP solver object (program 5, `shim/phase7f.cpp`):
//! `solveLpSimplex` and the functions moved from Phase 5
//! (`formSimplexLpBasisAndFactor`, `accommodateAlienBasis`,
//! `getRangingData`, `debugHighsLpSolution`,
//! `resetModelStatusAndHighsInfo(HighsLpSolverObject&)`).
//!
//! The state is what a `Highs` object holds for an LP; each operation
//! builds a `HighsLpSolverObject` over it, as `Highs` does for each call.
//! Operations that `Highs` performs around those calls (passing a model,
//! setting a basis, changing costs or bounds) are plumbing written the same
//! way on both sides, so that every state is one HiGHS can reach. After
//! each operation the whole state is dumped; `solveLpSimplex` is traced per
//! iteration through the simplex interrupt callback, as in program 4.
//!
//! The analysis is not dumped (H47): `solveLpSimplex` calls `HEkk::solve`
//! from a frame that earlier calls have written, so the solvers' members
//! without initialisers that are only copied into the analysis hold
//! indeterminate values in the reference (see `simplex::happ`).

use super::*;
use highs_oracle::ffi7f::run as run7f;
use highs_rust::lp_data::hconst::{HighsDebugStatus, K_SOLUTION_STATUS_FEASIBLE};
use highs_rust::lp_data::highs_callback::{HighsCallbackInput, HighsCallbackOutput};
use highs_rust::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use highs_rust::lp_data::highs_ranging::{get_ranging_data, HighsRanging, HighsRangingRecord};
use highs_rust::lp_data::highs_records::RecordValue;
use highs_rust::lp_data::highs_records_table::INFO_RECORDS;
use highs_rust::lp_data::highs_solution::{accommodate_alien_basis, form_simplex_lp_basis_and_factor, is_basis_right_size, reset_model_status_and_highs_info_object};
use highs_rust::lp_data::highs_solution_debug::debug_highs_lp_solution;
use highs_rust::lp_data::hstruct::{HighsProfiling, HighsProfilingRecord};
use highs_rust::simplex::happ::solve_lp_simplex;
use std::collections::BTreeMap;

const PROG: i32 = 5;

/// Mirror of the shim's `LState`. The callback, options, timer and
/// profiling are the shared handles that the solver object passes on.
#[derive(Clone)]
pub(super) struct LState {
    options: Rc<RefCell<HighsOptions>>,
    timer: Rc<RefCell<HighsTimer>>,
    callback: Rc<RefCell<HighsCallback>>,
    pub(super) lp: HighsLp,
    pub(super) basis: HighsBasis,
    pub(super) solution: HighsSolution,
    pub(super) info: HighsInfo,
    pub(super) ekk: HEkk,
    ranging: HighsRanging,
    profiling: Rc<RefCell<HighsProfiling>>,
    pub(super) model_status: HighsModelStatus,
    /// What the trace hook and the callback write (see `EState`).
    trace: Rc<RefCell<Dump>>,
    interrupt_at: Rc<Cell<i64>>,
}

impl LState {
    fn new(opt: &HighsOptions) -> Self {
        let mut opt = opt.clone();
        opt.timeless_log = true;
        let sub_solver = opt.log_dev_level.get() > 0;
        let trace = Rc::new(RefCell::new(Dump::default()));
        let mut ekk = HEkk::new();
        let t = trace.clone();
        ekk.iteration_trace = Some(Rc::new(move |e: &HEkk| dump_ekk(&mut t.borrow_mut(), e)));
        let timer = Rc::new(RefCell::new(HighsTimer::new()));
        let mut profiling = HighsProfiling::default();
        profiling.multi_threaded = false;
        profiling.initialize(timer.clone(), sub_solver, false);
        LState {
            options: Rc::new(RefCell::new(opt)),
            timer,
            callback: Rc::new(RefCell::new(HighsCallback::new())),
            lp: HighsLp::default(),
            basis: HighsBasis::default(),
            solution: HighsSolution::default(),
            info: HighsInfo::new(),
            ekk,
            ranging: HighsRanging::default(),
            profiling: Rc::new(RefCell::new(profiling)),
            model_status: HighsModelStatus::Notset,
            trace,
            interrupt_at: Rc::new(Cell::new(0)),
        }
    }
}

fn install_lp_callback(st: &mut LState, install: bool, active: bool) {
    let mut cb = st.callback.borrow_mut();
    cb.user_callback = if install {
        let t = st.trace.clone();
        let interrupt_at = st.interrupt_at.clone();
        Some(Rc::new(move |ty: i32, msg: &[u8], out: &HighsCallbackOutput, inp: &mut HighsCallbackInput| {
            let mut d = t.borrow_mut();
            d.i("cb.type", ty as i64);
            d.str("cb.message", msg);
            d.i("cb.simplex_iteration_count", out.simplex_iteration_count as i64);
            let at = interrupt_at.get();
            inp.user_interrupt = at > 0 && out.simplex_iteration_count as i64 >= at;
        }))
    } else {
        None
    };
    cb.active[K_CALLBACK_SIMPLEX_INTERRUPT as usize] = active;
}

fn dump_lp(o: &mut Dump, lp: &HighsLp) {
    o.i("inc.num_col_", lp.num_col_ as i64);
    o.i("inc.num_row_", lp.num_row_ as i64);
    o.vd("inc.col_cost_", &lp.col_cost_);
    o.vd("inc.col_lower_", &lp.col_lower_);
    o.vd("inc.col_upper_", &lp.col_upper_);
    o.vd("inc.row_lower_", &lp.row_lower_);
    o.vd("inc.row_upper_", &lp.row_upper_);
    highs_oracle::dump::dump_matrix(o, "inc.a_matrix_.", &lp.a_matrix_);
    o.i("inc.sense_", lp.sense_ as i64);
    o.d("inc.offset_", lp.offset_);
    o.str("inc.model_name_", &lp.model_name_);
    o.i("inc.col_names_", lp.col_names_.len() as i64);
    o.i("inc.row_names_", lp.row_names_.len() as i64);
    o.i("inc.scale_.strategy", lp.scale_.strategy as i64);
    o.i("inc.scale_.has_scaling", lp.scale_.has_scaling as i64);
    o.i("inc.scale_.num_col", lp.scale_.num_col as i64);
    o.i("inc.scale_.num_row", lp.scale_.num_row as i64);
    o.d("inc.scale_.cost", lp.scale_.cost);
    o.vd("inc.scale_.col", &lp.scale_.col);
    o.vd("inc.scale_.row", &lp.scale_.row);
    o.i("inc.is_scaled_", lp.is_scaled_ as i64);
    o.i("inc.is_moved_", lp.is_moved_ as i64);
}

fn dump_hinfo(o: &mut Dump, info: &HighsInfo) {
    o.i("info.valid", info.valid as i64);
    for (k, spec) in INFO_RECORDS.iter().enumerate() {
        let key = format!("info.{}", spec.name);
        match info.record_value(k) {
            RecordValue::Int64(v) => o.i(&key, v),
            RecordValue::Int(v) => o.i(&key, v as i64),
            RecordValue::Double(v) => o.d(&key, v),
        }
    }
}

fn dump_ranging_record(o: &mut Dump, p: &str, r: &HighsRangingRecord) {
    o.vd(&format!("{p}.value_"), &r.value_);
    o.vd(&format!("{p}.objective_"), &r.objective_);
    o.vi(&format!("{p}.in_var_"), &r.in_var_);
    o.vi(&format!("{p}.ou_var_"), &r.ou_var_);
}

fn dump_ranging(o: &mut Dump, r: &HighsRanging) {
    o.i("ranging.valid", r.valid as i64);
    dump_ranging_record(o, "ranging.col_cost_up", &r.col_cost_up);
    dump_ranging_record(o, "ranging.col_cost_dn", &r.col_cost_dn);
    dump_ranging_record(o, "ranging.col_bound_up", &r.col_bound_up);
    dump_ranging_record(o, "ranging.col_bound_dn", &r.col_bound_dn);
    dump_ranging_record(o, "ranging.row_bound_up", &r.row_bound_up);
    dump_ranging_record(o, "ranging.row_bound_dn", &r.row_bound_dn);
}

fn dump_profiling_record(o: &mut Dump, p: &str, v: &[HighsProfilingRecord]) {
    o.i(&format!("{p}.size"), v.len() as i64);
    for r in v {
        o.vi(&format!("{p}.num_call"), &r.num_call);
        o.vd(&format!("{p}.run_time"), &r.run_time);
        o.vd(&format!("{p}.start_time"), &r.start_time);
    }
}

fn dump_profiling(o: &mut Dump, p: &HighsProfiling) {
    o.i("profiling.multi_threaded", p.multi_threaded as i64);
    o.i("profiling.sub_solver_", p.sub_solver_ as i64);
    o.i("profiling.mip_", p.mip_ as i64);
    o.i("profiling.num_profiling_clock_", p.num_profiling_clock_ as i64);
    o.vs("profiling.name", &p.name);
    o.vi("profiling.submip", &p.submip);
    dump_profiling_record(o, "profiling.record", &p.record);
    dump_profiling_record(o, "profiling.submip_record", &p.submip_record);
    o.i("profiling.initialized", p.initialized as i64);
}

fn dump_state(o: &mut Dump, st: &LState) {
    o.i("model_status", st.model_status as i64);
    dump_lp(o, &st.lp);
    dump_highs_basis(o, &st.basis);
    dump_solution(o, &st.solution);
    dump_hinfo(o, &st.info);
    dump_ranging(o, &st.ranging);
    dump_profiling(o, &st.profiling.borrow());
    dump_ekk(o, &st.ekk);
}

/// `Highs::invalidateModelStatusSolutionAndInfo` (the parts the state holds).
fn invalidate_status_solution_info(st: &mut LState) {
    use highs_rust::lp_data::hconst::{K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT, K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE, K_SOLUTION_STATUS_NONE};
    st.model_status = HighsModelStatus::Notset;
    st.ranging.invalidate();
    st.info.invalidate();
    let i = &mut st.info;
    i.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    i.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    i.num_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
    i.max_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    i.sum_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    i.num_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
    i.max_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    i.sum_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    st.solution.invalidate();
}

/// `Highs::forceHighsSolutionBasisSize`.
fn force_solution_basis_size(st: &mut LState) {
    use highs_rust::lp_data::hconst::{K_BASIS_VALIDITY_INVALID, K_SOLUTION_STATUS_NONE};
    let (nc, nr) = (st.lp.num_col_ as usize, st.lp.num_row_ as usize);
    let s = &mut st.solution;
    if s.col_value.len() < nc || s.row_value.len() < nr {
        s.value_valid = false;
        st.info.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    }
    s.col_value.resize(nc, 0.0);
    s.row_value.resize(nr, 0.0);
    if s.col_dual.len() < nc || s.row_dual.len() < nr {
        s.dual_valid = false;
        st.info.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
    }
    s.col_dual.resize(nc, 0.0);
    s.row_dual.resize(nr, 0.0);
    let b = &mut st.basis;
    if b.col_status.len() != nc || b.row_status.len() != nr {
        b.valid = false;
        b.useful = false;
        st.info.basis_validity = K_BASIS_VALIDITY_INVALID as HighsInt;
    }
    b.col_status.resize(nc, HighsBasisStatus::Nonbasic);
    b.row_status.resize(nr, HighsBasisStatus::Basic);
}

fn read_statuses(r: &mut Reader) -> Vec<HighsBasisStatus> {
    r.vi::<HighsInt>().into_iter().map(status).collect()
}

/// 13: options that program 4 does not set.
fn set_option_f(r: &mut Reader, o: &mut HighsOptions) {
    match r.i() {
        0 => o.simplex_scale_strategy = hint(r),
        1 => o.simplex_unscaled_solution_strategy = hint(r),
        2 => o.simplex_dualize_strategy = hint(r),
        3 => o.simplex_permute_strategy = hint(r),
        4 => o.log_dev_level.set(hint(r)),
        5 => o.objective_target = r.d(),
        6 => o.simplex_crash_strategy = hint(r),
        _ => o.allowed_matrix_scale_factor = hint(r),
    }
}

/// Runs `f` on a solver object over the state (with `basis` as its basis),
/// as `Highs` builds one for a call; the model status is the state's.
fn with_solver_object<R>(
    st: &mut LState,
    basis: Option<&mut HighsBasis>,
    f: impl FnOnce(&mut HighsLpSolverObject) -> R,
) -> R {
    let LState { lp, basis: own_basis, solution, info, ekk, callback, options, timer, profiling, model_status, .. } = st;
    let basis = match basis {
        Some(b) => b,
        None => own_basis,
    };
    let mut so = HighsLpSolverObject::new(lp, basis, solution, info, ekk, callback.clone(), options.clone(), timer.clone());
    so.set_profiling(profiling.clone());
    so.model_status_ = *model_status;
    let r = f(&mut so);
    *model_status = so.model_status_;
    r
}

fn step_lp_solver(st: &mut LState, r: &mut Reader, o: &mut Dump) {
    let op = r.i();
    o.i("op", op);
    match op {
        0 => {
            st.lp = read_lp(r);
            if r.i() != 0 {
                st.lp.col_names_ = (0..st.lp.num_col_).map(|k| format!("c{k}").into_bytes()).collect();
                st.lp.row_names_ = (0..st.lp.num_row_).map(|k| format!("r{k}").into_bytes()).collect();
            }
            invalidate_status_solution_info(st);
            st.info.basis_validity = highs_rust::lp_data::hconst::K_BASIS_VALIDITY_INVALID as HighsInt;
            st.basis.invalidate();
            st.ekk.invalidate();
            st.ekk.clear();
            force_solution_basis_size(st);
        }
        1 => set_option(r, &mut st.options.borrow_mut()),
        2 => {
            st.basis.valid = r.i() != 0;
            st.basis.alien = r.i() != 0;
            st.basis.useful = r.i() != 0;
            st.basis.col_status = read_statuses(r);
            st.basis.row_status = read_statuses(r);
            st.ekk.update_status(LpAction::NewBasis);
        }
        3 => {
            let mut basis = HighsBasis::default();
            basis.col_status = read_statuses(r);
            basis.row_status = read_statuses(r);
            if st.lp.num_row_ == 0 {
                for c in 0..st.lp.num_col_ as usize {
                    st.basis.col_status[c] =
                        if basis.col_status[c] == HighsBasisStatus::Basic { HighsBasisStatus::Nonbasic } else { basis.col_status[c] };
                }
                st.basis.alien = false;
            } else {
                if !is_basis_right_size(&st.lp, &basis) {
                    o.i("status", -1);
                    return;
                }
                let mut modifiable_basis = basis;
                modifiable_basis.was_alien = true;
                let status = with_solver_object(st, Some(&mut modifiable_basis), |so| form_simplex_lp_basis_and_factor(so, false));
                o.i("status", status as i64);
                if status != HighsStatus::Ok {
                    return;
                }
                st.basis = modifiable_basis;
            }
            st.basis.valid = true;
            st.basis.useful = true;
            st.ekk.update_status(LpAction::NewBasis);
        }
        4 => {
            let install = r.i() != 0;
            let active = r.i() != 0;
            install_lp_callback(st, install, active);
            st.interrupt_at.set(r.i());
            let status = with_solver_object(st, None, solve_lp_simplex);
            let traced = std::mem::take(&mut st.trace.borrow_mut().s);
            o.s.extend_from_slice(&traced);
            o.i("status", status as i64);
        }
        5 => {
            let only_from_known_basis = r.i() != 0;
            let status = with_solver_object(st, None, |so| form_simplex_lp_basis_and_factor(so, only_from_known_basis));
            o.i("status", status as i64);
        }
        6 => with_solver_object(st, None, accommodate_alien_basis),
        7 => {
            let mut ranging = std::mem::take(&mut st.ranging);
            let status = with_solver_object(st, None, |so| get_ranging_data(&mut ranging, so));
            st.ranging = ranging;
            o.i("status", status as i64);
        }
        8 => {
            let message = s_of(r);
            let status: HighsDebugStatus = with_solver_object(st, None, |so| debug_highs_lp_solution(&message, so));
            o.i("status", status as i64);
        }
        9 => with_solver_object(st, None, reset_model_status_and_highs_info_object),
        10 => {
            let col: Vec<HighsInt> = r.vi();
            let cost = r.vd();
            for (k, &c) in col.iter().enumerate() {
                st.lp.col_cost_[c as usize] = cost[k];
            }
            invalidate_status_solution_info(st);
            st.ekk.update_status(LpAction::NewCosts);
        }
        11 => {
            let columns = r.i() != 0;
            let ix: Vec<HighsInt> = r.vi();
            let lower = r.vd();
            let upper = r.vd();
            for (k, &i) in ix.iter().enumerate() {
                let i = i as usize;
                if columns {
                    st.lp.col_lower_[i] = lower[k];
                    st.lp.col_upper_[i] = upper[k];
                } else {
                    st.lp.row_lower_[i] = lower[k];
                    st.lp.row_upper_[i] = upper[k];
                }
            }
            invalidate_status_solution_info(st);
            st.ekk.update_status(LpAction::NewBounds);
        }
        12 => {
            let sub_solver = r.i() != 0;
            let mut p = st.profiling.borrow_mut();
            p.clear();
            p.multi_threaded = false;
            p.initialize(st.timer.clone(), sub_solver, false);
        }
        13 => set_option_f(r, &mut st.options.borrow_mut()),
        // Stage 8a (HighsSolve.cpp): see `solve_lp`.
        14..=21 => solve_lp::step_8a(st, r, o, op),
        _ => unreachable!("op {op}"),
    }
}

fn run_lp_solver(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut st = LState::new(opt);
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_lp_solver(&mut st, &mut r, &mut o);
        dump_state(&mut o, &st);
    }
    dump_nla(&mut o, &st.ekk.simplex_nla_);
    o
}

// ---------------------------------------------------------------------
// The generator: as `EGen`, operations are tried on a shadow run of the
// port and kept only where the port notes no undefined behaviour of the
// original and does not panic.

thread_local! {
    /// Solves: tried, rejected; accepted by outcome (model status).
    static LP_SOLVES: RefCell<(u64, u64)> = const { RefCell::new((0, 0)) };
    static LP_OUTCOMES: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
    /// Rejected operations by operation and first note.
    static LP_REJECTIONS: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
    /// Accepted operations by code.
    static LP_OPS: RefCell<[u64; 22]> = const { RefCell::new([0; 22]) };
    static LP_SIZES: RefCell<(u64, u64)> = const { RefCell::new((0, 0)) };
}

pub(super) struct LGen {
    pub(super) st: LState,
    pub(super) p: Prog,
    pub(super) last_notes: Vec<&'static str>,
    solves: u64,
    solves_rejected: u64,
}

impl LGen {
    fn new(opt: &HighsOptions) -> Self {
        LGen { st: LState::new(opt), p: Prog::default(), last_notes: Vec::new(), solves: 0, solves_rejected: 0 }
    }

    /// Runs `one` on the shadow; keeps it if the port noted no undefined
    /// behaviour of the original and did not panic, else restores the state.
    pub(super) fn try_op(&mut self, one: Prog) -> bool {
        if std::env::var("HIGHS_ORACLE_GEN_TRACE").is_ok() {
            eprintln!("gen op: ia {:?} da {:?}", &one.ia[..one.ia.len().min(12)], &one.da[..one.da.len().min(12)]);
        }
        // solveLpSimplex and formSimplexLpBasisAndFactor use a simplex basis
        // the HEkk instance has: an inconsistent one (left by a failed
        // factorization of a singular basis, see H55) makes the solver read
        // past its arrays (H44).
        let op = one.ia[0];
        if (op == 4 || op == 5 || op == 15) && self.st.ekk.status_.has_basis && !basis_consistent(&self.st.ekk) {
            self.last_notes = vec!["H55: the HEkk basis is inconsistent"];
            LP_REJECTIONS.with(|c| *c.borrow_mut().entry(format!("op {op}: H55: the HEkk basis is inconsistent")).or_insert(0) += 1);
            return false;
        }
        let saved = self.st.clone();
        let saved_opt = {
            let o = self.st.options.borrow();
            (o.clone(), o.output_flag.get(), o.log_dev_level.get())
        };
        let saved_profiling = self.st.profiling.borrow().clone();
        let saved_timer = {
            let t = self.st.timer.borrow();
            (t.num_clock, t.clock_num_call.clone(), t.clock_start.clone(), t.clock_time.clone(), t.clock_names.clone())
        };
        silent_panics();
        SILENT_PANIC.with(|c| c.set(true));
        // (The notes made before a panic are kept: they name its cause.)
        let (caught, mut notes) = ub::capture(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                capture_printf(|| {
                    let mut r = Reader::new(&one);
                    let mut o = Dump::default();
                    while r.more() {
                        step_lp_solver(&mut self.st, &mut r, &mut o);
                    }
                })
            }))
        });
        SILENT_PANIC.with(|c| c.set(false));
        let panicked = caught.is_err();
        if panicked {
            notes.push("panic");
        }
        if panicked {
            if let Ok(dir) = std::env::var("HIGHS_ORACLE_PANIC_DIR") {
                // The program up to and with the operation that panicked
                // (for `lp_simplex_panic_replay`).
                let k = PANIC_FILES.with(|c| {
                    let v = c.get();
                    c.set(v + 1);
                    v
                });
                let dev = self.st.options.borrow().log_dev_level.get();
                let text = format!(
                    "{:?}\n{:?}\n{:?}\n{}\n{:?}\n",
                    [&self.p.ia[..], &one.ia[..]].concat(),
                    [&self.p.da[..], &one.da[..]].concat().iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                    [&self.p.sa[..], &one.sa[..]].concat(),
                    dev,
                    notes
                );
                std::fs::write(format!("{dir}/lp_panic{k}.txt"), text).unwrap();
            }
        }
        if !notes.is_empty() {
            self.last_notes = notes.clone();
            if std::env::var("HIGHS_ORACLE_GEN_NOTES").is_ok() {
                eprintln!("gen op rejected: ia {:?}: {:?}", &one.ia[..one.ia.len().min(3)], notes);
            }
            LP_REJECTIONS.with(|c| *c.borrow_mut().entry(format!("op {op}: {}", notes[0])).or_insert(0) += 1);
            self.st = saved;
            {
                let mut o = self.st.options.borrow_mut();
                *o = saved_opt.0;
                o.output_flag.set(saved_opt.1);
                o.log_dev_level.set(saved_opt.2);
            }
            *self.st.profiling.borrow_mut() = saved_profiling;
            let mut t = self.st.timer.borrow_mut();
            t.num_clock = saved_timer.0;
            t.clock_num_call = saved_timer.1;
            t.clock_start = saved_timer.2;
            t.clock_time = saved_timer.3;
            t.clock_names = saved_timer.4;
            return false;
        }
        LP_OPS.with(|c| c.borrow_mut()[op as usize] += 1);
        self.p.ia.extend_from_slice(&one.ia);
        self.p.da.extend_from_slice(&one.da);
        self.p.sa.extend_from_slice(&one.sa);
        true
    }

    pub(super) fn op(&mut self, f: impl FnOnce(&mut Prog)) -> bool {
        let mut one = Prog::default();
        f(&mut one);
        self.try_op(one)
    }

    fn dims(&self) -> (HighsInt, HighsInt) {
        (self.st.lp.num_col_, self.st.lp.num_row_)
    }

    /// Loads `lp` (op 0), unscaled or with scale factors not applied, with
    /// names or not.
    fn load(&mut self, g: &mut Gen, lp: &HighsLp) -> bool {
        let mode = if g.coin(25) { 1 } else { 0 };
        // Names mostly where the ranging file is printed (it reads them).
        let names = g.coin(if self.st.options.borrow().log_dev_level.get() > 0 { 95 } else { 40 });
        self.op(|one| {
            encode_lp(one, lp);
            one.i(mode);
            if mode != 0 {
                let col: Vec<f64> = (0..lp.num_col_).map(|_| pick(g, &[1.0, 0.5, 2.0, 4.0, 0.125])).collect();
                let row: Vec<f64> = (0..lp.num_row_).map(|_| pick(g, &[1.0, 2.0, 0.25, 8.0])).collect();
                one.i(g.below(6) as i64).d(pick(g, &[1.0, 2.0, 0.5])).vd(&col).vd(&row);
            }
            one.i(names as i64);
        })
    }

    /// An option of program 4 (op 1) that the simplex reads.
    fn option(&mut self, g: &mut Gen) {
        let key = pick(g, &[0, 0, 0, 1, 2, 4, 5, 7, 8, 8, 10, 12, 17, 21, 21, 24, 24, 25, 27, 27, 31, 32, 9]);
        self.op(|one| {
            one.i(1).i(key);
            match key {
                0 => one.i(pick(g, &[1, 1, 0, 2, 3, 4, 4, 4])),
                1 | 32 => one.i(g.range_i64(-1, 2)),
                2 => one.i(g.below(4) as i64),
                4 | 5 => one.d(pick(g, &[1e-7, 1e-7, 1e-9, 1e-5, 1e-3])),
                7 => one.d(pick(g, &[f64::INFINITY, f64::INFINITY, -1.0])),
                8 => one.i(pick(g, &[1000, 0, 1, 3, 10, 25])),
                9 => one.i(pick(g, &[1, 1, 2, 5])),
                10 => one.d(pick(g, &[1.0, 0.0, 2.5])),
                12 => one.i(g.below(5) as i64),
                17 => one.i(if g.coin(15) { pick(g, &[1, -1]) } else { 0 }),
                21 => one.i(g.coin(50) as i64),
                24 => one.i(pick(g, &[0, 0, 1, 2, 3])),
                27 => one.d(pick(g, &[f64::INFINITY, 0.0, -5.0, 10.0, 1e3])),
                // The analysis without its timers, summary and run-time
                // data, which copy the solvers' pivot data (H47).
                31 => one.i(pick(g, &[0, 0, 1])),
                _ => one.i(1),
            };
        });
    }

    /// An option of op 13 (scaling, unscaled solution, dualize, permute,
    /// log level, objective target, crash, matrix scale factor).
    fn option_f(&mut self, g: &mut Gen) {
        let key = pick(g, &[0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7]);
        self.op(|one| {
            one.i(13).i(key);
            match key {
                0 => one.i(g.below(6) as i64),
                1 => one.i(g.below(3) as i64),
                2 | 3 => one.i(g.range_i64(-1, 1)),
                4 => one.i(pick(g, &[0, 0, 1, 2, 3])),
                5 => one.d(pick(g, &[f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, -10.0, 5.0])),
                6 => one.i(g.below(3) as i64),
                _ => one.i(pick(g, &[20, 20, 5, 0])),
            };
        });
    }

    /// The caps that keep the dumps bounded: an iteration limit, and a trace
    /// frequency that grows with the model.
    pub(super) fn caps(&mut self) {
        let ntot = (self.st.lp.num_col_ + self.st.lp.num_row_) as usize;
        if self.st.options.borrow().simplex_iteration_limit > 1000 {
            self.op(|one| {
                one.i(1).i(8).i(1000);
            });
        }
        let min_frequency = match ntot {
            0..=30 => 1,
            31..=80 => 5,
            81..=300 => 20,
            301..=1000 => 100,
            _ => 250,
        };
        if self.st.options.borrow().simplex_callback_frequency < min_frequency {
            self.op(|one| {
                one.i(1).i(9).i(min_frequency as i64);
            });
        }
    }

    /// `solveLpSimplex` (op 4), with the trace callback mostly installed.
    fn solve(&mut self, g: &mut Gen) -> bool {
        self.caps();
        let interrupt_at = if g.coin(8) { 1 + g.below(30) as i64 } else { 0 };
        let (install, active) = (g.coin(90), g.coin(92));
        self.solve_with(install, active, interrupt_at)
    }

    pub(super) fn solve_with(&mut self, install: bool, active: bool, interrupt_at: i64) -> bool {
        self.solves += 1;
        let accepted = self.op(|one| {
            one.i(4).i(install as i64).i(active as i64).i(interrupt_at);
        });
        if accepted {
            let outcome = util_model_status(self.st.model_status);
            LP_OUTCOMES.with(|c| *c.borrow_mut().entry(outcome).or_insert(0) += 1);
        } else {
            self.solves_rejected += 1;
        }
        accepted
    }

    /// A HiGHS basis as it is (op 2): consistent and valid, useful but not
    /// validated (any number of basic variables), or neither.
    fn raw_basis(&mut self, g: &mut Gen) {
        let (nc, nr) = self.dims();
        let n = (nc + nr) as usize;
        let kind = g.below(3);
        let num_basic = if kind == 0 { nr as usize } else { (g.below(nr as u64 + 3) as usize).min(n) };
        let st = random_statuses(g, n, num_basic);
        let (valid, alien, useful) = match kind {
            0 => (true, g.coin(20), true),
            1 => (false, g.coin(50), true),
            _ => (false, true, false),
        };
        self.op(|one| {
            one.i(2).i(valid as i64).i(alien as i64).i(useful as i64).vi(&st[..nc as usize]).vi(&st[nc as usize..]);
        });
    }

    /// `Highs::setBasis` with an alien basis (op 3): any number of basic
    /// variables, sometimes of the wrong size.
    fn alien_basis(&mut self, g: &mut Gen) {
        let (nc, nr) = self.dims();
        let n = (nc + nr) as usize;
        let num_basic = (g.below(nr as u64 + 3) as usize).min(n);
        let st = random_statuses(g, n, num_basic);
        // (Highs::setBasis does not check the size of a basis for an LP
        // without rows: it reads past a short one.)
        let short = g.coin(5) && nc > 0 && nr > 0;
        self.op(|one| {
            one.i(3).vi(&st[..nc as usize - short as usize]).vi(&st[nc as usize..]);
        });
    }

    /// `Highs::changeColsCost` (op 10).
    fn change_costs(&mut self, g: &mut Gen) {
        let nc = self.st.lp.num_col_;
        if nc == 0 {
            return;
        }
        let k = 1 + g.below(3.min(nc as u64)) as usize;
        let cols: Vec<i64> = (0..k).map(|_| g.below(nc as u64) as i64).collect();
        let costs: Vec<f64> = (0..k).map(|_| e_cost(g)).collect();
        self.op(|one| {
            one.i(10).vi(&cols).vd(&costs);
        });
    }

    /// `Highs::changeColsBounds` or `changeRowsBounds` (op 11), with bounds
    /// of the same kind (fixed, boxed, one-sided), of variables whose HiGHS
    /// status is definite, and only where Highs then invalidates the
    /// solution (a useful basis or no feasible solution).
    fn change_bounds(&mut self, g: &mut Gen) {
        let st = &self.st;
        if !(st.basis.useful || st.info.primal_solution_status != K_SOLUTION_STATUS_FEASIBLE as HighsInt) {
            return;
        }
        let columns = g.coin(50);
        let dim = if columns { st.lp.num_col_ } else { st.lp.num_row_ } as u64;
        if dim == 0 {
            return;
        }
        let mut ix = Vec::new();
        let mut lo = Vec::new();
        let mut up = Vec::new();
        for _ in 0..1 + g.below(3) {
            let i = g.below(dim) as usize;
            if ix.contains(&(i as i64)) {
                continue;
            }
            let (l, u, status) = if columns {
                (st.lp.col_lower_[i], st.lp.col_upper_[i], st.basis.col_status.get(i).copied())
            } else {
                (st.lp.row_lower_[i], st.lp.row_upper_[i], st.basis.row_status.get(i).copied())
            };
            if st.basis.valid && status == Some(HighsBasisStatus::Nonbasic) {
                continue;
            }
            let d = pick(g, &[-1.0, -0.5, 0.5, 1.0, 2.0]);
            let (nl, nu) = if l == u {
                (l + d, l + d)
            } else if l > f64::NEG_INFINITY && u < f64::INFINITY {
                let nl = l + d;
                let nu = (u + pick(g, &[-0.5, 0.0, 1.0])).max(nl + 0.5);
                (nl, nu)
            } else if l > f64::NEG_INFINITY {
                (l + d, u)
            } else if u < f64::INFINITY {
                (l, u + d)
            } else {
                continue;
            };
            ix.push(i as i64);
            lo.push(nl);
            up.push(nu);
        }
        if ix.is_empty() {
            return;
        }
        self.op(|one| {
            one.i(11).i(columns as i64).vi(&ix).vd(&lo).vd(&up);
        });
    }

    /// One of the operations between solves.
    fn step(&mut self, g: &mut Gen) {
        let (nc, nr) = self.dims();
        match g.below(22) {
            0..=2 => self.option(g),
            3 | 4 => self.option_f(g),
            5 | 6 => self.change_costs(g),
            7 | 8 => self.change_bounds(g),
            9 => self.raw_basis(g),
            10 | 20 => self.alien_basis(g),
            11 | 21 => {
                // Highs::getBasicVariables: a valid basis without an invert.
                if self.st.basis.valid && !self.st.ekk.status_.has_invert {
                    let flag = g.coin(70);
                    self.op(|one| {
                        one.i(5).i(flag as i64);
                    });
                }
            }
            12 => {
                if !self.st.basis.alien && g.coin(50) {
                    self.raw_basis(g);
                }
                // (Not without rows: Highs::setBasis handles that case
                // itself, and the factorization reads past its arrays.)
                let b = &self.st.basis;
                if nr > 0 && b.alien && b.col_status.len() >= nc as usize && b.row_status.len() >= nr as usize {
                    self.op(|one| {
                        one.i(6);
                    });
                }
            }
            13 | 14 => {
                self.op(|one| {
                    one.i(7);
                });
            }
            15 | 16 => {
                let m: &[u8] = pick(g, &[&b"after solve"[..], b"check", b""]);
                self.op(|one| {
                    one.i(8).s(m);
                });
            }
            17 => {
                self.op(|one| {
                    one.i(9);
                });
            }
            18 => {
                let sub = g.coin(50);
                self.op(|one| {
                    one.i(12).i(sub as i64);
                });
            }
            _ => {
                let level = pick(g, &[0, 1, 2, 3]);
                self.op(|one| {
                    one.i(1).i(24).i(level);
                });
            }
        }
    }

    fn finish(self, t: &mut Tally, case: u64, dev: i32, what: &str, opt: &HighsOptions) {
        LP_SOLVES.with(|c| {
            let mut c = c.borrow_mut();
            c.0 += self.solves;
            c.1 += self.solves_rejected;
        });
        let p = self.p;
        if p.ia.is_empty() {
            return;
        }
        if std::env::var("HIGHS_ORACLE_PROGRESS").is_ok() {
            eprintln!("{what} case {case}: {} ops, solves {} tried {} rejected", p.ia.len(), self.solves, self.solves_rejected);
        }
        if let Ok(only) = std::env::var("HIGHS_ORACLE_ONLY_CASE") {
            if only.parse::<u64>().ok() != Some(case) {
                return;
            }
        }
        let _ = opt;
        check_opt(run7f, what, case, PROG, &p, dev, |p, opt| run_lp_solver(p, opt));
        LP_SIZES.with(|c| c.borrow_mut().0 += 1);
        t.cases += 1;
    }
}

fn util_model_status(s: HighsModelStatus) -> String {
    highs_rust::lp_data::highs_model_utils::util_model_status_to_string(s).to_string()
}

/// Statuses of `n` variables with `num_basic` basic ones (1), the others
/// lower, upper, zero or nonbasic.
fn random_statuses(g: &mut Gen, n: usize, num_basic: usize) -> Vec<i64> {
    let mut vars: Vec<usize> = (0..n).collect();
    for k in (1..n).rev() {
        let j = g.below(k as u64 + 1) as usize;
        vars.swap(k, j);
    }
    let mut basic = vec![false; n];
    for &v in &vars[..num_basic.min(n)] {
        basic[v] = true;
    }
    (0..n).map(|v| if basic[v] { 1 } else { pick(g, &[0, 0, 2, 3, 4]) }).collect()
}

/// An LP in the form op 0 reads, up to its scale mode.
fn encode_lp(one: &mut Prog, lp: &HighsLp) {
    let m = &lp.a_matrix_;
    one.i(0)
        .i(lp.num_col_ as i64)
        .i(lp.num_row_ as i64)
        .vd(&lp.col_cost_)
        .vd(&lp.col_lower_)
        .vd(&lp.col_upper_)
        .vd(&lp.row_lower_)
        .vd(&lp.row_upper_)
        .vi(&m.start_)
        .vi(&m.index_)
        .vd(&m.value_)
        .i(lp.sense_ as i64)
        .d(lp.offset_)
        .s(&lp.model_name_);
}

/// A random LP from the program 4 generators (mostly feasible by
/// construction, sometimes without rows or columns).
fn random_lp(g: &mut Gen) -> HighsLp {
    let mut one = Prog::default();
    if g.coin(80) {
        gen_solve_lp(g, &mut one);
    } else {
        gen_lp(g, &mut one);
    }
    let mut r = Reader::new(&one);
    r.i();
    let mut lp = read_lp(&mut r);
    // Unscaled: the incumbent LP of a Highs object between calls.
    lp.scale_ = HighsScale::default();
    lp.clear_scale();
    lp.is_scaled_ = false;
    lp
}

/// A program: options, an LP, perhaps a basis, a solve; then rounds of
/// other operations, each followed by a solve.
fn gen_lp_solver_program(g: &mut Gen, opt: &HighsOptions, base_lp: Option<&HighsLp>, rounds: u64, steps: u64) -> LGen {
    let mut lg = LGen::new(opt);
    for _ in 0..g.below(4) {
        lg.option(g);
    }
    for _ in 0..g.below(4) {
        lg.option_f(g);
    }
    let lp = match base_lp {
        Some(lp) => lp.clone(),
        None => random_lp(g),
    };
    if !lg.load(g, &lp) {
        return lg;
    }
    match g.below(8) {
        0 | 1 => lg.raw_basis(g),
        2 => lg.alien_basis(g),
        _ => {}
    }
    lg.solve(g);
    for _ in 0..rounds {
        for _ in 0..g.below(steps + 1) {
            lg.step(g);
        }
        lg.solve(g);
    }
    // After the last solve: ranging and the solution check.
    if g.coin(50) {
        lg.op(|one| {
            one.i(7);
        });
    }
    if g.coin(30) {
        lg.op(|one| {
            one.i(8).s(b"final");
        });
    }
    lg
}

fn lp_solver_case(g: &mut Gen, t: &mut Tally, case: u64, base_lp: Option<&HighsLp>, rounds: u64, steps: u64, what: &str) {
    let dev: i32 = pick(g, &[0, 0, 1, 2, 3]);
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, dev as HighsInt);
    let lg = gen_lp_solver_program(g, &gen_opt, base_lp, rounds, steps);
    lg.finish(t, case, dev, what, &gen_opt);
}

fn report_lp_solver() {
    LP_SOLVES.with(|c| {
        let c = c.borrow();
        eprintln!("    solveLpSimplex: {} tried, {} rejected", c.0, c.1);
    });
    LP_OUTCOMES.with(|c| {
        let c = c.borrow();
        eprintln!("    accepted solves by model status: {:?}", *c);
    });
    LP_OPS.with(|c| eprintln!("    accepted operations by code: {:?}", *c.borrow()));
    LP_REJECTIONS.with(|c| {
        for (class, n) in c.borrow().iter() {
            eprintln!("      rejected {n}: {class}");
        }
    });
}

/// `solveLpSimplex` and the solver-object functions on random LPs.
#[test]
fn lp_simplex_programs_match() {
    let mut g = Gen::new(0x6c70_7370);
    let mut t = Tally::default();
    for case in 0..n(300) {
        let rounds = g.below(4);
        lp_solver_case(&mut g, &mut t, case, None, rounds, 5, "lp simplex");
    }
    report(&t, "LP solver object programs");
    report_lp_solver();
}

/// The LP models of `check/instances` (no integrality, no Hessian, with
/// rows, at most 3,000 variables and rows), each with option sets that run
/// through the scaling strategies 0 to 4, the dual, primal and chosen
/// strategy, dualizing and permuting.
#[test]
fn lp_simplex_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(0x6c70_696e);
    let mut t = Tally::default();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let mut lps = Vec::new();
    let mut excluded = Vec::new();
    for f in files.iter() {
        let path = f.to_str().unwrap().as_bytes().to_vec();
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let mut model = HighsModel::default();
        let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else {
            excluded.push(format!("{name}: no reader"));
            continue;
        };
        let _ = reader.read_model_from_file(&quiet, &path, &mut model);
        let mut lp = model.lp_;
        lp.set_matrix_dimensions();
        lp.a_matrix_.ensure_colwise();
        let (nc, nr) = (lp.num_col_, lp.num_row_);
        let why = if model.hessian_.dim_ > 0 {
            "a QP"
        } else if lp.integrality_.iter().any(|&v| v != highs_rust::lp_data::hconst::HighsVarType::Continuous) {
            "a MIP"
        } else if nr == 0 {
            "no rows"
        } else if nc + nr > 3000 {
            "more than 3,000 variables and rows"
        } else if lp.a_matrix_.start_.len() != nc as usize + 1 {
            "not read"
        } else {
            ""
        };
        if !why.is_empty() {
            excluded.push(format!("{name}: {why}"));
            continue;
        }
        lp.col_names_.clear();
        lp.row_names_.clear();
        lp.integrality_.clear();
        lps.push((name, lp));
    }
    eprintln!("    instances: {} LPs; excluded: {}", lps.len(), excluded.join("; "));
    let mut case = 0;
    // Option sets: (scale strategy, simplex strategy, dualize, permute,
    // unscaled solution strategy), run through in turn.
    let strategies = [1, 4, 0, 2];
    for round in 0..3 * scale() {
        for (k, (_name, lp)) in lps.iter().enumerate() {
            let combo = round as usize * lps.len() + k;
            let dev: i32 = pick(&mut g, &[0, 0, 1, 2]);
            let log = Rc::new(RefCell::new(Vec::new()));
            let gen_opt = rust_options(&log, dev as HighsInt);
            let mut lg = LGen::new(&gen_opt);
            lg.op(|one| {
                one.i(13).i(0).i((combo % 5) as i64);
            });
            lg.op(|one| {
                one.i(1).i(0).i(strategies[(combo / 5) % 4]);
            });
            if combo % 7 == 3 {
                lg.op(|one| {
                    one.i(13).i(2).i(pick(&mut g, &[0, 1]));
                });
            }
            if combo % 11 == 5 {
                lg.op(|one| {
                    one.i(13).i(3).i(1);
                });
            }
            if combo % 3 == 1 {
                lg.op(|one| {
                    one.i(13).i(1).i((combo / 3 % 3) as i64);
                });
            }
            if lg.load(&mut g, lp) {
                lg.solve(&mut g);
                lg.op(|one| {
                    one.i(7);
                });
                if g.coin(30) {
                    lg.op(|one| {
                        one.i(8).s(b"instance");
                    });
                }
                if g.coin(40) {
                    lg.change_costs(&mut g);
                    lg.solve(&mut g);
                }
            }
            lg.finish(&mut t, case, dev, "lp simplex instance", &gen_opt);
            case += 1;
        }
    }
    report(&t, "LP solver object on instances");
    report_lp_solver();
}

// ---------------------------------------------------------------------
// Deterministic edges

pub(super) struct LEdge {
    pub(super) lg: LGen,
    pub(super) dev: i32,
    /// The shadow run's log (for the searches).
    pub(super) log: Rc<RefCell<Vec<u8>>>,
}

impl LEdge {
    pub(super) fn new(dev: i32) -> Self {
        let log = Rc::new(RefCell::new(Vec::new()));
        let opt = rust_options(&log, dev as HighsInt);
        LEdge { lg: LGen::new(&opt), dev, log }
    }
    /// An operation that must be inside the domain.
    pub(super) fn op(&mut self, f: impl FnOnce(&mut Prog)) {
        let mut one = Prog::default();
        f(&mut one);
        let ia: Vec<i64> = one.ia.iter().take(8).copied().collect();
        assert!(self.lg.try_op(one), "edge operation outside the domain: {ia:?}: {:?}", self.lg.last_notes);
    }
    pub(super) fn option(&mut self, key: i64, v: i64) {
        self.op(|one| {
            one.i(1).i(key).i(v);
        });
    }
    pub(super) fn option_d(&mut self, key: i64, v: f64) {
        self.op(|one| {
            one.i(1).i(key).d(v);
        });
    }
    pub(super) fn option_f(&mut self, key: i64, v: i64) {
        self.op(|one| {
            one.i(13).i(key).i(v);
        });
    }
    pub(super) fn load(&mut self, lp: &HighsLp, names: bool) {
        // The ranging file (printed at log_dev_level > 0) needs names.
        let names = names || self.dev > 0;
        self.op(|one| {
            encode_lp(one, lp);
            one.i(0).i(names as i64);
        });
    }
    pub(super) fn solve(&mut self) {
        self.lg.caps();
        self.op(|one| {
            one.i(4).i(1).i(1).i(0);
        });
    }
    fn solve_interrupt(&mut self, at: i64) {
        self.lg.caps();
        self.op(|one| {
            one.i(4).i(1).i(1).i(at);
        });
    }
    pub(super) fn ranging(&mut self) {
        self.op(|one| {
            one.i(7);
        });
    }
    fn debug(&mut self, message: &[u8]) {
        self.op(|one| {
            one.i(8).s(message);
        });
    }
    fn statuses(&mut self, op: i64, col: &[i64], row: &[i64]) {
        self.op(|one| {
            one.i(op).vi(col).vi(row);
        });
    }
    pub(super) fn check(self, t: &mut Tally, case: u64) {
        check_opt(run7f, "lp simplex edges", case, PROG, &self.lg.p, self.dev, |p, opt| run_lp_solver(p, opt));
        t.cases += 1;
    }
}

/// A two-column LP with rows `a` and bounds as given.
pub(super) fn small_lp(a: &[Vec<f64>], cost: &[f64], cl: &[f64], cu: &[f64], rl: &[f64], ru: &[f64]) -> HighsLp {
    lp_of(a, cost, cl, cu, rl, ru)
}

/// A badly scaled LP on which scaling (equilibration) is applied: entries
/// spanning many orders of magnitude, so that the unscaled solution of the
/// scaled LP may miss the tolerances.
pub(super) fn badly_scaled_lp(g: &mut Gen, n: usize, m: usize) -> HighsLp {
    let inf = f64::INFINITY;
    let mut a = vec![vec![0.0; n]; m];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            if g.coin(60) || i == j % m {
                let e = g.range_i64(-6, 6) as i32;
                let s = if g.coin(50) { 1.0 } else { -1.0 };
                *v = s * (1.0 + g.below(9) as f64 / 8.0) * 10f64.powi(e);
            }
        }
    }
    let cost: Vec<f64> = (0..n).map(|_| pick(g, &[1.0, -1.0, 1e3, -1e-3, 1e-4, 50.0])).collect();
    let cl = vec![0.0; n];
    let cu: Vec<f64> = (0..n).map(|_| pick(g, &[1e4, 1e-2, 1.0, inf])).collect();
    let x: Vec<f64> = (0..n).map(|j| if cu[j] < inf { cu[j] * 0.5 } else { 1.0 }).collect();
    let act: Vec<f64> = a.iter().map(|r| r.iter().zip(&x).map(|(p, q)| p * q).sum()).collect();
    let rl: Vec<f64> = act.iter().map(|&v| if g.coin(50) { -inf } else { v - v.abs() * 0.1 }).collect();
    let ru: Vec<f64> = act.iter().map(|&v| v + v.abs() * 0.1 + 1e-6).collect();
    lp_of(&a, &cost, &cl, &cu, &rl, &ru)
}

#[test]
fn lp_simplex_edges_match() {
    let inf = f64::INFINITY;
    let mut t = Tally::default();
    let mut case = 0;
    let mut next = || {
        case += 1;
        case
    };
    let feasible = small_lp(
        &[vec![1.0, 2.0, 0.0], vec![3.0, 1.0, 1.0], vec![0.0, 1.0, 4.0]],
        &[-1.0, -2.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[4.0, inf, 3.0],
        &[-inf, 1.0, -inf],
        &[8.0, 9.0, 6.0],
    );
    // 1. An empty LP, and an LP without rows: the error return, which
    //    clears the HEkk instance.
    for lp in [
        lp_colwise(&[], &[], &[], &[], &[], &[0], &[], &[], false, b"empty"),
        lp_colwise(&[1.0, -1.0], &[0.0, 0.0], &[1.0, 2.0], &[], &[], &[0, 0, 0], &[], &[], false, b"no rows"),
    ] {
        let mut e = LEdge::new(1);
        e.load(&lp, false);
        e.solve();
        e.ranging();
        e.debug(b"empty");
        e.check(&mut t, next());
    }
    // 2. No columns (no cost perturbation: it divides by the number of
    //    columns, H44).
    {
        let mut e = LEdge::new(0);
        e.option_d(10, 0.0);
        let lp = lp_colwise(&[], &[], &[], &[-1.0, -inf], &[1.0, 2.0], &[0], &[], &[], false, b"no columns");
        e.load(&lp, false);
        e.solve();
        e.ranging();
        e.check(&mut t, next());
    }
    // 3. Feasible, infeasible, unbounded LPs with each strategy, scaled and
    //    not, with ranging and the solution check at each debug level.
    let infeasible = small_lp(&[vec![1.0, 1.0], vec![1.0, -1.0]], &[1.0, 1.0], &[0.0, 0.0], &[inf, inf], &[4.0, 1.0], &[inf, 1.0]);
    let infeasible2 = small_lp(&[vec![1.0, 1.0]], &[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[3.0], &[inf]);
    let unbounded = small_lp(&[vec![1.0, -1.0], vec![-1.0, 2.0]], &[-1.0, -1.0], &[0.0, 0.0], &[inf, inf], &[-inf, -inf], &[1.0, 4.0]);
    let free_only = small_lp(&[vec![1.0, 1.0], vec![1.0, -1.0]], &[1.0, 0.5], &[-inf, -inf], &[inf, inf], &[2.0, -1.0], &[5.0, 3.0]);
    let fixed = small_lp(&[vec![1.0, 1.0, 1.0], vec![2.0, 0.0, 1.0]], &[1.0, -1.0, 2.0], &[1.0, 2.0, 0.0], &[1.0, 2.0, 5.0], &[0.0, -inf], &[9.0, 7.0]);
    for (k, lp) in [&feasible, &infeasible, &infeasible2, &unbounded, &free_only, &fixed].into_iter().enumerate() {
        for (s, &strategy) in [1i64, 4, 0].iter().enumerate() {
            let mut e = LEdge::new([0, 2, 3][(k + s) % 3]);
            e.option(0, strategy);
            e.option(24, ((k + s) % 4) as i64);
            e.option_f(0, [0, 1, 2, 3, 4][(k * 3 + s) % 5]);
            e.load(lp, true);
            e.solve();
            e.ranging();
            e.debug(b"edge");
            e.check(&mut t, next());
        }
    }
    // 4. Unbounded or infeasible: allowed as an answer or not.
    let uoi = small_lp(&[vec![1.0, -1.0]], &[-1.0, -1.0], &[0.0, 0.0], &[inf, inf], &[1.0], &[-1.0]);
    for allow in [0, 1] {
        for strategy in [1, 4] {
            let mut e = LEdge::new(2);
            e.option(21, allow);
            e.option(0, strategy);
            e.load(&uoi, false);
            e.solve();
            e.check(&mut t, next());
        }
    }
    // 5. Dualized and permuted solves from a logical basis (dualize on, and
    //    chosen with ten times as many rows as columns).
    {
        let tall = lp_of(
            &(0..12).map(|i| vec![1.0 + i as f64, (i % 3) as f64 - 1.0]).collect::<Vec<_>>(),
            &[-1.0, -2.0],
            &[0.0, 0.0],
            &[inf, inf],
            &vec![-inf; 12],
            &(0..12).map(|i| 10.0 + i as f64).collect::<Vec<_>>(),
        );
        for (dualize, permute, lp) in [(1, -1, &feasible), (0, -1, &tall), (1, 1, &unbounded), (1, -1, &infeasible), (0, 0, &tall)] {
            let mut e = LEdge::new(2);
            e.option_f(2, dualize);
            e.option_f(3, permute);
            e.load(lp, false);
            e.solve();
            e.ranging();
            e.check(&mut t, next());
        }
    }
    // 6. Limits: time limit -1, iteration limit 0, an interrupt from the
    //    callback, each followed by a warm re-solve; objective bound and
    //    objective target reached.
    {
        let mut g = Gen::new(0x6c70_6c6d);
        let mut one = Prog::default();
        gen_solve_lp(&mut g, &mut one);
        let mut lp = {
            let mut r = Reader::new(&one);
            r.i();
            read_lp(&mut r)
        };
        lp.clear_scale();
        lp.is_scaled_ = false;
        for (what, strategy) in [(0, 1), (1, 1), (2, 1), (0, 4), (1, 4), (2, 4)] {
            let mut e = LEdge::new(1);
            e.option(0, strategy);
            match what {
                0 => e.option_d(7, -1.0),
                1 => e.option(8, 0),
                _ => {}
            }
            e.load(&lp, false);
            if what == 2 {
                e.solve_interrupt(2);
            } else {
                e.solve();
            }
            e.option_d(7, inf);
            e.option(8, 1000);
            e.solve();
            e.ranging();
            e.check(&mut t, next());
        }
        for (bound, strategy) in [(-5.0, 1), (0.0, 1), (-1e3, 1)] {
            let mut e = LEdge::new(1);
            e.option(0, strategy);
            e.option_d(27, bound);
            e.load(&feasible, false);
            e.solve();
            e.check(&mut t, next());
        }
        for target in [0.0, -2.0, -100.0] {
            let mut e = LEdge::new(1);
            e.option(0, 4);
            e.op(|one| {
                one.i(13).i(5).d(target);
            });
            e.load(&feasible, false);
            e.solve();
            e.check(&mut t, next());
        }
    }
    // 7. Bases: an alien singular basis (through Highs::setBasis and as a
    //    useful basis that is not valid), an incomplete one, one with too
    //    many basic variables, one of the wrong size, and a valid one; then
    //    a solve each, and getBasicVariables' factorization.
    {
        // Columns 0 and 1 of `sing` are parallel: a singular basis.
        let sing = small_lp(
            &[vec![1.0, 2.0, 1.0], vec![2.0, 4.0, 0.0], vec![0.0, 0.0, 1.0]],
            &[1.0, 1.0, -1.0],
            &[0.0, 0.0, 0.0],
            &[5.0, 5.0, 5.0],
            &[1.0, 0.0, -inf],
            &[inf, 8.0, 3.0],
        );
        let cases: [(i64, Vec<i64>, Vec<i64>); 7] = [
            (3, vec![1, 1, 1], vec![0, 0, 0]),
            (3, vec![1, 1, 0], vec![0, 0, 0]),
            (3, vec![1, 1, 1], vec![1, 1, 0]),
            (3, vec![1, 1], vec![0, 0, 0]),
            (2, vec![1, 1, 1], vec![0, 2, 3]),
            (2, vec![1, 0, 4], vec![4, 0, 1]),
            (2, vec![0, 0, 0], vec![1, 1, 1]),
        ];
        for (k, (op, col, row)) in cases.iter().enumerate() {
            let mut e = LEdge::new(2);
            e.load(&sing, false);
            if *op == 2 {
                // useful but not valid (k 4, 5), or valid and logical (k 6)
                let valid = k == 6;
                e.op(|one| {
                    one.i(2).i(valid as i64).i((!valid) as i64).i(1).vi(col).vi(row);
                });
            } else {
                e.statuses(3, col, row);
            }
            if k == 6 {
                e.op(|one| {
                    one.i(5).i(1);
                });
            }
            e.op(|one| {
                one.i(6);
            });
            e.solve();
            e.ranging();
            e.check(&mut t, next());
        }
    }
    // 8. Ranging on degenerate optimal bases, minimizing and maximizing,
    //    with the ranging file printed (log_dev_level, names).
    {
        let degenerate = small_lp(
            &[vec![1.0, 1.0, 0.0], vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 1.0], vec![1.0, 1.0, 1.0]],
            &[-1.0, -1.0, -1.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, inf],
            &[-inf, -inf, -inf, -inf],
            &[1.0, 1.0, 1.0, 1.5],
        );
        for (sense, strategy, dev) in [(1, 1, 1), (-1, 1, 2), (1, 4, 3), (-1, 4, 1)] {
            let mut lp = degenerate.clone();
            if sense < 0 {
                lp.sense_ = ObjSense::Maximize;
                lp.col_cost_.iter_mut().for_each(|c| *c = -*c);
            }
            let mut e = LEdge::new(dev);
            e.option(0, strategy);
            e.load(&lp, true);
            e.solve();
            e.ranging();
            e.debug(b"degenerate");
            e.check(&mut t, next());
        }
    }
    // 9. Warm re-solves after cost and bound changes, with profiling of the
    //    sub-solvers; cost_scale_factor (an error return).
    {
        let mut e = LEdge::new(1);
        e.op(|one| {
            one.i(12).i(1);
        });
        e.load(&feasible, true);
        e.solve();
        e.op(|one| {
            one.i(10).vi(&[0i64, 2]).vd(&[-3.0, 0.5]);
        });
        e.solve();
        e.ranging();
        e.op(|one| {
            one.i(11).i(1).vi(&[0i64]).vd(&[0.5]).vd(&[3.0]);
        });
        e.solve();
        e.op(|one| {
            one.i(11).i(0).vi(&[1i64]).vd(&[2.0]).vd(&[inf]);
        });
        e.solve();
        e.option(17, 1);
        e.solve();
        e.option(17, 0);
        e.solve();
        e.op(|one| {
            one.i(9);
        });
        e.ranging();
        e.check(&mut t, next());
    }
    // 10. Scaled LPs whose unscaled solution misses the tolerances, with
    //     each unscaled-solution strategy: found by a search on the port
    //     (the log reports the unscaled infeasibilities). And the objective
    //     target reached by the primal simplex on the scaled LP with
    //     unscaled primal infeasibilities, so that the primal simplex
    //     cleans up (#1865).
    {
        let mut g = Gen::new(0x6c70_7363);
        // (The simplex never sets kObjectiveTarget: HEkkPrimal sets its
        // objective_target_ but does not use it, so the #1865 branches of
        // solveLpSimplex cannot be reached. The search uses the primal
        // strategy as well.)
        let setups: [(&str, &[(i64, f64)], &[(i64, i64)]); 2] = [
            ("After unscaling with status Optimal", &[(4, 1e-9), (5, 1e-9)], &[]),
            ("After unscaling with status Optimal", &[(4, 1e-9), (5, 1e-9)], &[(0, 4)]),
        ];
        for (k, (pattern, doubles, ints)) in setups.iter().enumerate() {
            let mut found = 0;
            let mut tried = 0;
            while found < 3 && tried < 3000 {
                tried += 1;
                let (n, m) = (6 + g.below(6) as usize, 4 + g.below(5) as usize);
                let lp = badly_scaled_lp(&mut g, n, m);
                let target = if k == 1 { pick(&mut g, &[-1e-3, -1.0, -10.0, 0.0, -100.0]) } else { f64::NEG_INFINITY };
                let set_up = |e: &mut LEdge| {
                    e.option_f(0, 2);
                    for &(key, v) in doubles.iter() {
                        e.option_d(key, v);
                    }
                    for &(key, v) in ints.iter() {
                        e.option(key, v);
                    }
                    if k == 1 {
                        e.op(|one| {
                            one.i(13).i(5).d(target);
                        });
                    }
                };
                let mut e = LEdge::new(1);
                set_up(&mut e);
                e.load(&lp, false);
                e.lg.caps();
                if !e.lg.solve_with(true, true, 0) || !String::from_utf8_lossy(&e.log.borrow()).contains(pattern) {
                    continue;
                }
                found += 1;
                for strategy in [0, 1, 2] {
                    let mut e = LEdge::new(1);
                    set_up(&mut e);
                    e.option_f(1, strategy);
                    e.load(&lp, false);
                    e.solve();
                    e.ranging();
                    e.check(&mut t, next());
                }
            }
            eprintln!("    edges for \"{pattern}\": {found} LPs found in {tried} tried");
        }
    }
    // 11. A valid basis that is not consistent (too many basic variables):
    //     at debug level 1 HEkk::setBasis rejects it, and solveLpSimplex
    //     returns an error.
    {
        let mut e = LEdge::new(1);
        e.option(24, 1);
        e.load(&feasible, false);
        e.op(|one| {
            one.i(2).i(1).i(0).i(1).vi(&[1i64, 1, 1]).vi(&[1i64, 0, 0]);
        });
        e.solve();
        e.check(&mut t, next());
    }
    // 12. getBasicVariables' factorization (only a known basis) of a
    //     singular valid basis: an error; and of a nonsingular one.
    {
        let sing = small_lp(
            &[vec![1.0, 2.0, 1.0], vec![2.0, 4.0, 0.0], vec![0.0, 0.0, 1.0]],
            &[1.0, 1.0, -1.0],
            &[0.0, 0.0, 0.0],
            &[5.0, 5.0, 5.0],
            &[1.0, 0.0, -inf],
            &[inf, 8.0, 3.0],
        );
        for (col, row) in [([1i64, 1, 1], [0i64, 0, 0]), ([1, 0, 1], [0, 1, 0])] {
            let mut e = LEdge::new(2);
            e.load(&sing, false);
            e.op(|one| {
                one.i(2).i(1).i(0).i(1).vi(&col).vi(&row);
            });
            e.op(|one| {
                one.i(5).i(1);
            });
            // After the failed factorization the HEkk basis is inconsistent
            // (H55): a new HiGHS basis invalidates it before the solve.
            e.op(|one| {
                one.i(2).i(0).i(1).i(1).vi(&col).vi(&row);
            });
            e.solve();
            e.check(&mut t, next());
        }
    }
    report(&t, "LP solver object edges");
}

/// Replays a program written by `HIGHS_ORACLE_PANIC_DIR` (the file in
/// `HIGHS_ORACLE_PANIC_FILE`) on the port, with the panic shown, or with
/// `HIGHS_ORACLE_PANIC_CPP` on the reference (run it under a time limit:
/// the reference may crash or hang there).
#[test]
#[ignore]
fn lp_simplex_panic_replay() {
    let Ok(path) = std::env::var("HIGHS_ORACLE_PANIC_FILE") else { return };
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let parse = |l: &str| -> Vec<String> { l.trim_start_matches('[').trim_end_matches(']').split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect() };
    let mut p = Prog::default();
    p.ia = parse(lines.next().unwrap()).iter().map(|x| x.parse().unwrap()).collect();
    p.da = parse(lines.next().unwrap()).iter().map(|x| f64::from_bits(x.parse().unwrap())).collect();
    p.sa = parse(lines.next().unwrap()).iter().map(|x| x.parse().unwrap()).collect();
    let dev: i32 = lines.next().and_then(|l| l.parse().ok()).unwrap_or(0);
    if std::env::var("HIGHS_ORACLE_PANIC_CPP").is_ok() {
        let (dump, log, _) = run7f(PROG, &p, dev);
        eprintln!("reference: dump {} bytes; log tail\n{}", dump.len(), String::from_utf8_lossy(&log[log.len().saturating_sub(2000)..]));
        return;
    }
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, dev as HighsInt);
    if std::env::var("HIGHS_ORACLE_PANIC_STEPS").is_ok() {
        // The state after each operation.
        let mut st = LState::new(&opt);
        let mut rd = Reader::new(&p);
        let mut o = Dump::default();
        while rd.more() {
            let before = o.s.len();
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| step_lp_solver(&mut st, &mut rd, &mut o))).is_ok();
            let head = String::from_utf8_lossy(&o.s[before..(before + 40).min(o.s.len())]).replace('\n', " ");
            let b = &st.basis;
            let nb = b.col_status.iter().chain(b.row_status.iter()).filter(|&&x| x == HighsBasisStatus::Basic).count();
            eprintln!(
                "[{head}] ok={ok} dims=({}, {}) basis valid={} alien={} useful={} sizes=({}, {}) basic={} model_status={:?} ekk has_basis={} has_invert={}",
                st.lp.num_col_, st.lp.num_row_, b.valid, b.alien, b.useful, b.col_status.len(), b.row_status.len(), nb, st.model_status, st.ekk.status_.has_basis, st.ekk.status_.has_invert
            );
            if !ok {
                break;
            }
        }
        return;
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_lp_solver(&p, &opt)));
    eprintln!("port: {}; log tail\n{}", if r.is_ok() { "ended" } else { "panicked" }, String::from_utf8_lossy(&log.borrow()[log.borrow().len().saturating_sub(3000)..]));
}

// Stage 8a: operations 14 to 21 (HighsSolve.cpp) and their tests.
#[path = "solve_lp.rs"]
mod solve_lp;
