//! Stage 8c: `Highs::run` for an LP, gated as more operations of program 8
//! (`oracle8b_run` in `shim/phase8.cpp`, `step` in `highs_object.rs`).
//!
//! - **Operations 72 to 81:** `run`, `presolve`, `setCallback` (none, a
//!   recording callback, a C callback), `startCallback`/`stopCallback` in
//!   both overloads, `getDualObjectiveValue`, `postsolve` (both overloads)
//!   and the thread scheduler (`resetThreadScheduler`,
//!   `getThreadSchedulerNumThreads`, `resetGlobalScheduler`).
//! - **The user callback** records every call: a logging call in the log
//!   text (`cb|log_type|message`, its input is null in the original), any
//!   other call in the dump of the operation (type, message, the
//!   `data_out` fields the callers set, the input), and it can request an
//!   interrupt at a chosen call. The simplex-interrupt calls are made once
//!   per iteration, so the dump carries the per-iteration evidence; with
//!   `log_dev_level` 1 to 3 the iteration logs are compared too.
//! - **Threads.** Every program starts with no scheduler on the test thread
//!   in both (the shim and the interpreter shut it down), and the
//!   generated programs set `threads = 1` before anything runs. The
//!   reference with `threads = 0` starts as many workers as physical cores
//!   (2 on the reference machine): the port rejects that (Phase 15), as any
//!   count above one before the scheduler runs. Once it runs with one
//!   thread, `threads` 0 and 1 are accepted and any other count is the
//!   original's error return; both are compared.
//! - **Time.** The port reads the real clock where the original does. Time
//!   limits in the programs are infinity, 0 and 1e-300: both finite values
//!   are below any elapsed time, so the clock decides nothing (the simplex
//!   stops before its first iteration; presolve times out before its
//!   component runs). Wall-clock times are masked by `mask_times`: only the
//!   numeric fields of the listed lines and dump records, the same way on
//!   both sides, and counted. The one line whose presence the original
//!   decides by the clock (`lpReportTimes`' "Strange: ..." line) is
//!   removed on both sides and counted separately. The simplex user log
//!   decides by the clock whether to print an iteration line: the
//!   generated programs set `timeless_log`; only the edges switch it off,
//!   on LPs solved within milliseconds.
//! - **Domain.** `highs_analysis_level` stays 0 or 1 (other levels print
//!   timer reports or the simplex analysis' pivot data, H47).

use super::*;
use crate::{pick, random_lp};
use highs_rust::lp_data::highs_callback::{HighsCallbackFunctionType, HighsCallbackInput, HighsCallbackOutput};
use highs_rust::lp_data::highs_options::HighsOptions as Opts;
use std::cell::Cell;

// ---------------------------------------------------------------------
// The interpreter's stage 8c operations

/// The names of the run data records that hold wall-clock times.
pub(super) fn is_time_name(name: &str) -> bool {
    name == "presolve_time" || name == "solve_time" || name == "postsolve_time"
}

/// The recording callback's plan (`Cb8` in the shim).
#[derive(Clone, Debug)]
pub(super) struct CbState {
    pub interrupt_at: i64,
    pub reset: bool,
    pub calls: i64,
}

impl Default for CbState {
    fn default() -> Self {
        CbState { interrupt_at: -1, reset: false, calls: 0 }
    }
}

/// `user_cb8`.
fn user_callback(st: &Interp) -> HighsCallbackFunctionType {
    let log = st.log.clone();
    let cb = st.cb.clone();
    let dump = st.cb_dump.clone();
    Rc::new(move |callback_type: i32, message: &[u8], out: &HighsCallbackOutput, inp: &mut HighsCallbackInput| {
        // The original passes a C string as a std::string
        let message = &message[..message.iter().position(|&c| c == 0).unwrap_or(message.len())];
        if callback_type == K_CALLBACK_LOGGING {
            let mut b = log.borrow_mut();
            b.extend_from_slice(b"cb|");
            b.extend_from_slice(out.log_type.to_string().as_bytes());
            b.push(b'|');
            b.extend_from_slice(message);
            b.push(0x1f);
            return;
        }
        let mut o = dump.borrow_mut();
        o.i("cb.type", callback_type as i64);
        o.str("cb.message", message);
        o.i("cb.log_type", out.log_type as i64);
        o.d("cb.running_time", out.running_time);
        o.i("cb.simplex_iteration_count", out.simplex_iteration_count as i64);
        o.i("cb.ipm_iteration_count", out.ipm_iteration_count as i64);
        o.i("cb.pdlp_iteration_count", out.pdlp_iteration_count as i64);
        o.i("cb.qpasm_iteration_count", out.qpasm_iteration_count as i64);
        o.d("cb.objective_function_value", out.objective_function_value);
        o.i("cb.mip_node_count", out.mip_node_count);
        o.i("cb.mip_total_lp_iterations", out.mip_total_lp_iterations);
        o.d("cb.mip_primal_bound", out.mip_primal_bound);
        o.d("cb.mip_dual_bound", out.mip_dual_bound);
        o.d("cb.mip_gap", out.mip_gap);
        o.i("cb.mip_solution", out.mip_solution.len() as i64);
        o.i("cb.cutpool_num_col", out.cutpool_num_col as i64);
        o.i("cb.cutpool_num_cut", out.cutpool_num_cut as i64);
        o.i("cb.cutpool_start", out.cutpool_start.len() as i64);
        o.i("cb.qp_solution", out.qp_solution.len() as i64);
        o.i("cb.external_solution_query_origin", out.external_solution_query_origin as i64);
        o.i("cb.in.user_interrupt", inp.user_interrupt as i64);
        o.i("cb.in.user_has_solution", inp.user_has_solution as i64);
        o.vd("cb.in.user_solution", &inp.user_solution);
        let mut c = cb.borrow_mut();
        c.calls += 1;
        if c.calls == c.interrupt_at {
            inp.user_interrupt = true;
        } else if c.reset {
            inp.user_interrupt = false;
        }
        o.i("cb.out.user_interrupt", inp.user_interrupt as i64);
    })
}

/// Operations 72 to 81 (the twin of the shim's cases); returns whether
/// the operation has a status.
pub(super) fn step_8c(st: &mut Interp, r: &mut Reader, o: &mut Dump, op: i64, status: &mut HighsStatus) -> bool {
    match op {
        72 => *status = st.h().run(),
        73 => *status = st.h().presolve(),
        74 => {
            let kind = r.i();
            let interrupt_at = r.i();
            let reset = r.i() != 0;
            *st.cb.borrow_mut() = CbState { interrupt_at, reset, calls: 0 };
            *status = match kind {
                0 => st.h().set_callback(None),
                1 => {
                    let f = user_callback(st);
                    st.h().set_callback(Some(f))
                }
                _ => st.h().set_callback_c(None),
            };
        }
        75 | 76 => *status = st.h().start_callback(r.i() as i32),
        77 | 78 => *status = st.h().stop_callback(r.i() as i32),
        79 => {
            let mut v = -7.0;
            *status = st.h.as_ref().unwrap().get_dual_objective_value(&mut v);
            o.d("value", v);
        }
        80 => {
            let kind = r.i();
            let sol = read_solution(r);
            if kind == 0 {
                *status = st.h().postsolve(&sol);
            } else {
                let b = read_basis(r);
                *status = st.h().postsolve_with_basis(&sol, &b);
            }
        }
        _ => {
            match r.i() {
                0 => Highs::reset_thread_scheduler(false),
                1 => o.i("v", Highs::get_thread_scheduler_num_threads() as i64),
                _ => Highs::reset_global_scheduler(false),
            }
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------
// Time masks (the text masks are in the harness)

use crate::harness::{count, mask_text, COUNTING};
pub(super) use crate::harness::report_masks;

/// The dump records derived from the clock.
const DUMP_TIME_KEYS: [&str; 10] = [
    "run_time=",
    "run_data.presolve_time=",
    "run_data.solve_time=",
    "run_data.postsolve_time=",
    "time_value=",
    "info.primal_dual_integral=",
    // Stage 8e: the IIS information (getIis)
    "iis.info.sum_simplex_times=",
    "iis.info.min_simplex_time=",
    "iis.info.max_simplex_time=",
    "iis.info.iis_last_disptime=",
];

/// Stage 8e: the operations that can start the run clock (the rays,
/// feasibility relaxation, ill-conditioning, getIis, writeIisModel).
fn is_8e_run_op(line: &[u8]) -> bool {
    [&b"op=126\n"[..], b"op=128\n", b"op=129\n", b"op=131\n", b"op=132\n", b"op=134\n", b"op=147\n"].contains(&line)
}

/// Masks the time records of a dump, after the first operation that can
/// start the run clock (`run`, `presolve`, `postsolve`, and the stage 8e
/// operations that solve).
pub(super) fn mask_dump(d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len());
    let mut active = false;
    for line in d.split_inclusive(|&c| c == b'\n') {
        if line == b"op=72\n" || line == b"op=73\n" || line == b"op=80\n" || is_8e_run_op(line) {
            active = true;
        }
        if active {
            if let Some(key) = DUMP_TIME_KEYS.iter().find(|k| line.starts_with(k.as_bytes())) {
                out.extend_from_slice(key.as_bytes());
                out.extend_from_slice(b"#\n");
                count(match *key {
                    "run_time=" => "dump record run_time",
                    "run_data.presolve_time=" => "dump record run_data.presolve_time",
                    "run_data.solve_time=" => "dump record run_data.solve_time",
                    "run_data.postsolve_time=" => "dump record run_data.postsolve_time",
                    "time_value=" => "dump record getRunDataValue(time)",
                    "info.primal_dual_integral=" => "dump record MIP primal-dual integral (wall time)",
                    _ => "dump record of the IIS information (time)",
                });
                continue;
            }
        }
        out.extend_from_slice(line);
    }
    out
}

type Out3 = (Vec<u8>, Vec<u8>, Vec<u8>);
type Files = Vec<(String, Vec<u8>)>;

/// Applies the masks to both sides (counting the reference's side).
pub(super) fn mask_times(cpp: Out3, rust: Out3, cpp_files: Files, rust_files: Files) -> (Out3, Out3, Files, Files) {
    let side = |o: Out3, f: Files| -> (Out3, Files) {
        let o = (mask_dump(&o.0), mask_text(&o.1), mask_text(&o.2));
        let f = f.into_iter().map(|(n, b)| (n, mask_text(&b))).collect();
        (o, f)
    };
    COUNTING.with(|c| c.set(true));
    let (cpp, cpp_files) = side(cpp, cpp_files);
    COUNTING.with(|c| c.set(false));
    let (rust, rust_files) = side(rust, rust_files);
    (cpp, rust, cpp_files, rust_files)
}

// ---------------------------------------------------------------------
// The gate's domain and tallies

/// Options outside the gate's domain for programs that solve.
pub(super) fn run_domain_notes(o: &Opts) -> Vec<&'static str> {
    let mut v = Vec::new();
    if o.highs_analysis_level != 0 && o.highs_analysis_level != 1 {
        v.push("gate: highs_analysis_level other than 0 or 1 (timer reports, H47 pivot data)");
    }
    if !o.timeless_log && !TIMEFUL_OK.with(|c| c.get()) {
        v.push("gate: timeless_log off (the simplex log prints by the clock)");
    }
    let t = o.time_limit;
    if !(t == 0.0 || t == 1e-300 || t == f64::INFINITY) {
        v.push("gate: a time limit that the clock decides");
    }
    v
}

thread_local! {
    /// The edges allow `timeless_log` off.
    static TIMEFUL_OK: Cell<bool> = const { Cell::new(false) };
    /// Model statuses after the accepted runs.
    static RUN_STATUSES: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
}

/// Counts the model status after an accepted run.
pub(super) fn tally_accepted(one: &Prog, h: &Highs) {
    if one.ia.first() == Some(&72) {
        let s = h.model_status_to_string(*h.get_model_status());
        RUN_STATUSES.with(|c| *c.borrow_mut().entry(s).or_insert(0) += 1);
    }
}

fn report_run(t: &Tally, what: &str) {
    report_gen(t, what);
    RUN_STATUSES.with(|c| {
        let c = c.borrow();
        let total: u64 = c.values().sum();
        let list: Vec<String> = c.iter().map(|(k, v)| format!("{k}: {v}")).collect();
        eprintln!("    accepted runs: {total}; model statuses: {}", list.join(", "));
    });
    REJECTIONS.with(|c| {
        let c = c.borrow();
        let runs: u64 = c.iter().filter(|(k, _)| k.starts_with("run (72)")).map(|(_, v)| v).sum();
        eprintln!("    rejected runs: {runs}");
    });
}

// ---------------------------------------------------------------------
// Encoding helpers

fn set_bool(g8: &mut G8, name: &str, v: bool) -> bool {
    g8.op(|p| {
        p.i(6).s(name.as_bytes()).i(v as i64);
    })
}

fn set_int(g8: &mut G8, name: &str, v: i64) -> bool {
    g8.op(|p| {
        p.i(7).s(name.as_bytes()).i(v);
    })
}

fn set_double(g8: &mut G8, name: &str, v: f64) -> bool {
    g8.op(|p| {
        p.i(8).s(name.as_bytes()).d(v);
    })
}

fn set_string(g8: &mut G8, name: &str, v: &str) -> bool {
    g8.op(|p| {
        p.i(9).s(name.as_bytes()).s(v.as_bytes());
    })
}

fn run(g8: &mut G8) -> bool {
    // A NaN cost or matrix value is outside the gate's domain for a solve:
    // the dual simplex then iterates without end, in the original too (H48;
    // it does not stop at a time limit either), and the shadow run would
    // never return.
    if let Some(h) = g8.shadow.h.as_ref() {
        let lp = h.get_lp();
        if lp.col_cost_.iter().any(|v| v.is_nan()) || lp.a_matrix_.value_.iter().any(|v| v.is_nan()) {
            REJECTIONS.with(|c| *c.borrow_mut().entry("run (72): gate: a NaN cost or matrix value (H48)".to_string()).or_insert(0) += 1);
            return false;
        }
    }
    g8.op(|p| {
        p.i(72);
    })
}

fn simple(g8: &mut G8, code: i64) -> bool {
    g8.op(|p| {
        p.i(code);
    })
}

fn pass_lp(g8: &mut G8, lp: &HighsLp) -> bool {
    g8.op(|p| {
        p.i(27);
        enc_lp(p, lp);
    })
}

fn pass_model(g8: &mut G8, m: &HighsModel) -> bool {
    g8.op(|p| {
        p.i(26);
        enc_model(p, m);
    })
}

fn set_callback(g8: &mut G8, kind: i64, interrupt_at: i64, reset: bool) -> bool {
    g8.op(|p| {
        p.i(74).i(kind).i(interrupt_at).i(reset as i64);
    })
}

fn callback_op(g8: &mut G8, code: i64, callback_type: i64) -> bool {
    g8.op(|p| {
        p.i(code).i(callback_type);
    })
}

/// The options every generated run program starts with.
fn prologue(g8: &mut G8) {
    set_bool(g8, "timeless_log", true);
    set_int(g8, "threads", 1);
    set_string(g8, "presolve", "off");
    g8.run_domain = true;
}

// ---------------------------------------------------------------------
// LPs

fn small_value(g: &mut Gen) -> f64 {
    pick(g, &[-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.25, -1.25])
}

/// A random LP for runs. With probability 3/4 it is feasible by
/// construction: a point inside the column bounds satisfies every row.
fn run_lp(g: &mut Gen) -> HighsLp {
    if g.coin(25) {
        let mut lp = random_lp(g);
        while lp.num_col_ > 40 || lp.num_row_ > 40 {
            lp = random_lp(g);
        }
        // no values the run's assessment rejects
        for v in lp.a_matrix_.value_.iter_mut() {
            if v.abs() >= 1e15 || v.abs() <= 1e-9 || v.is_nan() {
                *v = 1.5;
            }
        }
        for c in lp.col_cost_.iter_mut() {
            if c.is_nan() {
                *c = 1.0;
            }
        }
        return lp;
    }
    let nc = if g.coin(85) { 1 + g.below(10) } else { 11 + g.below(30) } as usize;
    let nr = if g.coin(8) { 0 } else if g.coin(85) { 1 + g.below(10) } else { 11 + g.below(30) } as usize;
    let mut lp = HighsLp::new();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = nr as HighsInt;
    let mut x0 = vec![0.0; nc];
    for c in 0..nc {
        let x = pick(g, &[0.0, 0.0, 1.0, 2.0, -1.0, 0.5, 3.0]);
        x0[c] = x;
        let (lo, up) = match g.below(8) {
            0 | 1 => (x - pick(g, &[0.0, 1.0, 2.0]), x + pick(g, &[1.0, 2.0, 5.0])),
            2 | 3 => (pick(g, &[0.0_f64, x, x - 1.0]).min(x), f64::INFINITY),
            4 => (-f64::INFINITY, x + pick(g, &[0.0, 1.0])),
            5 => (-f64::INFINITY, f64::INFINITY),
            6 => (x, x),
            _ => (0.0_f64.min(x), 10.0_f64.max(x)),
        };
        lp.col_lower_.push(lo);
        lp.col_upper_.push(up);
        lp.col_cost_.push(if g.coin(15) { 0.0 } else { small_value(g) });
    }
    let mut start = vec![0];
    let mut index = Vec::new();
    let mut val = Vec::new();
    let mut activity = vec![0.0; nr];
    let density = pick(g, &[20, 35, 50]);
    for c in 0..nc {
        for r in 0..nr {
            if g.coin(density) {
                let a = small_value(g);
                index.push(r as HighsInt);
                val.push(a);
                activity[r] += a * x0[c];
            }
        }
        start.push(index.len() as HighsInt);
    }
    lp.a_matrix_.start_ = start;
    lp.a_matrix_.index_ = index;
    lp.a_matrix_.value_ = val;
    for r in 0..nr {
        let a = activity[r];
        let (lo, up) = match g.below(7) {
            0 => (a, a),
            1 | 2 => (a - pick(g, &[0.0, 1.0, 3.0]), a + pick(g, &[0.0, 2.0, 4.0])),
            3 => (-f64::INFINITY, a + pick(g, &[0.0, 1.0])),
            4 => (a - pick(g, &[0.0, 1.0]), f64::INFINITY),
            5 => (-f64::INFINITY, f64::INFINITY),
            _ => (a - 10.0, a + 10.0),
        };
        lp.row_lower_.push(lo);
        lp.row_upper_.push(up);
    }
    if g.coin(30) {
        lp.sense_ = ObjSense::Maximize;
    }
    if g.coin(20) {
        lp.offset_ = small_value(g);
    }
    if g.coin(20) {
        lp.model_name_ = pick(g, &[&b"run"[..], b"an lp"]).to_vec();
    }
    if g.coin(15) {
        lp.col_names_ = (0..nc).map(|k| format!("c{k}").into_bytes()).collect();
        lp.row_names_ = (0..nr).map(|k| format!("r{k}").into_bytes()).collect();
    }
    lp.set_matrix_dimensions();
    lp
}

/// A run LP with some integrality (a MIP, solved as its relaxation or
/// ending at the MIP solver).
fn run_mip(g: &mut Gen) -> HighsLp {
    let mut lp = run_lp(g);
    let nc = lp.num_col_.max(0) as usize;
    lp.integrality_ = (0..nc).map(|_| if g.coin(40) { HighsVarType::Integer } else { HighsVarType::Continuous }).collect();
    if nc > 0 && g.coin(20) {
        let k = g.below(nc as u64) as usize;
        lp.integrality_[k] = pick(g, &[HighsVarType::SemiContinuous, HighsVarType::SemiInteger]);
    }
    lp
}

// ---------------------------------------------------------------------
// Generators

/// One option change that matters to a run.
fn gen_run_option(g8: &mut G8, g: &mut Gen) {
    match g.below(30) {
        0..=2 => {
            set_int(g8, "simplex_strategy", pick(g, &[0, 1, 1, 4, 4, 2, 3]));
        }
        3 => {
            set_int(g8, "simplex_scale_strategy", g.below(6) as i64);
        }
        4 | 5 => {
            set_int(g8, "simplex_iteration_limit", pick(g, &[0, 1, 2, 3, 5, 10, 20, HighsInt::MAX as i64]));
        }
        6 => {
            set_double(g8, "time_limit", pick(g, &[0.0, f64::INFINITY, f64::INFINITY, 1e-300]));
        }
        7 => {
            let v = if g.coin(50) { f64::INFINITY } else { small_value(g) * pick(g, &[1.0, 3.0, 10.0]) };
            set_double(g8, "objective_bound", v);
        }
        8 => {
            set_int(g8, "highs_debug_level", pick(g, &[0, 0, 1, 2, 3]));
        }
        9 => {
            set_int(g8, "log_dev_level", pick(g, &[0, 1, 2, 3]));
        }
        10 => {
            set_string(g8, "presolve", pick(g, &["off", "off", "choose", "on"]));
        }
        11 => {
            set_string(g8, "solver", pick(g, &["simplex", "simplex", "choose", "ipm", "ipx", "pdlp", "hipdlp", "qpasm"]));
        }
        12 => {
            set_int(g8, "user_objective_scale", pick(g, &[0, 0, 1, -1, 2, -3, 4, 40, -40, 2000]));
        }
        13 => {
            set_int(g8, "user_bound_scale", pick(g, &[0, 0, 1, -1, 2, -2, 3, 40, -40, 2000]));
        }
        14 => {
            set_bool(g8, "solve_relaxation", g.coin(50));
        }
        15 => {
            set_bool(g8, "allow_unbounded_or_infeasible", g.coin(50));
        }
        16 => {
            set_bool(g8, "use_warm_start", g.coin(80));
        }
        17 => {
            set_double(g8, "infinite_cost", pick(g, &[1e20, 10.0, 3.0, 1e3]));
        }
        18 => {
            if g.coin(50) {
                set_int(g8, "simplex_dualize_strategy", pick(g, &[-1, 0, 1]));
            } else {
                // Without cost perturbation the dual simplex reads an
                // indeterminate member (H47: rejected)
                set_double(g8, "dual_simplex_cost_perturbation_multiplier", pick(g, &[1.0, 0.0, 0.5]));
            }
        }
        19 => {
            set_int(g8, "simplex_permute_strategy", pick(g, &[-1, 0, 1]));
        }
        20 => {
            set_int(g8, "simplex_unscaled_solution_strategy", g.below(3) as i64);
        }
        21 => {
            set_string(g8, "run_crossover", pick(g, &["on", "off", "choose"]));
        }
        22 => {
            set_int(g8, "simplex_callback_frequency", 1 + g.below(3) as i64);
        }
        23 => {
            let name = pick(
                g,
                &[
                    "kkt_tolerance",
                    "primal_feasibility_tolerance",
                    "dual_feasibility_tolerance",
                    "primal_residual_tolerance",
                    "dual_residual_tolerance",
                    "optimality_tolerance",
                ],
            );
            set_double(g8, name, pick(g, &[1e-7, 1e-9, 1e-5, 1e-3]));
        }
        24 => {
            if g.coin(30) {
                set_bool(g8, "icrash", g.coin(50));
            } else {
                set_string(g8, "icrash_strategy", pick(g, &["ICA", "penalty", " admm ", "bogus"]));
            }
        }
        25 => {
            let name = pick(g, &["solution_file", "write_basis_file", "write_model_file", "read_basis_file", "read_solution_file"]);
            let v = match name {
                "solution_file" => pick(g, &["@r.sol", "", "@r.sol"]),
                "write_basis_file" | "read_basis_file" => pick(g, &["@r.bas", "", "@r.bas", "@none.bas"]),
                "write_model_file" => pick(g, &["@r.mps", "@r.lp", ""]),
                _ => pick(g, &["@r.sol", "", ""]),
            };
            set_string(g8, name, v);
        }
        26 => {
            set_int(g8, "write_solution_style", pick(g, &[-1, 0, 1, 2, 3, 4, 5]));
        }
        27 => {
            let v = small_value(g);
            set_double(g8, "objective_target", pick(g, &[-f64::INFINITY, 0.0, v]));
        }
        28 => {
            set_string(g8, "ranging", pick(g, &["on", "off"]));
        }
        _ => {
            set_bool(g8, "output_flag", g.coin(85));
        }
    }
}

/// A callback operation.
fn gen_callback(g8: &mut G8, g: &mut Gen) {
    match g.below(6) {
        0 | 1 => {
            let kind = if g.coin(90) { 1 } else if g.coin(70) { 0 } else { 2 };
            let at = pick(g, &[-1, -1, 1, 2, 3, 5, 8]);
            set_callback(g8, kind, at, g.coin(50));
        }
        2 | 3 => {
            let t = if g.coin(85) { pick(g, &[0, 1, 1]) } else { pick(g, &[-1, 2, 3, 6, 11, 12, 13]) };
            let code = if (0..=12).contains(&t) && g.coin(50) { 76 } else { 75 };
            callback_op(g8, code, t);
        }
        _ => {
            let t = if g.coin(85) { pick(g, &[0, 1]) } else { pick(g, &[-1, 2, 12, 13]) };
            let code = if (0..=12).contains(&t) && g.coin(50) { 78 } else { 77 };
            callback_op(g8, code, t);
        }
    }
}

/// An operation on the state a run left.
fn gen_after_run(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    match g.below(24) {
        0..=2 => {
            let f = pick(g, &["@s.sol", "@t.sol", ""]);
            let style = pick(g, &[-1, 0, 1, 2, 3, 4, 5]);
            g8.op(|p| {
                p.i(57).s(f.as_bytes()).i(style);
            });
        }
        3 => {
            g8.op(|p| {
                p.i(46).s(pick(g, &[&b"@b.bas"[..], b""]));
            });
        }
        4 => {
            g8.op(|p| {
                p.i(42).s(b"@b.bas");
            });
        }
        5 => {
            g8.op(|p| {
                p.i(25).s(pick(g, &[&b"@i.txt"[..], b""]));
            });
        }
        6 => {
            g8.op(|p| {
                p.i(23).s(pick(g, &[&b"@rd.txt"[..], b""]));
            });
        }
        7 => gen_info_queries(g8, g),
        8 => {
            simple(g8, 79);
        }
        9 | 10 => {
            // A warm start from the current basis (as it is, or alien)
            let mut b = g8.h().get_basis().clone();
            if b.col_status.len() == nc && b.row_status.len() == nr {
                b.alien = g.coin(30);
                if g.coin(20) && nc > 0 {
                    let k = g.below(nc as u64) as usize;
                    b.col_status[k] = HighsBasisStatus::Basic;
                }
                g8.op(|p| {
                    p.i(49);
                    enc_basis(p, &b);
                    p.s(pick(g, &[&b""[..], b"warm"]));
                });
            }
        }
        11 => {
            // A hot start from the current solution (basisForSolution)
            let mut s = g8.h().get_solution().clone();
            if g.coin(30) {
                for v in s.col_value.iter_mut() {
                    *v += pick(g, &[0.0, 0.0, 1e-9, 0.5]);
                }
            }
            if g.coin(50) {
                s.row_dual.clear();
            }
            g8.op(|p| {
                p.i(47);
                enc_solution(p, &s);
            });
        }
        12 => {
            simple(g8, 50);
        }
        13 => {
            simple(g8, pick(g, &[3, 3, 4, 2]));
        }
        14 => {
            let lp = run_lp(g);
            pass_lp(g8, &lp);
        }
        15 => {
            simple(g8, 73);
        }
        16 => {
            let mut s = HighsSolution::default();
            if g.coin(50) {
                s.col_value = vec![0.0; pick(g, &[0, 0, 1])];
            }
            if g.coin(30) {
                s.row_dual = vec![0.0; 1];
            }
            let kind = g.below(2) as i64;
            let b = HighsBasis { valid: g.coin(30), ..HighsBasis::default() };
            g8.op(|p| {
                p.i(80).i(kind);
                enc_solution(p, &s);
                if kind == 1 {
                    enc_basis(p, &b);
                }
            });
        }
        17 => {
            g8.op(|p| {
                p.i(81).i(pick(g, &[1, 1, 0, 2]));
            });
        }
        18 => {
            simple(g8, 59);
        }
        19 => {
            gen_callback(g8, g);
        }
        _ => gen_run_option(g8, g),
    }
}

/// A random run program: the prologue, an LP, options, runs separated by
/// other operations.
fn run_program(g: &mut Gen) -> (Prog, String) {
    let mut g8 = G8::new();
    prologue(&mut g8);
    if g.coin(30) {
        gen_log_route(&mut g8, g);
    }
    if g.coin(40) {
        set_int(&mut g8, "log_dev_level", pick(g, &[1, 2, 3]));
    }
    let lp = if g.coin(10) { run_mip(g) } else { run_lp(g) };
    if g.coin(80) {
        pass_lp(&mut g8, &lp);
    } else {
        let m = HighsModel { lp_: lp, hessian_: HighsHessian::new() };
        gen_pass_model(&mut g8, g, &m);
    }
    if g.coin(40) {
        gen_callback(&mut g8, g);
        if g.coin(80) {
            callback_op(&mut g8, 75, pick(g, &[0, 1, 1]));
        }
    }
    for _ in 0..g.below(4) {
        gen_run_option(&mut g8, g);
    }
    run(&mut g8);
    let len = 3 + g.below(25);
    for _ in 0..len {
        match g.below(10) {
            0..=2 => {
                run(&mut g8);
            }
            3..=7 => gen_after_run(&mut g8, g),
            _ => gen_step(&mut g8, g, None),
        }
    }
    run(&mut g8);
    g8.finish()
}

/// Random run programs.
#[test]
fn highs_run_programs_match() {
    ensure_header();
    let mut g = Gen::new(0x8c8c_0001);
    let mut t = Tally::default();
    for case in 0..n(300) {
        let (p, dir) = run_program(&mut g);
        check_prog_in("highs run programs", case, &p, dir);
        t.cases += 1;
    }
    report_run(&t, "Highs run programs");
}

// ---------------------------------------------------------------------
// Instances

/// The kind and size of an instance model (read with the port).
fn instance_kind(path: &str) -> (&'static str, HighsInt, HighsInt) {
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let Some(mut reader) = highs_rust::io::filereader::Filereader::get_filereader(&quiet.log_options, path.as_bytes()) else {
        return ("unread", 0, 0);
    };
    let mut model = HighsModel::default();
    let r = reader.read_model_from_file(&quiet, path.as_bytes(), &mut model);
    if r != highs_rust::io::filereader::FilereaderRetcode::Ok && r != highs_rust::io::filereader::FilereaderRetcode::Warning {
        return ("unread", 0, 0);
    }
    let lp = &model.lp_;
    let kind = if model.hessian_.dim_ > 0 {
        "QP"
    } else if lp.integrality_.iter().any(|&v| v != HighsVarType::Continuous) {
        "MIP"
    } else {
        "LP"
    };
    (kind, lp.num_col_, lp.num_row_)
}

/// A program on one instance with option set `set`.
fn instance_run_program(g: &mut Gen, path: &str, kind: &str, size: HighsInt, set: u64) -> (Prog, String) {
    let mut g8 = G8::new();
    prologue(&mut g8);
    let small = size <= 600;
    let dev: i64 = if small { pick(g, &[0, 0, 1, 2, 3]) } else { pick(g, &[0, 0, 0, 1]) };
    if dev > 0 {
        set_int(&mut g8, "log_dev_level", dev);
    }
    if g.coin(30) {
        g8.op(|p| {
            p.i(63).i(1);
        });
    }
    if !mps_read_ok(&g8, path) {
        reject("readModel (40): H21/H23 fixed-format reader outside its domain".to_string());
        return g8.finish();
    }
    g8.op(|p| {
        p.i(40).s(path.as_bytes());
    });
    if kind == "MIP" && set % 3 != 2 {
        set_bool(&mut g8, "solve_relaxation", true);
    }
    match set % 8 {
        0 => {
            set_int(&mut g8, "simplex_strategy", 1);
        }
        1 => {
            set_int(&mut g8, "simplex_strategy", 4);
            set_int(&mut g8, "simplex_scale_strategy", pick(g, &[0, 1, 2, 3, 4, 5]));
        }
        2 => {
            set_int(&mut g8, "simplex_strategy", 0);
            if small {
                set_int(&mut g8, "highs_debug_level", pick(g, &[1, 2, 3]));
            }
        }
        3 => {
            set_callback(&mut g8, 1, pick(g, &[1, 3, 10, 30]), false);
            callback_op(&mut g8, 75, 1);
            if g.coin(50) {
                callback_op(&mut g8, 76, 0);
            }
        }
        4 => {
            set_int(&mut g8, "simplex_iteration_limit", pick(g, &[0, 1, 5, 20]));
        }
        5 => {
            set_int(&mut g8, "user_objective_scale", pick(g, &[-1, 1, 2]));
            set_int(&mut g8, "user_bound_scale", pick(g, &[-1, 1, 2]));
        }
        6 => {
            set_string(&mut g8, "solver", pick(g, &["choose", "simplex"]));
            set_string(&mut g8, "presolve", pick(g, &["choose", "on"]));
        }
        _ => {
            set_int(&mut g8, "simplex_strategy", pick(g, &[2, 3]));
        }
    }
    run(&mut g8);
    // What the run left
    g8.op(|p| {
        p.i(57).s(b"@s.sol").i(pick(g, &[0, 1, 2, 3, 4, -1]));
    });
    simple(&mut g8, 79);
    g8.op(|p| {
        p.i(24).i(0).s(b"simplex_iteration_count");
    });
    g8.op(|p| {
        p.i(46).s(b"@b.bas");
    });
    // A second run: warm, after an option change, from the basis file, or
    // after clearing the solver
    match g.below(5) {
        0 => {}
        1 => {
            set_int(&mut g8, "simplex_iteration_limit", HighsInt::MAX as i64);
            set_int(&mut g8, "simplex_strategy", pick(g, &[1, 4]));
        }
        2 => {
            simple(&mut g8, 3);
            g8.op(|p| {
                p.i(42).s(b"@b.bas");
            });
        }
        3 => {
            simple(&mut g8, 3);
        }
        _ => {
            set_callback(&mut g8, 0, -1, false);
            set_string(&mut g8, "presolve", "on");
        }
    }
    run(&mut g8);
    if small && g.coin(50) {
        set_string(&mut g8, "ranging", "on");
        g8.op(|p| {
            p.i(57).s(b"@r.sol").i(pick(g, &[0, 1]));
        });
    }
    g8.finish()
}

/// Every model of `check/instances`, with rotating option sets.
#[test]
fn highs_run_on_instances_match() {
    ensure_header();
    let mut g = Gen::new(0x8c8c_0002);
    let mut t = Tally::default();
    let files = instance_files();
    let mut kinds: BTreeMap<&'static str, u64> = BTreeMap::new();
    let infos: Vec<(String, &'static str, HighsInt)> = files
        .iter()
        .map(|(p, _)| {
            let (k, nc, nr) = instance_kind(p);
            (p.clone(), k, nc + nr)
        })
        .collect();
    for (_, k, _) in &infos {
        *kinds.entry(k).or_insert(0) += 1;
    }
    let unread: Vec<&str> = infos.iter().filter(|(_, k, _)| *k == "unread").map(|(p, _, _)| p.rsplit('/').next().unwrap()).collect();
    eprintln!("    instance models: {kinds:?} (unread: {})", unread.join(", "));
    let mut case = 0;
    for round in 0..n(2) {
        for (k, (path, kind, size)) in infos.iter().enumerate() {
            if *kind == "unread" {
                continue;
            }
            // Big models get one option set per round
            let sets: u64 = if *size > 3000 { 1 } else { 2 };
            for s in 0..sets {
                let set = round * 2 + s + k as u64;
                let (p, dir) = instance_run_program(&mut g, path, kind, *size, set);
                check_prog_in("highs run on instances", case, &p, dir);
                case += 1;
                t.cases += 1;
            }
        }
    }
    report_run(&t, "Highs run on the instance models");
}

// ---------------------------------------------------------------------
// Edges

fn lp_from(cost: &[f64], cl: &[f64], cu: &[f64], rows: &[(&[f64], f64, f64)]) -> HighsLp {
    let nc = cost.len();
    let mut lp = HighsLp::new();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = rows.len() as HighsInt;
    lp.col_cost_ = cost.to_vec();
    lp.col_lower_ = cl.to_vec();
    lp.col_upper_ = cu.to_vec();
    let mut start = vec![0];
    for c in 0..nc {
        for (r, (a, _, _)) in rows.iter().enumerate() {
            if a[c] != 0.0 {
                lp.a_matrix_.index_.push(r as HighsInt);
                lp.a_matrix_.value_.push(a[c]);
            }
        }
        start.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.a_matrix_.start_ = start;
    for (_, lo, up) in rows {
        lp.row_lower_.push(*lo);
        lp.row_upper_.push(*up);
    }
    lp.set_matrix_dimensions();
    lp
}

const INF: f64 = f64::INFINITY;

/// A small feasible LP with a unique optimum (3 columns, 2 rows).
fn edge_lp() -> HighsLp {
    lp_from(
        &[1.0, -2.0, 0.5],
        &[0.0, -1.0, 0.0],
        &[INF, 4.0, 1.0],
        &[(&[1.0, 1.0, 0.0], -INF, 4.0), (&[2.0, -1.0, 1.0], 1.0, 1.0)],
    )
}

/// A larger feasible LP needing several iterations.
fn edge_lp_iter() -> HighsLp {
    lp_from(
        &[-1.0, -2.0, -3.0, -1.0, 2.0],
        &[0.0, 0.0, 0.0, 0.0, -1.0],
        &[4.0, 3.0, 2.0, INF, 1.0],
        &[
            (&[1.0, 1.0, 1.0, 1.0, 0.0], -INF, 6.0),
            (&[1.0, -1.0, 2.0, 0.0, 1.0], -2.0, 5.0),
            (&[0.0, 2.0, 1.0, 1.0, -1.0], 1.0, 7.0),
            (&[3.0, 0.0, 0.0, 1.0, 1.0], 0.0, 9.0),
        ],
    )
}

fn edge_programs() -> Vec<(&'static str, Prog, String, usize)> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, timeful: bool, f: &dyn Fn(&mut G8)| {
        TIMEFUL_OK.with(|c| c.set(timeful));
        let mut g8 = G8::new();
        let before: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        prologue(&mut g8);
        f(&mut g8);
        let after: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        let (p, dir) = g8.finish();
        TIMEFUL_OK.with(|c| c.set(false));
        out.push((name, p, dir, (after - before) as usize));
    };
    let unconstrained = lp_from(&[1.0, -1.0, 0.0], &[0.0, -2.0, -INF], &[3.0, 5.0, INF], &[]);
    let no_cols = {
        let mut lp = HighsLp::new();
        lp.num_row_ = 2;
        lp.row_lower_ = vec![-1.0, 0.0];
        lp.row_upper_ = vec![1.0, INF];
        lp.a_matrix_.start_ = vec![0];
        lp.set_matrix_dimensions();
        lp
    };
    let infeasible_rows = lp_from(&[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[(&[1.0, 1.0], 3.0, INF)]);
    let infeasible_bounds = lp_from(&[1.0, 1.0], &[2.0, 0.0], &[1.0, 1.0], &[(&[1.0, 1.0], -INF, 3.0)]);
    let small_inconsistent = lp_from(&[1.0, 1.0, 1.0], &[1.0, 0.5 + 1e-8, 0.3], &[1.0 - 1e-9, 0.5, 0.3 - 1e-9], &[(&[1.0, 1.0, 1.0], -INF, 3.0)]);
    let unbounded = lp_from(&[-1.0, 0.0], &[0.0, 0.0], &[INF, INF], &[(&[1.0, -1.0], -INF, 2.0)]);
    // Primal infeasible and dual infeasible
    let both = lp_from(&[-1.0, -1.0], &[0.0, 0.0], &[INF, INF], &[(&[1.0, -1.0], 1.0, INF), (&[-1.0, 1.0], 1.0, INF)]);
    let free_fixed = lp_from(&[1.0, 2.0, -1.0], &[-INF, 1.0, -INF], &[INF, 1.0, INF], &[(&[1.0, 1.0, 0.0], 0.0, 4.0), (&[1.0, 0.0, 1.0], -1.0, 1.0)]);
    let no_iteration = lp_from(&[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[(&[1.0, 1.0], -INF, 3.0)]);

    add("empty model", false, &|g8| {
        run(g8);
        let mut lp = HighsLp::new();
        lp.a_matrix_.start_ = vec![0];
        pass_lp(g8, &lp);
        run(g8);
        simple(g8, 73);
        simple(g8, 79);
    });
    add("no rows and no columns", false, &|g8| {
        pass_lp(g8, &unconstrained);
        run(g8);
        g8.op(|p| {
            p.i(57).s(b"").i(1);
        });
        pass_lp(g8, &no_cols);
        run(g8);
        set_string(g8, "presolve", "on");
        pass_lp(g8, &unconstrained);
        run(g8);
        simple(g8, 73);
    });
    add("infeasible, small inconsistencies, unbounded", false, &|g8| {
        for lp in [&infeasible_rows, &infeasible_bounds, &small_inconsistent, &unbounded, &free_fixed, &no_iteration] {
            pass_lp(g8, lp);
            run(g8);
            simple(g8, 79);
            g8.op(|p| {
                p.i(57).s(b"").i(0);
            });
        }
    });
    add("unbounded or infeasible both ways", false, &|g8| {
        for allow in [false, true] {
            set_bool(g8, "allow_unbounded_or_infeasible", allow);
            for strategy in [1, 4] {
                set_int(g8, "simplex_strategy", strategy);
                pass_lp(g8, &both);
                run(g8);
            }
        }
    });
    add("infinite costs", false, &|g8| {
        let mut lp = edge_lp();
        lp.col_cost_[2] = INF;
        pass_lp(g8, &lp);
        run(g8);
        simple(g8, 73);
        lp.col_cost_[2] = -INF;
        pass_lp(g8, &lp);
        run(g8);
        let mut max = lp.clone();
        max.sense_ = ObjSense::Maximize;
        pass_lp(g8, &max);
        run(g8);
        // Errors: no bound to fix at
        let mut bad = edge_lp();
        bad.col_cost_[0] = -INF;
        pass_lp(g8, &bad);
        run(g8);
        bad.sense_ = ObjSense::Maximize;
        bad.col_cost_[0] = INF;
        pass_lp(g8, &bad);
        run(g8);
        bad.col_cost_[0] = -INF;
        bad.col_lower_[0] = -INF;
        pass_lp(g8, &bad);
        run(g8);
        bad.sense_ = ObjSense::Minimize;
        bad.col_cost_[0] = INF;
        pass_lp(g8, &bad);
        run(g8);
        // Infeasible with the variable fixed: kUnknown
        let mut inf = infeasible_rows.clone();
        inf.col_cost_[0] = INF;
        pass_lp(g8, &inf);
        run(g8);
        // A small infinite_cost makes finite costs infinite
        pass_lp(g8, &edge_lp());
        set_double(g8, "infinite_cost", 1.5);
        run(g8);
        set_double(g8, "infinite_cost", 1e20);
        // Integer columns are rounded
        let mut mip = edge_lp();
        mip.col_cost_[1] = -INF;
        mip.col_upper_[1] = 3.5;
        mip.integrality_ = vec![HighsVarType::Continuous, HighsVarType::Integer, HighsVarType::Continuous];
        set_bool(g8, "solve_relaxation", true);
        pass_lp(g8, &mip);
        run(g8);
    });
    add("user scaling", false, &|g8| {
        for (o, b) in [(2, 0), (-2, 0), (0, 2), (0, -3), (3, -1), (-1, 2)] {
            set_int(g8, "user_objective_scale", o);
            set_int(g8, "user_bound_scale", b);
            pass_lp(g8, &edge_lp_iter());
            run(g8);
            g8.op(|p| {
                p.i(57).s(b"").i(0);
            });
            run(g8);
        }
        // Excessive values: errors
        for (o, b) in [(1000, 0), (0, 1000), (-1100, 0), (0, -1100)] {
            set_int(g8, "user_objective_scale", o);
            set_int(g8, "user_bound_scale", b);
            run(g8);
        }
        // Integer columns keep their bounds
        set_int(g8, "user_objective_scale", 1);
        set_int(g8, "user_bound_scale", 2);
        let mut mip = edge_lp_iter();
        mip.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous, HighsVarType::Continuous, HighsVarType::Continuous];
        set_bool(g8, "solve_relaxation", true);
        pass_lp(g8, &mip);
        run(g8);
        // A Hessian oracle: a warning, no scaling (then the QP stub, or,
        // with integrality, the MIQP error)
        g8.op(|p| {
            p.i(32).i(5).i(1).i(5).vd(&[1.0; 25]);
        });
        run(g8);
        set_bool(g8, "solve_relaxation", false);
        let mut miqp = edge_lp_iter();
        miqp.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous, HighsVarType::Continuous, HighsVarType::Continuous];
        pass_lp(g8, &miqp);
        g8.op(|p| {
            p.i(32).i(5).i(1).i(5).vd(&[1.0; 25]);
        });
        run(g8);
    });
    add("warm and hot starts", false, &|g8| {
        pass_lp(g8, &edge_lp_iter());
        run(g8);
        run(g8);
        let b = g8.h().get_basis().clone();
        let s = g8.h().get_solution().clone();
        simple(g8, 3);
        run(g8);
        g8.op(|p| {
            p.i(49);
            enc_basis(p, &b);
            p.s(b"optimal");
        });
        run(g8);
        simple(g8, 3);
        g8.op(|p| {
            p.i(47);
            enc_solution(p, &s);
        });
        run(g8);
        // A solution that is not a basis: basisForSolution fails
        let mut s2 = s.clone();
        for v in s2.col_value.iter_mut() {
            *v += 0.37;
        }
        simple(g8, 3);
        g8.op(|p| {
            p.i(47);
            enc_solution(p, &s2);
        });
        run(g8);
        set_bool(g8, "use_warm_start", false);
        run(g8);
    });
    add("alien bases", false, &|g8| {
        pass_lp(g8, &edge_lp_iter());
        // Singular: two copies of a dependent set
        let mut b = HighsBasis::default();
        b.col_status = vec![HighsBasisStatus::Basic, HighsBasisStatus::Basic, HighsBasisStatus::Basic, HighsBasisStatus::Basic, HighsBasisStatus::Basic];
        b.row_status = vec![HighsBasisStatus::Basic; 4];
        b.alien = true;
        g8.op(|p| {
            p.i(49);
            enc_basis(p, &b);
            p.s(b"alien");
        });
        run(g8);
        b.col_status = vec![HighsBasisStatus::Lower; 5];
        b.row_status = vec![HighsBasisStatus::Upper; 4];
        g8.op(|p| {
            p.i(49);
            enc_basis(p, &b);
            p.s(b"");
        });
        run(g8);
    });
    add("callbacks and interrupts", false, &|g8| {
        // Errors without a callback
        for t in [0, 1, 2, 12] {
            callback_op(g8, 75, t);
            callback_op(g8, 77, t);
        }
        for t in [-1, 13] {
            callback_op(g8, 75, t);
            callback_op(g8, 77, t);
        }
        pass_lp(g8, &edge_lp_iter());
        for at in [1, 2, 3] {
            set_callback(g8, 1, at, true);
            callback_op(g8, 76, 1);
            for t in 2..=12 {
                callback_op(g8, 76, t);
            }
            run(g8);
            simple(g8, 79);
            run(g8);
        }
        // The interrupt flag stays set without reset
        set_callback(g8, 1, 1, false);
        callback_op(g8, 75, 1);
        simple(g8, 3);
        run(g8);
        simple(g8, 3);
        run(g8);
        // The logging callback
        set_callback(g8, 1, -1, false);
        callback_op(g8, 76, 0);
        set_int(g8, "log_dev_level", 2);
        run(g8);
        callback_op(g8, 78, 0);
        callback_op(g8, 77, 1);
        set_callback(g8, 0, -1, false);
        callback_op(g8, 75, 0);
        callback_op(g8, 77, 0);
        // The C form: Phase 15
        set_callback(g8, 2, -1, false);
        // simplex_callback_frequency
        set_callback(g8, 1, 4, false);
        callback_op(g8, 75, 1);
        set_int(g8, "simplex_callback_frequency", 2);
        set_int(g8, "simplex_strategy", 4);
        simple(g8, 3);
        run(g8);
    });
    add("iteration, time and objective limits", false, &|g8| {
        pass_lp(g8, &edge_lp_iter());
        for limit in [0, 1, 2] {
            set_int(g8, "simplex_iteration_limit", limit);
            simple(g8, 3);
            run(g8);
            simple(g8, 79);
        }
        set_int(g8, "simplex_iteration_limit", HighsInt::MAX as i64);
        run(g8);
        for t in [0.0, 1e-300] {
            set_double(g8, "time_limit", t);
            simple(g8, 3);
            run(g8);
        }
        set_double(g8, "time_limit", INF);
        // Objective bounds around the optimum: the dual simplex stops when
        // its objective passes the bound (minimisation)
        simple(g8, 3);
        run(g8);
        let opt = g8.h().get_objective_value();
        for bound in [opt - 1.0, opt - 0.01, opt, opt + 1.0] {
            set_double(g8, "objective_bound", bound);
            simple(g8, 3);
            run(g8);
        }
        set_double(g8, "objective_bound", INF);
        let mut max = edge_lp_iter();
        max.sense_ = ObjSense::Maximize;
        pass_lp(g8, &max);
        run(g8);
        let opt = g8.h().get_objective_value();
        for bound in [-opt - 1.0, opt - 1.0, opt + 1.0] {
            set_double(g8, "objective_bound", bound);
            simple(g8, 3);
            run(g8);
        }
        set_double(g8, "objective_bound", INF);
    });
    add("presolve settings", false, &|g8| {
        for setting in ["off", "choose", "on"] {
            set_string(g8, "presolve", setting);
            pass_lp(g8, &edge_lp());
            run(g8);
            // With a useful basis, presolve is not used
            run(g8);
            pass_lp(g8, &unconstrained);
            run(g8);
            simple(g8, 73);
        }
        // presolve() on the incumbent: errors and the timeout
        let mut lp = edge_lp();
        lp.col_cost_[0] = INF;
        pass_lp(g8, &lp);
        simple(g8, 73);
        set_double(g8, "time_limit", 1e-300);
        pass_lp(g8, &edge_lp());
        simple(g8, 73);
        let mut max = edge_lp();
        max.sense_ = ObjSense::Maximize;
        pass_lp(g8, &max);
        simple(g8, 73);
        // run with presolve and the timeout
        set_string(g8, "presolve", "on");
        set_int(g8, "log_dev_level", 1);
        run(g8);
        set_int(g8, "log_dev_level", 0);
        set_double(g8, "time_limit", INF);
        simple(g8, 73);
        let mut lp0 = HighsLp::new();
        lp0.a_matrix_.start_ = vec![0];
        pass_lp(g8, &lp0);
        simple(g8, 73);
    });
    add("solver strings", false, &|g8| {
        for solver in ["simplex", "choose", "ipm", "ipx", "pdlp", "hipdlp", "qpasm", "bogus"] {
            set_string(g8, "solver", solver);
            pass_lp(g8, &edge_lp());
            run(g8);
            pass_lp(g8, &unconstrained);
            run(g8);
        }
        set_bool(g8, "icrash", true);
        set_string(g8, "solver", "simplex");
        pass_lp(g8, &edge_lp());
        run(g8);
        set_string(g8, "icrash_strategy", "bogus");
        run(g8);
        set_bool(g8, "icrash", false);
    });
    add("simplex strategies and scaling", false, &|g8| {
        for strategy in [0, 1, 2, 3, 4] {
            for scale in [0, 2, 4] {
                set_int(g8, "simplex_strategy", strategy);
                set_int(g8, "simplex_scale_strategy", scale);
                pass_lp(g8, &edge_lp_iter());
                run(g8);
            }
        }
        for (dualize, permute, unscaled) in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 2), (-1, -1, 1)] {
            set_int(g8, "simplex_dualize_strategy", dualize);
            set_int(g8, "simplex_permute_strategy", permute);
            set_int(g8, "simplex_unscaled_solution_strategy", unscaled);
            pass_lp(g8, &edge_lp_iter());
            run(g8);
        }
    });
    add("debug and log levels", true, &|g8| {
        for (debug, dev) in [(0, 1), (1, 2), (2, 3), (3, 0), (3, 3)] {
            set_int(g8, "highs_debug_level", debug);
            set_int(g8, "log_dev_level", dev);
            pass_lp(g8, &edge_lp_iter());
            run(g8);
            run(g8);
        }
        set_bool(g8, "timeless_log", false);
        set_int(g8, "highs_debug_level", 0);
        for dev in [0, 1, 3] {
            set_int(g8, "log_dev_level", dev);
            pass_lp(g8, &edge_lp_iter());
            run(g8);
        }
        g8.op(|p| {
            p.i(63).i(1);
        });
        g8.op(|p| {
            p.i(9).s(b"log_file").s(b"@run.log");
        });
        pass_lp(g8, &edge_lp());
        run(g8);
        g8.op(|p| {
            p.i(23).s(b"");
        });
        g8.op(|p| {
            p.i(23).s(b"@rd.txt");
        });
        g8.op(|p| {
            p.i(22).i(2).s(b"solve_time");
        });
        g8.op(|p| {
            p.i(51).i(11);
        });
        set_bool(g8, "output_flag", false);
        run(g8);
    });
    add("files through options", false, &|g8| {
        pass_lp(g8, &edge_lp_iter());
        set_string(g8, "solution_file", "@run.sol");
        set_string(g8, "write_basis_file", "@run.bas");
        set_string(g8, "write_model_file", "@run.mps");
        for style in [-1, 0, 1, 2, 3, 4] {
            set_int(g8, "write_solution_style", style);
            run(g8);
        }
        set_string(g8, "ranging", "on");
        set_int(g8, "write_solution_style", 1);
        run(g8);
        set_string(g8, "ranging", "off");
        set_string(g8, "read_basis_file", "@run.bas");
        simple(g8, 3);
        run(g8);
        set_string(g8, "read_basis_file", "@none.bas");
        run(g8);
        set_string(g8, "read_basis_file", "");
        set_string(g8, "write_model_file", "@run.lp");
        run(g8);
        set_string(g8, "write_model_file", "@nodir/x.mps");
        run(g8);
        set_string(g8, "write_model_file", "");
        set_string(g8, "write_iis_model_file", "@iis.lp");
        run(g8);
        set_string(g8, "write_iis_model_file", "");
        set_string(g8, "read_solution_file", "@none.sol");
        run(g8);
        set_string(g8, "read_solution_file", "");
        g8.op(|p| {
            p.i(57).s(b"@raw.sol").i(0);
        });
        set_string(g8, "read_solution_file", "@raw.sol");
        simple(g8, 3);
        run(g8);
    });
    add("run twice, after clearSolver, clearModel, new models", false, &|g8| {
        pass_lp(g8, &edge_lp_iter());
        run(g8);
        run(g8);
        simple(g8, 3);
        run(g8);
        simple(g8, 4);
        run(g8);
        simple(g8, 2);
        run(g8);
        pass_lp(g8, &edge_lp());
        run(g8);
        let mut lp = edge_lp();
        lp.col_cost_ = vec![0.0; 3];
        pass_lp(g8, &lp);
        run(g8);
        simple(g8, 0);
        prologue(g8);
        pass_lp(g8, &edge_lp());
        run(g8);
    });
    add("MIP and QP up to their solvers", false, &|g8| {
        let mut mip = edge_lp_iter();
        mip.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous];
        pass_lp(g8, &mip);
        run(g8);
        set_bool(g8, "solve_relaxation", true);
        run(g8);
        set_bool(g8, "solve_relaxation", false);
        // Semi-variables: an error in their assessment, and relaxed
        let mut semi = edge_lp();
        semi.integrality_ = vec![HighsVarType::SemiContinuous, HighsVarType::Continuous, HighsVarType::Continuous];
        semi.col_upper_[0] = INF;
        pass_lp(g8, &semi);
        run(g8);
        set_bool(g8, "solve_relaxation", true);
        semi.col_upper_[0] = 3.0;
        semi.col_lower_[0] = 1.0;
        pass_lp(g8, &semi);
        run(g8);
        simple(g8, 73);
        set_bool(g8, "solve_relaxation", false);
        // A MIP with a solution: completed by fixing the integer columns
        pass_lp(g8, &mip);
        let s = HighsSolution { col_value: vec![1.0, 0.5, 0.0, 1.0, 0.0], ..HighsSolution::default() };
        g8.op(|p| {
            p.i(47);
            enc_solution(p, &s);
        });
        run(g8);
        // QPs: MIQP and non-convex errors, then the QP solver
        let qp = HighsModel { lp_: edge_lp(), hessian_: diag_hessian(3) };
        pass_model(g8, &qp);
        run(g8);
        simple(g8, 73);
        let mut neg = qp.clone();
        neg.hessian_.value_ = vec![-2.0; 3];
        pass_model(g8, &neg);
        run(g8);
        let mut miqp = qp.clone();
        miqp.lp_.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous];
        pass_model(g8, &miqp);
        run(g8);
        set_bool(g8, "solve_relaxation", true);
        run(g8);
        // Linear objectives: multi-objective optimisation (stage 8e)
        pass_lp(g8, &edge_lp());
        g8.op(|p| {
            p.i(35);
            enc_objective(p, &HighsLinearObjective { weight: 1.0, coefficients: vec![1.0, 1.0, 1.0], ..HighsLinearObjective::default() });
            p.i(-1);
        });
        run(g8);
    });
    add("errors of run", false, &|g8| {
        pass_lp(g8, &edge_lp_iter());
        // model_.assess: matrix values above large_matrix_value
        set_double(g8, "large_matrix_value", 1.5);
        run(g8);
        set_double(g8, "large_matrix_value", 1e15);
        // A model status the LP driver must not return (#3383)
        set_int(g8, "simplex_iteration_limit", 0);
        pass_lp(g8, &both);
        run(g8);
        set_int(g8, "simplex_iteration_limit", HighsInt::MAX as i64);
        // postsolve without presolve
        let mut s = HighsSolution::default();
        g8.op(|p| {
            p.i(80).i(0);
            enc_solution(p, &s);
        });
        s.col_value = vec![1.0];
        g8.op(|p| {
            p.i(80).i(0);
            enc_solution(p, &s);
        });
        s.col_value.clear();
        s.row_dual = vec![0.0];
        g8.op(|p| {
            p.i(80).i(0);
            enc_solution(p, &s);
        });
        s.row_dual.clear();
        s.col_dual = vec![0.0];
        s.dual_valid = true;
        g8.op(|p| {
            p.i(80).i(0);
            enc_solution(p, &s);
        });
        let b = HighsBasis { valid: true, col_status: vec![HighsBasisStatus::Basic], ..HighsBasis::default() };
        g8.op(|p| {
            p.i(80).i(1);
            enc_solution(p, &HighsSolution::default());
            enc_basis(p, &b);
        });
    });
    add("threads", false, &|g8| {
        g8.op(|p| {
            p.i(81).i(1);
        });
        pass_lp(g8, &edge_lp());
        set_int(g8, "log_dev_level", 3);
        run(g8);
        g8.op(|p| {
            p.i(81).i(1);
        });
        for t in [2, 0, 1] {
            set_int(g8, "threads", t);
            run(g8);
            simple(g8, 73);
        }
        g8.op(|p| {
            p.i(81).i(0);
        });
        g8.op(|p| {
            p.i(81).i(1);
        });
        for t in [0, 2, 1] {
            set_int(g8, "threads", t);
            run(g8);
        }
        g8.op(|p| {
            p.i(81).i(2);
        });
        run(g8);
        g8.op(|p| {
            p.i(81).i(1);
        });
    });
    out
}

#[test]
fn highs_run_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir, rejected)) in edge_programs().into_iter().enumerate() {
        eprintln!("    edge {case}: {name}, {rejected} operations rejected");
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report_run(&t, "Highs run edges");
}
