//! Stage 8b: program 8, operations on a `Highs` object through its public
//! API (`oracle8b_run` in `shim/phase8.cpp`).
//!
//! - **State.** One `Highs` object per program (op 0 destroys and re-creates
//!   it), and a directory for the program's files: a string that starts
//!   with `'@'` names a file in it. Both sides run in the same directory,
//!   one after the other, so file names in messages are the same; the files
//!   each side leaves are compared byte for byte, then removed.
//! - **Logging.** Standard output (the console log and the writers' output
//!   to `stdout`), the log callback (`setLogCallback`) and the log file
//!   (`log_file`, `openLogFile`) are all compared.
//! - **The header** is logged once per process in both (`logHeader`'s
//!   static flag, `HEADER_LOGGED` in the port). `ensure_header` runs a fixed
//!   program first, in both, that logs it through all three routes and
//!   compares it; every later program runs with the flag set in both.
//! - **After every operation** the status and out-parameters, then the whole
//!   observable state through the getters (`dump_state`).
//! - **The generator** builds programs operation by operation on a shadow
//!   run of the port in a directory of its own. An operation is kept unless
//!   the port notes that the original is undefined there (`cxx::ub`) or
//!   throws (`CxxException`, H37); the rejected operations are counted by
//!   reason. Then the shadow is rebuilt by replaying the kept operations.

use super::harness::{self, n, SHIM_LOCK};
use super::{pick, random_lp, value};
use highs_oracle::dump::{dump_model, first_diff, Dump};
use highs_oracle::ffi5::{Prog, Reader};
use highs_oracle::ffi8b;
use highs_oracle::{Gen, Tally};
use highs_rust::cxx::printf::capture_printf;
use highs_rust::cxx::ub;
use highs_rust::highs::{highs_compilation_date, highs_githash, highs_version, highs_version_major, highs_version_minor, highs_version_patch, Highs};
use highs_rust::lp_data::hconst::*;
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_options::{HighsOptions, NUM_OPTIONS, OPTION_RECORDS};
use highs_rust::lp_data::highs_options_table::OptionDef;
use highs_rust::lp_data::highs_records::RecordValue;
use highs_rust::lp_data::highs_records_table::{INFO_RECORDS, RUN_DATA_RECORDS};
use highs_rust::lp_data::highs_status::HighsStatus;
use highs_rust::lp_data::hstruct::{HessianOracleArgs, HighsBasis, HighsHessianFunctionType, HighsLinearObjective, HighsSolution, HotStart};
use highs_rust::model::highs_hessian::HighsHessian;
use highs_rust::model::highs_model::HighsModel;
use highs_rust::util::highs_int::HighsInt;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "highs_run.rs"]
mod highs_run;
#[path = "highs_changes.rs"]
mod highs_changes;
#[path = "highs_analysis.rs"]
mod highs_analysis;

// ---------------------------------------------------------------------
// Operation codes (as in step8b of the shim)

const OP_NAMES: [&str; 148] = [
    "recreate",
    "clear",
    "clearModel",
    "clearSolver",
    "clearSolverDualData",
    "releaseMemory",
    "setOptionValue(bool)",
    "setOptionValue(HighsInt)",
    "setOptionValue(double)",
    "setOptionValue(string)",
    "setOptionValue(char*)",
    "readOptions",
    "passOptions",
    "resetOptions",
    "writeOptions",
    "getOptionName",
    "getOptionType",
    "getBoolOptionValues",
    "getIntOptionValues",
    "getDoubleOptionValues",
    "getStringOptionValues",
    "getOptionValue",
    "getRunDataValue/Type",
    "writeRunData",
    "getInfoValue/Type",
    "writeInfo",
    "passModel(HighsModel)",
    "passModel(HighsLp)",
    "passModel(raw QP)",
    "passModel(raw LP)",
    "passHessian(HighsHessian)",
    "passHessian(raw)",
    "passHessian(oracle)",
    "checkHessianOracle",
    "passLinearObjectives",
    "addLinearObjective",
    "clearLinearObjectives",
    "passColName",
    "passRowName",
    "passModelName",
    "readModel",
    "matrixImage",
    "readBasis",
    "writeModel",
    "writePresolvedModel",
    "writeLocalModel",
    "writeBasis",
    "setSolution",
    "setSolution(sparse)",
    "setBasis",
    "setBasis()",
    "getters",
    "getColName",
    "getRowName",
    "getColByName",
    "getRowByName",
    "getColIntegrality",
    "writeSolution",
    "readSolution",
    "assessPrimalSolution",
    "status strings",
    "openLogFile",
    "closeLogFile",
    "setLogCallback",
    "deprecated options/info",
    "setHighsLogfile/Output",
    "writeHighsInfo/Options",
    "hot start/freeze",
    "version",
    "write file",
    "defineClock/zeroAllClocks",
    "inline model methods",
    // Stage 8c
    "run",
    "presolve",
    "setCallback",
    "startCallback(int)",
    "startCallback(HighsCallbackType)",
    "stopCallback(int)",
    "stopCallback(HighsCallbackType)",
    "getDualObjectiveValue",
    "postsolve",
    "thread scheduler",
    // Stage 8d
    "addCol",
    "addCols",
    "addVar",
    "addVars",
    "addRow",
    "addRows",
    "changeObjectiveSense",
    "changeObjectiveOffset",
    "changeColIntegrality",
    "changeColsIntegrality(range)",
    "changeColsIntegrality(set)",
    "changeColsIntegrality(mask)",
    "changeColCost",
    "changeColsCost(range)",
    "changeColsCost(set)",
    "changeColsCost(mask)",
    "changeColBounds",
    "changeColsBounds(range)",
    "changeColsBounds(set)",
    "changeColsBounds(mask)",
    "changeRowBounds",
    "changeRowsBounds(range)",
    "changeRowsBounds(set)",
    "changeRowsBounds(mask)",
    "changeCoeff",
    "getCols(range)",
    "getCols(set)",
    "getCols(mask)",
    "getRows(range)",
    "getRows(set)",
    "getRows(mask)",
    "getCoeff",
    "deleteCols(range)",
    "deleteCols(set)",
    "deleteCols(mask)",
    "deleteVars",
    "deleteRows(range)",
    "deleteRows(set)",
    "deleteRows(mask)",
    "scaleCol",
    "scaleRow",
    "getObjectiveSense/Offset",
    // Stage 8e
    "getStandardFormLp",
    "getFixedLp",
    "getDualRay",
    "getDualRaySparse",
    "getDualUnboundednessDirection",
    "getPrimalRay",
    "getRanging",
    "feasibilityRelaxation",
    "getIllConditioning",
    "getObjectiveBoundScaling",
    "getIis",
    "getBasicVariables",
    "getBasisInverseRowSparse",
    "getBasisInverseRow",
    "getBasisInverseCol",
    "getBasisSolve",
    "getBasisTransposeSolve",
    "getReducedRow",
    "getReducedColumn",
    "getKappa",
    "putIterate",
    "getIterate",
    "crossover",
    "writeIisModel",
];

// ---------------------------------------------------------------------
// The interpreter (the Rust twin of step8b)

/// A Hessian oracle over a dense matrix, as the shim's `OracleQ8`.
#[derive(Clone, Default)]
struct OracleQ {
    dim: HighsInt,
    q: Vec<f64>,
    product_ok: bool,
}

fn oracle_call(oq: &OracleQ, call_type: HighsInt, a: HessianOracleArgs<'_>) -> HighsInt {
    let d = oq.dim as usize;
    match call_type {
        0 => {
            let col = a.x_index.unwrap()[0] as usize;
            let row = a.hessian_x_index.unwrap()[0] as usize;
            a.hessian_x_value.unwrap()[0] = oq.q[row * d + col];
            0
        }
        1 => {
            let col = a.x_index.unwrap()[0] as usize;
            let index = a.hessian_x_index.unwrap();
            let value = a.hessian_x_value.unwrap();
            let mut n = 0;
            for r in 0..d {
                let v = oq.q[r * d + col];
                if v != 0.0 {
                    index[n] = r as HighsInt;
                    value[n] = v;
                    n += 1;
                }
            }
            *a.hessian_x_num_entries.unwrap() = n as HighsInt;
            0
        }
        _ => {
            if !oq.product_ok {
                return 1;
            }
            let x = a.x_value.unwrap();
            let y = a.hessian_x_value.unwrap();
            match a.x_num_entries {
                Some(n) => {
                    if n == 0 {
                        return 0;
                    }
                    for v in y.iter_mut().take(d) {
                        *v = 0.0;
                    }
                    let index = a.x_index.unwrap();
                    for &c in index.iter().take(n as usize) {
                        let c = c as usize;
                        for r in 0..d {
                            y[r] += oq.q[r * d + c] * x[c];
                        }
                    }
                }
                None => {
                    for r in 0..d {
                        let mut s = 0.0;
                        for c in 0..d {
                            s += oq.q[r * d + c] * x[c];
                        }
                        y[r] = s;
                    }
                }
            }
            0
        }
    }
}

/// The interpreter's state: the object, the log callback's text and the
/// directory.
struct Interp {
    h: Option<Highs>,
    log: Rc<RefCell<Vec<u8>>>,
    dir: String,
    /// Stage 8c: the user callback's plan and the records of its calls.
    cb: Rc<RefCell<highs_run::CbState>>,
    cb_dump: Rc<RefCell<Dump>>,
}

impl Interp {
    fn new(dir: &str) -> Self {
        // Each program starts without a scheduler on this thread
        Highs::reset_thread_scheduler(true);
        Interp {
            h: Some(Highs::new()),
            log: Rc::new(RefCell::new(Vec::new())),
            dir: dir.to_string(),
            cb: Rc::new(RefCell::new(highs_run::CbState::default())),
            cb_dump: Rc::new(RefCell::new(Dump::default())),
        }
    }
    fn h(&mut self) -> &mut Highs {
        self.h.as_mut().unwrap()
    }
}

/// `In8b::path`: `'@'` names a file in the program's directory.
fn path_of(dir: &str, s: &[u8]) -> String {
    let s = String::from_utf8(s.to_vec()).expect("file names are UTF-8 in the gate");
    if let Some(rest) = s.strip_prefix('@') {
        format!("{dir}/{rest}")
    } else {
        s
    }
}

fn sv(r: &mut Reader) -> String {
    String::from_utf8(r.s()).expect("option strings are UTF-8 in the gate")
}

fn h_of(r: &mut Reader) -> HighsInt {
    r.i() as HighsInt
}

fn vi_of(r: &mut Reader) -> Vec<HighsInt> {
    let n = r.i();
    (0..n).map(|_| r.i() as HighsInt).collect()
}

fn vs_of(r: &mut Reader) -> Vec<Vec<u8>> {
    let n = r.i();
    (0..n).map(|_| r.s()).collect()
}

/// `Arr<T>`: a presence flag and the values.
fn arr_i(r: &mut Reader) -> Option<Vec<HighsInt>> {
    let present = r.i() != 0;
    let v = vi_of(r);
    present.then_some(v)
}

fn arr_d(r: &mut Reader) -> Option<Vec<f64>> {
    let present = r.i() != 0;
    let v = r.vd();
    present.then_some(v)
}

fn status_of(v: HighsInt) -> HighsBasisStatus {
    match v {
        0 => HighsBasisStatus::Lower,
        1 => HighsBasisStatus::Basic,
        2 => HighsBasisStatus::Upper,
        3 => HighsBasisStatus::Zero,
        _ => HighsBasisStatus::Nonbasic,
    }
}

fn read_lp(r: &mut Reader) -> HighsLp {
    let mut lp = HighsLp::new();
    lp.num_col_ = h_of(r);
    lp.num_row_ = h_of(r);
    lp.col_cost_ = r.vd();
    lp.col_lower_ = r.vd();
    lp.col_upper_ = r.vd();
    lp.row_lower_ = r.vd();
    lp.row_upper_ = r.vd();
    lp.a_matrix_.format_ = match r.i() {
        1 => MatrixFormat::Colwise,
        2 => MatrixFormat::Rowwise,
        _ => MatrixFormat::RowwisePartitioned,
    };
    lp.a_matrix_.num_col_ = h_of(r);
    lp.a_matrix_.num_row_ = h_of(r);
    lp.a_matrix_.start_ = vi_of(r);
    lp.a_matrix_.index_ = vi_of(r);
    lp.a_matrix_.value_ = r.vd();
    lp.sense_ = if r.i() < 0 { ObjSense::Maximize } else { ObjSense::Minimize };
    lp.offset_ = r.d();
    lp.model_name_ = r.s();
    lp.objective_name_ = r.s();
    lp.col_names_ = vs_of(r);
    lp.row_names_ = vs_of(r);
    lp.integrality_ = vi_of(r).into_iter().map(|t| HighsVarType::from_u8(t as u8)).collect();
    lp
}

fn read_hessian(r: &mut Reader) -> HighsHessian {
    let mut h = HighsHessian::new();
    h.dim_ = h_of(r);
    h.format_ = if r.i() == 1 { HessianFormat::Triangular } else { HessianFormat::Square };
    h.start_ = vi_of(r);
    h.index_ = vi_of(r);
    h.value_ = r.vd();
    h
}

fn read_model(r: &mut Reader) -> HighsModel {
    let lp = read_lp(r);
    let hessian = read_hessian(r);
    HighsModel { lp_: lp, hessian_: hessian }
}

fn read_objective(r: &mut Reader) -> HighsLinearObjective {
    HighsLinearObjective {
        weight: r.d(),
        offset: r.d(),
        coefficients: r.vd(),
        abs_tolerance: r.d(),
        rel_tolerance: r.d(),
        priority: h_of(r),
    }
}

fn read_basis(r: &mut Reader) -> HighsBasis {
    HighsBasis {
        valid: r.i() != 0,
        alien: r.i() != 0,
        useful: r.i() != 0,
        was_alien: r.i() != 0,
        debug_id: h_of(r),
        debug_update_count: h_of(r),
        debug_origin_name: r.s(),
        col_status: vi_of(r).into_iter().map(status_of).collect(),
        row_status: vi_of(r).into_iter().map(status_of).collect(),
    }
}

fn read_solution(r: &mut Reader) -> HighsSolution {
    HighsSolution {
        value_valid: r.i() != 0,
        dual_valid: r.i() != 0,
        col_value: r.vd(),
        col_dual: r.vd(),
        row_value: r.vd(),
        row_dual: r.vd(),
    }
}

/// `read_pass_options8`.
fn read_pass_options(r: &mut Reader, h: &Highs) -> HighsOptions {
    let mut opt = if r.i() != 0 { h.get_options().clone() } else { HighsOptions::new() };
    let k = r.i();
    for _ in 0..k {
        let index = r.i() as usize;
        match OPTION_RECORDS[index].def {
            OptionDef::Bool { .. } => opt.s.set_bool(index, r.i() != 0),
            OptionDef::Int { .. } => opt.s.set_int(index, h_of(r)),
            OptionDef::Double { .. } => opt.s.set_double(index, r.d()),
            OptionDef::Str { .. } => opt.s.set_string(index, sv(r)),
        }
    }
    opt
}

fn dump_basis(o: &mut Dump, b: &HighsBasis) {
    o.i("basis.valid", b.valid as i64);
    o.i("basis.alien", b.alien as i64);
    o.i("basis.useful", b.useful as i64);
    o.i("basis.was_alien", b.was_alien as i64);
    o.i("basis.debug_id", b.debug_id as i64);
    o.i("basis.debug_update_count", b.debug_update_count as i64);
    o.str("basis.debug_origin_name", &b.debug_origin_name);
    let c: Vec<i64> = b.col_status.iter().map(|&s| s as i64).collect();
    let r: Vec<i64> = b.row_status.iter().map(|&s| s as i64).collect();
    o.vi("basis.col_status", &c);
    o.vi("basis.row_status", &r);
}

fn dump_solution(o: &mut Dump, s: &HighsSolution) {
    o.i("solution.value_valid", s.value_valid as i64);
    o.i("solution.dual_valid", s.dual_valid as i64);
    o.vd("solution.col_value", &s.col_value);
    o.vd("solution.col_dual", &s.col_dual);
    o.vd("solution.row_value", &s.row_value);
    o.vd("solution.row_dual", &s.row_dual);
}

fn dump_objective(o: &mut Dump, lo: &HighsLinearObjective) {
    o.d("lo.weight", lo.weight);
    o.d("lo.offset", lo.offset);
    o.vd("lo.coefficients", &lo.coefficients);
    o.d("lo.abs_tolerance", lo.abs_tolerance);
    o.d("lo.rel_tolerance", lo.rel_tolerance);
    o.i("lo.priority", lo.priority as i64);
}

fn dump_options(o: &mut Dump, opt: &HighsOptions) {
    for k in 0..NUM_OPTIONS {
        let key = format!("opt.{}", OPTION_RECORDS[k].name);
        match OPTION_RECORDS[k].def {
            OptionDef::Bool { .. } => o.i(&key, opt.s.get_bool(k) as i64),
            OptionDef::Int { .. } => o.i(&key, opt.s.get_int(k) as i64),
            OptionDef::Double { .. } => o.d(&key, opt.s.get_double(k)),
            OptionDef::Str { .. } => o.str(&key, opt.s.get_string(k).as_bytes()),
        }
    }
    o.i("opt.log_stream", opt.log_options.log_stream.is_some() as i64);
    o.i("opt.user_log_callback", opt.log_options.user_log_callback.is_some() as i64);
}

fn record(o: &mut Dump, key: &str, v: RecordValue) {
    match v {
        RecordValue::Int64(v) => o.i(key, v),
        RecordValue::Int(v) => o.i(key, v as i64),
        RecordValue::Double(v) => o.d(key, v),
    }
}

/// `dump_state8`.
fn dump_state(o: &mut Dump, h: &Highs) {
    o.i("model_status", *h.get_model_status() as i64);
    o.i("presolve_status", *h.get_model_presolve_status() as i64);
    o.s.extend_from_slice(&dump_model(h.get_model()));
    o.i("num_col", h.get_num_col() as i64);
    o.i("num_row", h.get_num_row() as i64);
    o.i("num_nz", h.get_num_nz() as i64);
    o.i("hessian_num_nz", h.get_hessian_num_nz() as i64);
    o.d("objective_value", h.get_objective_value());
    o.s.extend_from_slice(&dump_model(h.get_presolved_model()));
    let iis = h.get_iis_lp();
    o.i("iis.num_col_", iis.num_col_ as i64);
    o.i("iis.num_row_", iis.num_row_ as i64);
    o.str("iis.a_matrix_.name_", &iis.a_matrix_.name_);
    let num_lo = h.get_num_linear_objectives();
    o.i("num_linear_objectives", num_lo as i64);
    for k in 0..num_lo {
        dump_objective(o, h.get_linear_objective(k));
    }
    dump_basis(o, h.get_basis());
    dump_solution(o, h.get_solution());
    let info = h.get_info();
    o.i("info.valid", info.valid as i64);
    for (k, spec) in INFO_RECORDS.iter().enumerate() {
        record(o, &format!("info.{}", spec.name), info.record_value(k));
    }
    let rd = h.get_run_data();
    o.i("run_data.valid", rd.valid as i64);
    for (k, spec) in RUN_DATA_RECORDS.iter().enumerate() {
        record(o, &format!("run_data.{}", spec.name), rd.record_value(k));
    }
    dump_options(o, &h.get_options());
    o.i("has_invert", h.has_invert() as i64);
    let ss = h.get_simplex_stats();
    o.i("ss.valid", ss.valid as i64);
    o.i("ss.iteration_count", ss.iteration_count as i64);
    o.i("ss.num_invert", ss.num_invert as i64);
    o.i("ss.last_invert_num_el", ss.last_invert_num_el as i64);
    o.i("ss.last_factored_basis_num_el", ss.last_factored_basis_num_el as i64);
    o.d("ss.col_aq_density", ss.col_aq_density);
    o.d("ss.row_ep_density", ss.row_ep_density);
    o.d("ss.row_ap_density", ss.row_ap_density);
    o.d("ss.row_DSE_density", ss.row_dse_density);
    let hs: &HotStart = h.get_hot_start();
    o.i("hot_start.valid", hs.valid as i64);
    o.i("hot_start.refactor_info.use", hs.refactor_info.use_ as i64);
    o.vi("hot_start.refactor_info.pivot_row", &hs.refactor_info.pivot_row);
    o.i("hot_start.nonbasicMove", hs.nonbasic_move.len() as i64);
    o.i("dual_edge_weights", h.get_dual_edge_weights().is_some() as i64);
    if h.has_invert() {
        let bv = h.get_basic_variables_array();
        o.vi("basic_variables", &bv[..h.get_num_row() as usize]);
    }
    o.vd("primal_phase1_dual", h.get_primal_phase1_dual());
    o.i("saved_mip_solutions", h.get_saved_mip_solutions().len() as i64);
    let ic = h.get_icrash_info();
    o.i("icrash.num_iterations", ic.num_iterations as i64);
    o.d("icrash.final_lp_objective", ic.final_lp_objective);
    o.d("icrash.final_quadratic_objective", ic.final_quadratic_objective);
    o.d("icrash.final_residual_norm_2", ic.final_residual_norm_2);
    o.d("icrash.starting_weight", ic.starting_weight);
    o.d("icrash.final_weight", ic.final_weight);
    o.i("icrash.details", ic.details.len() as i64);
    o.vd("icrash.x_values", &ic.x_values);
    o.d("icrash.total_time", ic.total_time);
    o.i("presolve_log.rule", h.get_presolve_log().rule.len() as i64);
    o.d("run_time", h.get_run_time());
    o.i("num_options", h.get_num_options() as i64);
    o.d("infinity", h.get_infinity());
    o.i("sizeof_highs_int", h.get_sizeof_highs_int() as i64);
}

fn log_callback(log: &Rc<RefCell<Vec<u8>>>) -> highs_rust::io::highs_io::UserLogCallback {
    let l = log.clone();
    Rc::new(move |t: HighsLogType, msg: &[u8]| {
        // The C callback receives a C string
        let msg = &msg[..msg.iter().position(|&c| c == 0).unwrap_or(msg.len())];
        let mut b = l.borrow_mut();
        b.extend_from_slice((t as i32).to_string().as_bytes());
        b.push(b'|');
        b.extend_from_slice(msg);
        b.push(0x1f);
    })
}

fn opt_slice<T>(v: &Option<Vec<T>>) -> Option<&[T]> {
    v.as_deref()
}

/// One operation of program 8 (the twin of `step8b`); returns its code.
fn step(st: &mut Interp, r: &mut Reader, o: &mut Dump) -> i64 {
    let op = r.i();
    o.i("op", op);
    let dir = st.dir.clone();
    let mut status = HighsStatus::Ok;
    let mut has_status = true;
    match op {
        0 => {
            st.h = None;
            st.h = Some(Highs::new());
            has_status = false;
        }
        1 => status = st.h().clear(),
        2 => status = st.h().clear_model(),
        3 => status = st.h().clear_solver(),
        4 => status = st.h().clear_solver_dual_data(),
        5 => status = st.h().release_memory(),
        6 => {
            let name = sv(r);
            status = st.h().set_option_value_bool(&name, r.i() != 0);
        }
        7 => {
            let name = sv(r);
            status = st.h().set_option_value_int(&name, h_of(r));
        }
        8 => {
            let name = sv(r);
            status = st.h().set_option_value_double(&name, r.d());
        }
        9 | 10 => {
            let name = sv(r);
            let value = path_of(&dir, &r.s());
            status = st.h().set_option_value_string(&name, &value);
        }
        11 => status = st.h().read_options(&path_of(&dir, &r.s())),
        12 => {
            let opt = read_pass_options(r, st.h.as_ref().unwrap());
            status = st.h().pass_options(&opt);
        }
        13 => status = st.h().reset_options(),
        14 => {
            let f = path_of(&dir, &r.s());
            status = st.h().write_options(&f, r.i() != 0);
        }
        15 => {
            let index = h_of(r);
            let nonnull = r.i() != 0;
            let mut name = String::new();
            status = st.h().get_option_name(index, if nonnull { Some(&mut name) } else { None });
            o.str("name", name.as_bytes());
        }
        16 => {
            let name = sv(r);
            let nonnull = r.i() != 0;
            let mut t = HighsOptionType::Bool;
            status = st.h().get_option_type(&name, if nonnull { Some(&mut t) } else { None });
            o.i("type", t as i64);
        }
        17 => {
            let name = sv(r);
            let mask = r.i();
            let (mut c, mut d) = (false, false);
            status = st.h().get_bool_option_values(&name, (mask & 1 != 0).then_some(&mut c), (mask & 2 != 0).then_some(&mut d));
            o.i("current", c as i64);
            o.i("default", d as i64);
        }
        18 => {
            let name = sv(r);
            let mask = r.i();
            let (mut c, mut lo, mut up, mut d): (HighsInt, HighsInt, HighsInt, HighsInt) = (0, 0, 0, 0);
            status = st.h().get_int_option_values(
                &name,
                (mask & 1 != 0).then_some(&mut c),
                (mask & 2 != 0).then_some(&mut lo),
                (mask & 4 != 0).then_some(&mut up),
                (mask & 8 != 0).then_some(&mut d),
            );
            o.i("current", c as i64);
            o.i("min", lo as i64);
            o.i("max", up as i64);
            o.i("default", d as i64);
        }
        19 => {
            let name = sv(r);
            let mask = r.i();
            let (mut c, mut lo, mut up, mut d) = (0.0, 0.0, 0.0, 0.0);
            status = st.h().get_double_option_values(
                &name,
                (mask & 1 != 0).then_some(&mut c),
                (mask & 2 != 0).then_some(&mut lo),
                (mask & 4 != 0).then_some(&mut up),
                (mask & 8 != 0).then_some(&mut d),
            );
            o.d("current", c);
            o.d("min", lo);
            o.d("max", up);
            o.d("default", d);
        }
        20 => {
            let name = sv(r);
            let mask = r.i();
            let (mut c, mut d) = (String::new(), String::new());
            status = st.h().get_string_option_values(&name, (mask & 1 != 0).then_some(&mut c), (mask & 2 != 0).then_some(&mut d));
            o.str("current", c.as_bytes());
            o.str("default", d.as_bytes());
        }
        21 => {
            let kind = r.i();
            let name = sv(r);
            match kind {
                0 => {
                    let mut v = false;
                    status = st.h().get_option_value_bool(&name, &mut v);
                    o.i("value", v as i64);
                }
                1 => {
                    let mut v: HighsInt = 0;
                    status = st.h().get_option_value_int(&name, &mut v);
                    o.i("value", v as i64);
                }
                2 => {
                    let mut v = 0.0;
                    status = st.h().get_option_value_double(&name, &mut v);
                    o.d("value", v);
                }
                _ => {
                    let mut v = String::new();
                    status = st.h().get_option_value_string(&name, &mut v);
                    o.str("value", v.as_bytes());
                }
            }
        }
        22 | 24 => {
            let kind = r.i();
            let name = sv(r);
            let h = st.h.as_ref().unwrap();
            match kind {
                0 => {
                    let mut v: HighsInt = 0;
                    status = if op == 22 { h.get_run_data_value_int(&name, &mut v) } else { h.get_info_value_int(&name, &mut v) };
                    o.i("value", v as i64);
                }
                1 => {
                    #[cfg(not(feature = "highsint64"))]
                    {
                        let mut v: i64 = 0;
                        status = if op == 22 { h.get_run_data_value_int64(&name, &mut v) } else { h.get_info_value_int64(&name, &mut v) };
                        o.i("value", v);
                    }
                }
                2 => {
                    let mut v = 0.0;
                    status = if op == 22 { h.get_run_data_value_double(&name, &mut v) } else { h.get_info_value_double(&name, &mut v) };
                    // (a run data time is a wall-clock time: its own key,
                    // masked)
                    o.d(if op == 22 && highs_run::is_time_name(&name) { "time_value" } else { "value" }, v);
                }
                _ => {
                    if op == 22 {
                        let mut t = HighsRunDataType::Int;
                        status = h.get_run_data_type(&name, &mut t);
                        o.i("type", t as i64);
                    } else {
                        let mut t = HighsInfoType::Int;
                        status = h.get_info_type(&name, &mut t);
                        o.i("type", t as i64);
                    }
                }
            }
        }
        23 => status = st.h().write_run_data(&path_of(&dir, &r.s())),
        25 => status = st.h().write_info(&path_of(&dir, &r.s())),
        26 => {
            let model = read_model(r);
            status = st.h().pass_model(model);
        }
        27 => {
            let lp = read_lp(r);
            status = st.h().pass_model_lp(lp);
        }
        28 | 29 => {
            let (num_col, num_row, a_num_nz) = (h_of(r), h_of(r), h_of(r));
            let q_num_nz = if op == 28 { h_of(r) } else { 0 };
            let a_format = h_of(r);
            let q_format = if op == 28 { h_of(r) } else { 0 };
            let sense = h_of(r);
            let offset = r.d();
            let (cost, cl, cu, rl, ru) = (arr_d(r), arr_d(r), arr_d(r), arr_d(r), arr_d(r));
            let (a_s, a_i, a_v) = (arr_i(r), arr_i(r), arr_d(r));
            let (q_s, q_i, q_v) = if op == 28 { (arr_i(r), arr_i(r), arr_d(r)) } else { (None, None, None) };
            let integrality = arr_i(r);
            status = if op == 28 {
                st.h().pass_model_qp(
                    num_col,
                    num_row,
                    a_num_nz,
                    q_num_nz,
                    a_format,
                    q_format,
                    sense,
                    offset,
                    opt_slice(&cost),
                    opt_slice(&cl),
                    opt_slice(&cu),
                    opt_slice(&rl),
                    opt_slice(&ru),
                    opt_slice(&a_s),
                    opt_slice(&a_i),
                    opt_slice(&a_v),
                    opt_slice(&q_s),
                    opt_slice(&q_i),
                    opt_slice(&q_v),
                    opt_slice(&integrality),
                )
            } else {
                st.h().pass_model_raw(
                    num_col,
                    num_row,
                    a_num_nz,
                    a_format,
                    sense,
                    offset,
                    opt_slice(&cost),
                    opt_slice(&cl),
                    opt_slice(&cu),
                    opt_slice(&rl),
                    opt_slice(&ru),
                    opt_slice(&a_s),
                    opt_slice(&a_i),
                    opt_slice(&a_v),
                    opt_slice(&integrality),
                )
            };
        }
        30 => {
            let hessian = read_hessian(r);
            status = st.h().pass_hessian(hessian);
        }
        31 => {
            let (dim, num_nz, format) = (h_of(r), h_of(r), h_of(r));
            let (q_s, q_i, q_v) = (arr_i(r), arr_i(r), arr_d(r));
            status = st.h().pass_hessian_raw(dim, num_nz, format, opt_slice(&q_s), opt_slice(&q_i), opt_slice(&q_v));
        }
        32 => {
            let dim = h_of(r);
            let kind = r.i();
            // Each call passes an oracle of its own
            let oq = OracleQ { dim: h_of(r), q: r.vd(), product_ok: kind != 2 };
            let call: Option<HighsHessianFunctionType> = if kind == 0 {
                None
            } else {
                Some(Rc::new(move |t: HighsInt, a: HessianOracleArgs<'_>| oracle_call(&oq, t, a)))
            };
            status = st.h().pass_hessian_oracle(dim, call);
        }
        33 => status = st.h().check_hessian_oracle(r.i() != 0),
        34 => {
            let num = h_of(r);
            let present = r.i() != 0;
            let count = r.i();
            let v: Vec<HighsLinearObjective> = (0..count).map(|_| read_objective(r)).collect();
            status = st.h().pass_linear_objectives(num, if present { Some(&v) } else { None });
        }
        35 => {
            let lo = read_objective(r);
            status = st.h().add_linear_objective(&lo, h_of(r));
        }
        36 => status = st.h().clear_linear_objectives(),
        37 | 38 => {
            let index = h_of(r);
            let name = r.s();
            status = if op == 37 { st.h().pass_col_name(index, &name) } else { st.h().pass_row_name(index, &name) };
        }
        39 => {
            let name = r.s();
            status = st.h().pass_model_name(&name);
        }
        40 => status = st.h().read_model(&path_of(&dir, &r.s())),
        41 => {
            let m = path_of(&dir, &r.s());
            let q = path_of(&dir, &r.s());
            status = st.h().matrix_image(&m, &q);
        }
        42 => status = st.h().read_basis(&path_of(&dir, &r.s())),
        43 => status = st.h().write_model(&path_of(&dir, &r.s())),
        44 => status = st.h().write_presolved_model(&path_of(&dir, &r.s())),
        45 => {
            let mut model = read_model(r);
            let f = path_of(&dir, &r.s());
            status = st.h().write_local_model(&mut model, &f);
            o.s.extend_from_slice(&dump_model(&model));
        }
        46 => status = st.h().write_basis(&path_of(&dir, &r.s())),
        47 => {
            let sol = read_solution(r);
            status = st.h().set_solution(&sol);
        }
        48 => {
            let num = h_of(r);
            let index = arr_i(r);
            let value = arr_d(r);
            status = st.h().set_solution_sparse(num, opt_slice(&index), opt_slice(&value));
        }
        49 => {
            let b = read_basis(r);
            let origin = r.s();
            status = st.h().set_basis(&b, &origin);
        }
        50 => status = st.h().set_basis_none(),
        51 => {
            let kind = r.i();
            has_status = false;
            let h = st.h();
            match kind {
                0 => o.i("v", h.get_num_cols() as i64),
                1 => o.i("v", h.get_num_rows() as i64),
                2 => o.i("v", h.get_num_entries() as i64),
                3 => o.i("v", h.get_simplex_iteration_count() as i64),
                4 => o.d("v", h.get_highs_infinity()),
                5 => o.d("run_time", h.get_highs_run_time()),
                6 => o.i("v", *h.get_model_status_scaled(true) as i64),
                7 => o.i("v", h.get_highs_info().valid as i64),
                8 => o.i("v", h.get_highs_options().output_flag.get() as i64),
                9 => {
                    let mut sense = ObjSense::Minimize;
                    status = h.get_objective_sense(&mut sense);
                    has_status = true;
                    o.i("v", sense as i64);
                }
                10 => {
                    let mut offset = 0.0;
                    status = h.get_objective_offset(&mut offset);
                    has_status = true;
                    o.d("v", offset);
                }
                11 => o.d("run_time", h.get_run_time()),
                12 => o.d("v", h.get_infinity()),
                13 => o.i("v", h.get_sizeof_highs_int() as i64),
                _ => o.str("v", h.compilation_date().as_bytes()),
            }
        }
        52 | 53 => {
            let index = h_of(r);
            let mut name = b"unset".to_vec();
            status = if op == 52 { st.h().get_col_name(index, &mut name) } else { st.h().get_row_name(index, &mut name) };
            o.str("name", &name);
        }
        54 | 55 => {
            let name = r.s();
            let mut index: HighsInt = -7;
            status = if op == 54 { st.h().get_col_by_name(&name, &mut index) } else { st.h().get_row_by_name(&name, &mut index) };
            o.i("index", index as i64);
        }
        56 => {
            let col = h_of(r);
            let mut t = HighsVarType::SemiInteger;
            status = st.h().get_col_integrality(col, &mut t);
            o.i("integrality", t as i64);
        }
        57 => {
            let f = path_of(&dir, &r.s());
            status = st.h().write_solution(&f, h_of(r));
        }
        58 => {
            let f = path_of(&dir, &r.s());
            status = st.h().read_solution(&f, h_of(r));
        }
        59 => {
            let (mut valid, mut integral, mut feasible) = (false, false, false);
            status = st.h().assess_primal_solution(&mut valid, &mut integral, &mut feasible);
            o.i("valid", valid as i64);
            o.i("integral", integral as i64);
            o.i("feasible", feasible as i64);
        }
        60 => {
            let kind = r.i();
            let v = h_of(r);
            has_status = false;
            let h = st.h();
            let s = match kind {
                0 => h.highs_status_to_string(match v {
                    -1 => HighsStatus::Error,
                    0 => HighsStatus::Ok,
                    _ => HighsStatus::Warning,
                }),
                1 => h.presolve_status_to_string(presolve_status_of(v)),
                2 => h.model_status_to_string(model_status_of(v)),
                3 => h.solution_status_to_string(v),
                4 => h.basis_status_to_string(status_of(v)),
                5 => h.basis_validity_to_string(v),
                _ => h.presolve_rule_type_to_string(v),
            };
            o.str("string", s.as_bytes());
        }
        61 => status = st.h().open_log_file(&path_of(&dir, &r.s())),
        62 => status = st.h().close_log_file(),
        63 => {
            let on = r.i() != 0;
            let cb = on.then(|| log_callback(&st.log));
            status = st.h().set_log_callback(cb);
        }
        64 => {
            let kind = r.i();
            match kind {
                0 => {
                    let name = sv(r);
                    status = st.h().set_highs_option_value_bool(&name, r.i() != 0);
                }
                1 => {
                    let name = sv(r);
                    status = st.h().set_highs_option_value_int(&name, h_of(r));
                }
                2 => {
                    let name = sv(r);
                    status = st.h().set_highs_option_value_double(&name, r.d());
                }
                3 | 4 => {
                    let name = sv(r);
                    let value = path_of(&dir, &r.s());
                    status = st.h().set_highs_option_value_string(&name, &value);
                }
                5 => status = st.h().read_highs_options(&path_of(&dir, &r.s())),
                6 => {
                    let opt = read_pass_options(r, st.h.as_ref().unwrap());
                    status = st.h().pass_highs_options(&opt);
                }
                7 => {
                    let mut v = false;
                    status = st.h().get_highs_option_value_bool(&sv(r), &mut v);
                    o.i("value", v as i64);
                }
                8 => {
                    let mut v: HighsInt = 0;
                    status = st.h().get_highs_option_value_int(&sv(r), &mut v);
                    o.i("value", v as i64);
                }
                9 => {
                    let mut v = 0.0;
                    status = st.h().get_highs_option_value_double(&sv(r), &mut v);
                    o.d("value", v);
                }
                10 => {
                    let mut v = String::new();
                    status = st.h().get_highs_option_value_string(&sv(r), &mut v);
                    o.str("value", v.as_bytes());
                }
                11 => {
                    let mut t = HighsOptionType::Bool;
                    status = st.h().get_highs_option_type(&sv(r), &mut t);
                    o.i("type", t as i64);
                }
                12 => status = st.h().reset_highs_options(),
                13 => {
                    let mut v: HighsInt = 0;
                    status = st.h().get_highs_info_value_int(&sv(r), &mut v);
                    o.i("value", v as i64);
                }
                _ => {
                    let mut v = 0.0;
                    status = st.h().get_highs_info_value_double(&sv(r), &mut v);
                    o.d("value", v);
                }
            }
        }
        65 => status = if r.i() == 0 { st.h().set_highs_logfile() } else { st.h().set_highs_output() },
        66 => {
            let kind = r.i();
            let f = path_of(&dir, &r.s());
            let flag = r.i() != 0;
            status = if kind == 0 { st.h().write_highs_info(&f) } else { st.h().write_highs_options(&f, flag) };
        }
        67 => {
            let kind = r.i();
            let mut id: HighsInt = 5;
            status = match kind {
                0 => st.h().set_hot_start(&HotStart::default()),
                1 => st.h().freeze_basis(&mut id),
                2 => st.h().unfreeze_basis(id),
                _ => st.h().frozen_basis_all_data_clear(),
            };
            o.i("id", id as i64);
        }
        68 => {
            has_status = false;
            let h = st.h();
            o.str("version", h.version().as_bytes());
            o.i("major", h.version_major() as i64);
            o.i("minor", h.version_minor() as i64);
            o.i("patch", h.version_patch() as i64);
            o.str("githash", h.githash().as_bytes());
            o.str("highsVersion", highs_version().as_bytes());
            o.i("highsVersionMajor", highs_version_major() as i64);
            o.i("highsVersionMinor", highs_version_minor() as i64);
            o.i("highsVersionPatch", highs_version_patch() as i64);
            o.str("highsGithash", highs_githash().as_bytes());
            o.str("highsCompilationDate", highs_compilation_date().as_bytes());
            o.str("compilationDate", h.compilation_date().as_bytes());
            o.str("notice", h.get_third_party_notice().as_bytes());
        }
        69 => {
            has_status = false;
            let f = path_of(&dir, &r.s());
            let content = r.s();
            let written = std::fs::write(&f, &content).is_ok();
            o.i("written", written as i64);
        }
        70 => {
            has_status = false;
            if r.i() == 0 {
                let name = sv(r);
                let c = st.h().define_clock(&name);
                o.i("clock", c as i64);
            } else {
                st.h().zero_all_clocks();
            }
        }
        71 => {
            let kind = r.i();
            status = match kind {
                0 => st.h().clear_integrality(),
                1 => {
                    let f = if r.i() == 2 { MatrixFormat::Rowwise } else { MatrixFormat::Colwise };
                    st.h().set_matrix_format(f)
                }
                2 => st.h().ensure_colwise(),
                3 => st.h().ensure_rowwise(),
                _ => st.h().clear_model_names(),
            };
        }
        72..=81 => {
            has_status = highs_run::step_8c(st, r, o, op, &mut status);
        }
        82..=123 => {
            has_status = highs_changes::step_8d(st, r, o, op, &mut status);
        }
        124..=147 => {
            has_status = highs_analysis::step_8e(st, r, o, op, &mut status);
        }
        _ => has_status = false,
    }
    // Records of the user callback's calls (other than logging)
    let records = std::mem::take(&mut st.cb_dump.borrow_mut().s);
    o.s.extend_from_slice(&records);
    if has_status {
        o.i("status", status as i64);
    }
    dump_state(o, st.h.as_ref().unwrap());
    op
}

fn presolve_status_of(v: HighsInt) -> HighsPresolveStatus {
    use HighsPresolveStatus as P;
    [
        P::NotPresolved,
        P::NotReduced,
        P::Infeasible,
        P::UnboundedOrInfeasible,
        P::Reduced,
        P::ReducedToEmpty,
        P::Timeout,
        P::NullError,
        P::OptionsError,
        P::NotSet,
        P::OutOfMemory,
        P::Exception,
        P::MatrixValueError,
    ][(v + 1) as usize]
}

fn model_status_of(v: HighsInt) -> HighsModelStatus {
    use HighsModelStatus as M;
    [
        M::Notset,
        M::LoadError,
        M::ModelError,
        M::PresolveError,
        M::SolveError,
        M::PostsolveError,
        M::ModelEmpty,
        M::Optimal,
        M::Infeasible,
        M::UnboundedOrInfeasible,
        M::Unbounded,
        M::ObjectiveBound,
        M::ObjectiveTarget,
        M::TimeLimit,
        M::IterationLimit,
        M::Unknown,
        M::SolutionLimit,
        M::Interrupt,
        M::MemoryLimit,
        M::HighsInterrupt,
    ][v as usize]
}

/// Runs a program in the port in `dir`: (dump, log callback text, stdout).
fn run_port(p: &Prog, dir: &str) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut st = Interp::new(dir);
    let (dump, out) = capture_printf(|| {
        let mut r = Reader::new(p);
        let mut o = Dump::default();
        while r.more() {
            step(&mut st, &mut r, &mut o);
        }
        st.h = None;
        o
    });
    let log = st.log.borrow().clone();
    (dump.s, log, out)
}

// ---------------------------------------------------------------------
// Directories and comparison

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_dir(kind: &str) -> String {
    let k = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("highs8b-{}-{kind}-{k}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.to_str().unwrap().to_string()
}

/// The files in `dir` (name, bytes), sorted; the directory is emptied.
fn take_files(dir: &str) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if p.is_dir() {
            v.push((format!("{name}/"), Vec::new()));
            let _ = std::fs::remove_dir_all(&p);
        } else {
            v.push((name, std::fs::read(&p).unwrap_or_default()));
            let _ = std::fs::remove_file(&p);
        }
    }
    v.sort();
    v
}

thread_local! {
    static VOLUME: RefCell<(u64, u64, u64, u64, u64)> = const { RefCell::new((0, 0, 0, 0, 0)) };
}

/// Runs `p` in the reference and in the port, in a fresh directory, and
/// compares dumps, logs, standard output and the files left.
fn check_prog(what: &str, case: u64, p: &Prog) -> ((Vec<u8>, Vec<u8>, Vec<u8>), Vec<(String, Vec<u8>)>) {
    check_prog_in(what, case, p, new_dir("run"))
}

/// `check_prog` in `dir` (emptied first, removed after): a generated
/// program runs in the directory its shadow ran in, so that file contents
/// that name files (option files with a log file, for one) mean the same.
pub(super) fn check_prog_in(what: &str, case: u64, p: &Prog, dir: String) -> ((Vec<u8>, Vec<u8>, Vec<u8>), Vec<(String, Vec<u8>)>) {
    take_files(&dir);
    if std::env::var("HIGHS_ORACLE_TRACE").is_ok() {
        eprintln!("--- {what} case {case}: ia {:?}\n    da {:?}\n    sa {:?}", p.ia, p.da, String::from_utf8_lossy(&p.sa));
    }
    if let Ok(path) = std::env::var("HIGHS_ORACLE_LAST_PROG") {
        // The program about to run, for replaying a crash of the reference
        let text = format!("{what} case {case}\n{:?}\n{:?}\n{:?}\n", p.ia, p.da.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), p.sa);
        std::fs::write(&path, text).unwrap();
    }
    let cpp = {
        let _l = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ffi8b::run(p, &dir)
    };
    let cpp_files = take_files(&dir);
    let rust = run_port(p, &dir);
    let rust_files = take_files(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    // Wall-clock times (stage 8c): only the listed fields, on both sides
    let (cpp, rust, cpp_files, rust_files) = highs_run::mask_times(cpp, rust, cpp_files, rust_files);
    if std::env::var("HIGHS_ORACLE_SHOW_PROG").is_ok() && (cpp != rust || cpp_files != rust_files) {
        eprintln!("--- program: ia {:?}\n    da {:?}\n    sa {:?}", p.ia, p.da, String::from_utf8_lossy(&p.sa));
    }
    if let Ok(path) = std::env::var("HIGHS_ORACLE_LOG_TO") {
        // For looking at what the programs report (which branches ran).
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
        f.write_all(&cpp.2).unwrap();
        f.write_all(&cpp.1).unwrap();
        // The port's side, next to it (for a diff of the two)
        let mut g = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.rust", path)).unwrap();
        g.write_all(&rust.2).unwrap();
        g.write_all(&rust.1).unwrap();
    }
    if cpp.0 != rust.0 && std::env::var("HIGHS_ORACLE_SHOW_OP").is_ok() {
        show_differing_op(p, &cpp.0, &rust.0);
    }
    harness::compare(what, case, &cpp, &rust);
    let names = |v: &[(String, Vec<u8>)]| v.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
    assert_eq!(names(&cpp_files), names(&rust_files), "{what} case {case}: the files left differ");
    for ((name, a), (_, b)) in cpp_files.iter().zip(rust_files.iter()) {
        if a != b {
            let (na, nb) = (harness::nan_class(a), harness::nan_class(b));
            if na == nb {
                highs_oracle::NAN_PAYLOAD_DIFFS.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            panic!("{what} case {case}: file {name} differs:{}", first_diff(&na, &nb));
        }
    }
    VOLUME.with(|v| {
        let mut v = v.borrow_mut();
        v.0 += rust.0.len() as u64;
        v.1 += rust.1.len() as u64;
        v.2 += rust.2.len() as u64;
        v.3 += rust_files.len() as u64;
        v.4 += rust_files.iter().map(|(_, b)| b.len() as u64).sum::<u64>();
    });
    (cpp, cpp_files)
}

/// Prints the operation of `p` whose dump differs first (for debugging).
fn show_differing_op(p: &Prog, a: &[u8], b: &[u8]) {
    let (la, lb): (Vec<&[u8]>, Vec<&[u8]>) = (a.split(|&c| c == b'\n').collect(), b.split(|&c| c == b'\n').collect());
    let mut k = 0usize;
    for (x, y) in la.iter().zip(lb.iter()) {
        if x.starts_with(b"op=") {
            k += 1;
        }
        if x != y {
            break;
        }
    }
    // Replay the program on the port to find the operation's extent
    let dir = new_dir("show");
    let mut st = Interp::new(&dir);
    let mut r = Reader::new(p);
    let mut ops = 0usize;
    let mut found = None;
    while r.more() {
        ops += 1;
        let mut o = Dump::default();
        let (code, out) = capture_printf(|| step(&mut st, &mut r, &mut o));
        if ops == k {
            found = Some((code, out, o.s));
            break;
        }
    }
    if let Some((code, out, dump)) = found {
        let head: Vec<&[u8]> = dump.split(|&c| c == b'\n').take(6).collect();
        eprintln!(
            "first difference in operation {k}: code {code} ({}); the port printed:\n{}\n  and dumped: {}",
            OP_NAMES[code as usize],
            String::from_utf8_lossy(&out),
            String::from_utf8_lossy(&head.join(&b' '))
        );
    }
    st.h = None;
    let _ = std::fs::remove_dir_all(&dir);
}

fn report_volume() {
    VOLUME.with(|v| {
        let v = v.borrow();
        eprintln!(
            "    compared: {} KiB of dumps, {} KiB of callback log, {} KiB of standard output, {} files ({} KiB)",
            v.0 >> 10,
            v.1 >> 10,
            v.2 >> 10,
            v.3,
            v.4 >> 10
        );
    });
    highs_run::report_masks();
}

// ---------------------------------------------------------------------
// The header: logged once per process, in both

static HEADER: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();

/// Runs, once per process and before any other program 8, a program that
/// logs the header through the console, the log callback and a log file,
/// and compares it. Every later program runs with the header flag set.
pub(super) fn ensure_header() {
    let r = HEADER.get_or_init(|| {
        let mut p = Prog::default();
        p.i(9).s(b"log_file").s(b"@header.log");
        p.i(63).i(1);
        p.i(39).s(b"header");
        p.i(51).i(5);
        match std::panic::catch_unwind(|| check_prog("header", 0, &p)) {
            Ok((cpp, files)) => {
                // The header went to all three routes in the reference.
                let header = b"Running HiGHS 1.16.1 (git hash: ae2dc9ee98): Copyright (c) 2026 under MIT licence terms";
                let has = |t: &[u8]| t.windows(header.len()).any(|w| w == header);
                if !has(&cpp.1) || !has(&cpp.2) || !files.iter().any(|(_, b)| has(b)) {
                    return Err("the reference did not log the header on all three routes".to_string());
                }
                Ok(())
            }
            Err(e) => Err(e.downcast_ref::<String>().cloned().unwrap_or_else(|| "panic".to_string())),
        }
    });
    if let Err(e) = r {
        panic!("the header program failed: {e}");
    }
}

#[test]
fn highs_object_header_match() {
    ensure_header();
    assert!(highs_rust::highs::HEADER_LOGGED.load(Ordering::SeqCst));
    eprintln!("[{} {}] Highs header: logged once, identical on all three routes", highs_oracle::VARIANT, &highs_oracle::COMMIT[..10]);
}

// ---------------------------------------------------------------------
// Encoding (the inverse of the readers above)

pub(super) fn enc_lp(p: &mut Prog, lp: &HighsLp) {
    let m = &lp.a_matrix_;
    let format = match m.format_ {
        MatrixFormat::Colwise => 1,
        MatrixFormat::Rowwise => 2,
        MatrixFormat::RowwisePartitioned => 3,
    };
    p.i(lp.num_col_ as i64)
        .i(lp.num_row_ as i64)
        .vd(&lp.col_cost_)
        .vd(&lp.col_lower_)
        .vd(&lp.col_upper_)
        .vd(&lp.row_lower_)
        .vd(&lp.row_upper_)
        .i(format)
        .i(m.num_col_ as i64)
        .i(m.num_row_ as i64)
        .vi(&m.start_)
        .vi(&m.index_)
        .vd(&m.value_)
        .i(lp.sense_ as i64)
        .d(lp.offset_)
        .s(&lp.model_name_)
        .s(&lp.objective_name_);
    p.i(lp.col_names_.len() as i64);
    for n in &lp.col_names_ {
        p.s(n);
    }
    p.i(lp.row_names_.len() as i64);
    for n in &lp.row_names_ {
        p.s(n);
    }
    let integrality: Vec<i64> = lp.integrality_.iter().map(|&t| t as u8 as i64).collect();
    p.vi(&integrality);
}

pub(super) fn enc_hessian(p: &mut Prog, h: &HighsHessian) {
    p.i(h.dim_ as i64).i(if h.format_ == HessianFormat::Triangular { 1 } else { 2 }).vi(&h.start_).vi(&h.index_).vd(&h.value_);
}

pub(super) fn enc_model(p: &mut Prog, m: &HighsModel) {
    enc_lp(p, &m.lp_);
    enc_hessian(p, &m.hessian_);
}

pub(super) fn enc_objective(p: &mut Prog, lo: &HighsLinearObjective) {
    p.d(lo.weight).d(lo.offset).vd(&lo.coefficients).d(lo.abs_tolerance).d(lo.rel_tolerance).i(lo.priority as i64);
}

pub(super) fn enc_basis(p: &mut Prog, b: &HighsBasis) {
    let c: Vec<i64> = b.col_status.iter().map(|&s| s as i64).collect();
    let r: Vec<i64> = b.row_status.iter().map(|&s| s as i64).collect();
    p.i(b.valid as i64)
        .i(b.alien as i64)
        .i(b.useful as i64)
        .i(b.was_alien as i64)
        .i(b.debug_id as i64)
        .i(b.debug_update_count as i64)
        .s(&b.debug_origin_name)
        .vi(&c)
        .vi(&r);
}

pub(super) fn enc_solution(p: &mut Prog, s: &HighsSolution) {
    p.i(s.value_valid as i64).i(s.dual_valid as i64).vd(&s.col_value).vd(&s.col_dual).vd(&s.row_value).vd(&s.row_dual);
}

pub(super) fn enc_arr_i(p: &mut Prog, a: &Option<Vec<HighsInt>>) {
    p.i(a.is_some() as i64);
    p.vi(a.as_deref().unwrap_or(&[]));
}

pub(super) fn enc_arr_d(p: &mut Prog, a: &Option<Vec<f64>>) {
    p.i(a.is_some() as i64);
    p.vd(a.as_deref().unwrap_or(&[]));
}

// ---------------------------------------------------------------------
// The generator

thread_local! {
    /// Accepted operations by code.
    static OPS: RefCell<[u64; 148]> = const { RefCell::new([0; 148]) };
    /// Rejected operations by code and first note.
    pub(super) static REJECTIONS: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
    /// Statuses returned, by operation code and status.
    static STATUSES: RefCell<BTreeMap<(i64, i64), u64>> = const { RefCell::new(BTreeMap::new()) };
    static SILENT_PANIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PANIC_AT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn silent_panics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !SILENT_PANIC.with(|c| c.get()) {
                previous(info);
            } else if let Some(l) = info.location() {
                // Where a silenced panic happened (the rejections name it)
                let file = l.file().rsplit('/').next().unwrap_or("");
                PANIC_AT.with(|p| *p.borrow_mut() = format!("{file}:{}", l.line()));
            }
        }));
    });
}

fn reject(what: String) {
    REJECTIONS.with(|c| *c.borrow_mut().entry(what).or_insert(0) += 1);
}

/// The generator: the program so far, and a shadow run of it in the port
/// in a directory of its own.
pub(super) struct G8 {
    shadow: Interp,
    pub(super) gen_dir: String,
    p: Prog,
    ops: Vec<Prog>,
    /// Files (relative names) that Highs wrote as models in the shadow and
    /// that no later operation overwrote: the fixed-format MPS reader is
    /// used only on these (H21, H23).
    model_files: BTreeSet<String>,
    /// Stage 8c: the program runs solves, so the options must stay in the
    /// gate's domain (`highs_run::run_domain_notes`).
    pub(super) run_domain: bool,
}

impl Drop for G8 {
    fn drop(&mut self) {
        self.shadow.h = None;
        if !self.gen_dir.is_empty() {
            let _ = std::fs::remove_dir_all(&self.gen_dir);
        }
    }
}

impl G8 {
    pub(super) fn new() -> Self {
        let gen_dir = new_dir("gen");
        G8 { shadow: Interp::new(&gen_dir), gen_dir, p: Prog::default(), ops: Vec::new(), model_files: BTreeSet::new(), run_domain: false }
    }

    pub(super) fn h(&self) -> &Highs {
        self.shadow.h.as_ref().unwrap()
    }

    /// The program and its directory (the shadow's, emptied), for
    /// `check_prog_in`.
    pub(super) fn finish(mut self) -> (Prog, String) {
        self.shadow.h = None;
        take_files(&self.gen_dir);
        let dir = std::mem::take(&mut self.gen_dir);
        (std::mem::take(&mut self.p), dir)
    }

    fn nc(&self) -> HighsInt {
        self.h().get_num_col()
    }

    fn nr(&self) -> HighsInt {
        self.h().get_num_row()
    }

    fn run_on_shadow(&mut self, one: &Prog) -> (Result<(), Box<dyn std::any::Any + Send>>, Vec<&'static str>, Vec<i64>) {
        silent_panics();
        SILENT_PANIC.with(|c| c.set(true));
        let mut codes = Vec::new();
        let mut statuses = Vec::new();
        let (caught, notes) = ub::capture(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                capture_printf(|| {
                    let mut r = Reader::new(one);
                    while r.more() {
                        let mut o = Dump::default();
                        codes.push(step(&mut self.shadow, &mut r, &mut o));
                        statuses.push(status_in(&o.s));
                    }
                });
            }))
        });
        SILENT_PANIC.with(|c| c.set(false));
        let _ = codes;
        (caught, notes, statuses)
    }

    /// Rebuilds the shadow from the kept operations, in an emptied
    /// directory.
    fn rebuild(&mut self) {
        self.shadow.h = None;
        take_files(&self.gen_dir);
        self.shadow = Interp::new(&self.gen_dir);
        let ops = std::mem::take(&mut self.ops);
        for one in &ops {
            let (caught, notes, _) = self.run_on_shadow(one);
            assert!(caught.is_ok() && notes.is_empty(), "the shadow's replay differs");
        }
        self.ops = ops;
    }

    /// Runs `one` on the shadow; keeps it unless the port notes behaviour
    /// the original does not define, or the original would throw.
    fn try_op(&mut self, one: Prog) -> bool {
        let op = one.ia[0];
        if self.run_domain && op == 72 && self.shadow.h.is_some() {
            // run reads and writes the files its options name: they must
            // be the program's (checked before the shadow writes them)
            let o = self.h().get_options();
            let files = [&o.read_solution_file, &o.read_basis_file, &o.write_model_file, &o.solution_file, &o.write_basis_file, &o.write_iis_model_file];
            if files.iter().any(|f| !f.is_empty() && !f.starts_with(&self.gen_dir)) {
                drop(o);
                reject(format!("{} ({op}): gate: a file option of run outside the program's directory", OP_NAMES[op as usize]));
                return false;
            }
        }
        let (caught, mut notes, statuses) = self.run_on_shadow(&one);
        if let Err(e) = caught {
            if e.downcast_ref::<highs_rust::cxx::istream::CxxException>().is_some() {
                notes.push("H37: a C++ exception would terminate the original");
            } else if op >= 72 || self.run_domain {
                // Stage 8c: a panic in a solve (the PAMI rollback, H49) or
                // after one is rejected and reported by its message
                let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                let first = notes.first().copied().unwrap_or("");
                let at = PANIC_AT.with(|p| p.borrow().clone());
                if first.is_empty() {
                    if let Ok(dir) = std::env::var("HIGHS_ORACLE_PANIC_DIR") {
                        // The program up to and with the operation that
                        // panicked without a note (for highs_object_replay)
                        let all = |a: &Vec<i64>, b: &Vec<i64>| [&a[..], &b[..]].concat();
                        let da: Vec<u64> = [&self.p.da[..], &one.da[..]].concat().iter().map(|d| d.to_bits()).collect();
                        let text = format!("panic at {at}\n{:?}\n{:?}\n{:?}\n", all(&self.p.ia, &one.ia), da, [&self.p.sa[..], &one.sa[..]].concat());
                        let k = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
                        std::fs::write(format!("{dir}/panic{k}.txt"), text).unwrap();
                    }
                }
                reject(format!("{} ({op}): panic at {at}: {} [{first}]", OP_NAMES[op as usize], msg.lines().next().unwrap_or("")));
                self.rebuild();
                return false;
            } else {
                let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                panic!(
                    "the port panicked in operation {op} ({}): {msg}\n  program so far: ia {:?}\n  da {:?}\n  sa {:?}\n  operation: ia {:?} da {:?} sa {:?}",
                    OP_NAMES[op as usize],
                    self.p.ia,
                    self.p.da,
                    String::from_utf8_lossy(&self.p.sa),
                    one.ia,
                    one.da,
                    String::from_utf8_lossy(&one.sa)
                );
            }
        }
        // Options whose effect leaves the program's directory: the matrix
        // pictures that passModel writes go to the working directory, and a
        // log file must be one of the program's.
        if notes.is_empty() && self.shadow.h.is_some() {
            let o = self.h().get_options();
            if o.write_matrix_image || o.write_hessian_image {
                notes.push("gate: picture options write to the working directory");
            }
            if !o.log_file.is_empty() && !o.log_file.starts_with(&self.gen_dir) {
                notes.push("gate: a log file outside the program's directory");
            }
            // run, presolve and postsolve, and the operations of stage 8e that
            // solve in this object or with its options: feasibilityRelaxation,
            // getIis and writeIisModel (the timer reports are printf output,
            // so output_flag does not hide them)
            if self.run_domain && matches!(op, 72 | 73 | 80 | 131 | 134 | 147) {
                notes.extend(highs_run::run_domain_notes(&o));
            }
        }
        if !notes.is_empty() {
            reject(format!("{} ({op}): {}", OP_NAMES[op as usize], notes[0]));
            self.rebuild();
            return false;
        }
        OPS.with(|c| c.borrow_mut()[op as usize] += 1);
        highs_run::tally_accepted(&one, self.h());
        for s in statuses {
            STATUSES.with(|c| *c.borrow_mut().entry((op, s)).or_insert(0) += 1);
        }
        self.p.ia.extend_from_slice(&one.ia);
        self.p.da.extend_from_slice(&one.da);
        self.p.sa.extend_from_slice(&one.sa);
        self.ops.push(one);
        true
    }

    pub(super) fn op(&mut self, f: impl FnOnce(&mut Prog)) -> bool {
        let mut one = Prog::default();
        f(&mut one);
        self.try_op(one)
    }

    /// The bytes of a file of the shadow's directory.
    fn file(&self, rel: &str) -> Option<Vec<u8>> {
        std::fs::read(format!("{}/{rel}", self.gen_dir)).ok()
    }
}

/// The status a dumped operation returned (`status=` before the state), or
/// 9 when it returns none.
fn status_in(dump: &[u8]) -> i64 {
    let text = String::from_utf8_lossy(dump);
    for line in text.lines() {
        if line.starts_with("model_status=") {
            break;
        }
        if let Some(v) = line.strip_prefix("status=") {
            return v.parse().unwrap_or(9);
        }
    }
    9
}

// ----- values

fn opt_names_valid(g: &mut Gen) -> &'static str {
    OPTION_RECORDS[g.below(NUM_OPTIONS as u64) as usize].name
}

fn opt_name(g: &mut Gen) -> String {
    if g.coin(8) {
        pick(g, &["no_such_option", "", "Presolve", " presolve", "presolve ", "model_file", "time_limit\t"]).to_string()
    } else {
        opt_names_valid(g).to_string()
    }
}

/// Options that must not be set to `true` (they write to the working
/// directory) or to names outside the program's directory.
const RESTRICTED: [&str; 3] = ["write_matrix_image", "write_hessian_image", "log_file"];

fn int_value_for(g: &mut Gen, index: usize) -> HighsInt {
    match OPTION_RECORDS[index].def {
        OptionDef::Int { default, lower, upper } => {
            let span = (upper as i64).saturating_sub(lower as i64);
            match g.below(9) {
                0 => default,
                1 => lower,
                2 => upper,
                3 => lower.wrapping_sub(1),
                4 => upper.wrapping_add(1),
                5 => pick(g, &[-1, 0, 1, 2, 3, 100, HighsInt::MAX, HighsInt::MIN]),
                _ => (lower as i64 + g.below((span.min(1000) + 1) as u64) as i64) as HighsInt,
            }
        }
        _ => pick(g, &[0, 1, -1, 5]),
    }
}

fn double_value_for(g: &mut Gen, index: usize) -> f64 {
    match OPTION_RECORDS[index].def {
        OptionDef::Double { default, lower, upper } => match g.below(10) {
            0 => default,
            1 => lower,
            2 => upper,
            3 => lower - 1.0,
            4 => upper * 2.0 + 1.0,
            5 => f64::NAN,
            6 => pick(g, &[f64::INFINITY, -f64::INFINITY, 0.0, -0.0, 1e-300, 1e300]),
            7 => default * pick(g, &[0.5, 2.0, 10.0, 0.1]),
            _ => {
                let a = if lower.is_finite() { lower } else { -1e6 };
                let b = if upper.is_finite() { upper } else { 1e6 };
                a + (b - a) * (g.below(1001) as f64 / 1000.0)
            }
        },
        _ => value(g),
    }
}

const STRING_VALUES: [&str; 30] = [
    "off", "on", "choose", "simplex", "ipm", "ipx", "pdlp", "hipdlp", "qpasm", "Off", "ON", "bogus", "", " on ", "augmented", "normaleq",
    "tree", "node", "both", "metis", "amd", "rcm", "multifrontal", "uplooking", "true", "false", "1", "x.sol", "CHOOSE", "Simplex",
];

/// A string value for record `index` (file options get a name in the
/// program's directory; `hipo` and other unavailable values are left out,
/// H20).
fn string_value_for(g: &mut Gen, index: usize) -> Vec<u8> {
    let name = OPTION_RECORDS[index].name;
    if name == "log_file" {
        return pick(g, &[&b"@a.log"[..], b"@b.log", b""]).to_vec();
    }
    if name.ends_with("_file") {
        return pick(g, &[&b"@f.out"[..], b"", b"name with space"]).to_vec();
    }
    pick(g, &STRING_VALUES).as_bytes().to_vec()
}

/// A value as text for any record (for setOptionValue(string) and
/// option files).
fn text_value_for(g: &mut Gen, index: usize) -> Vec<u8> {
    match OPTION_RECORDS[index].def {
        OptionDef::Bool { .. } => pick(g, &["true", "false", "T", "f", "on", "off", "1", "0", "yes", " true "]).as_bytes().to_vec(),
        OptionDef::Int { .. } => {
            if g.coin(20) {
                pick(g, &["1.5", "abc", "", " 7", "+3", "-0", "2147483648", "1e3"]).as_bytes().to_vec()
            } else {
                int_value_for(g, index).to_string().into_bytes()
            }
        }
        OptionDef::Double { .. } => {
            if g.coin(25) {
                pick(g, &["inf", "-inf", "+inf", "INF", "1e400", "abc", "", "1.5e-3", "0x10", "nan", " 2.5", "1,5"]).as_bytes().to_vec()
            } else {
                let v = double_value_for(g, index);
                if v.is_nan() {
                    b"0.5".to_vec()
                } else if v.is_infinite() {
                    if v > 0.0 { b"inf".to_vec() } else { b"-inf".to_vec() }
                } else {
                    format!("{v:e}").into_bytes()
                }
            }
        }
        OptionDef::Str { .. } => string_value_for(g, index),
    }
}

fn index_of(name: &str) -> Option<usize> {
    OPTION_RECORDS.iter().position(|r| r.name == name)
}

/// A typed setOptionValue for a random option (ops 6 to 10 and the
/// deprecated 64/0..4).
fn gen_set_option(g8: &mut G8, g: &mut Gen) {
    let name = opt_name(g);
    let index = index_of(&name);
    let deprecated = g.coin(8);
    // The type: mostly the record's own, sometimes another one.
    let rec_kind = match index.map(|k| OPTION_RECORDS[k].def) {
        Some(OptionDef::Bool { .. }) => 0,
        Some(OptionDef::Int { .. }) => 1,
        Some(OptionDef::Double { .. }) => 2,
        Some(OptionDef::Str { .. }) => 3,
        None => g.below(4) as i64,
    };
    let kind = if g.coin(85) { rec_kind } else { g.below(5) as i64 };
    if let Some(k) = index {
        let rname = OPTION_RECORDS[k].name;
        if RESTRICTED[..2].contains(&rname) && (kind == 0 || kind >= 3) {
            // only to false
            g8.op(|p| {
                p.i(6).s(rname.as_bytes()).i(0);
            });
            return;
        }
    }
    g8.op(|p| {
        let k = index.unwrap_or(0);
        if deprecated {
            p.i(64).i(kind.min(4));
        } else {
            p.i(6 + kind.min(4));
        }
        p.s(name.as_bytes());
        match kind {
            0 => {
                p.i(g.coin(50) as i64);
            }
            1 => {
                p.i(if index.is_some() { int_value_for(g, k) } else { 1 } as i64);
            }
            2 => {
                p.d(if index.is_some() { double_value_for(g, k) } else { 1.0 });
            }
            _ => {
                let v = if index.is_some() { text_value_for(g, k) } else { b"on".to_vec() };
                p.s(&v);
            }
        }
    });
}

/// Logging routes: output_flag, log_to_console, log_dev_level, a log file,
/// the log callback, openLogFile/closeLogFile.
fn gen_log_route(g8: &mut G8, g: &mut Gen) {
    match g.below(9) {
        0 => g8.op(|p| {
            p.i(6).s(b"output_flag").i(g.coin(70) as i64);
        }),
        1 => g8.op(|p| {
            p.i(6).s(b"log_to_console").i(g.coin(60) as i64);
        }),
        2 => g8.op(|p| {
            p.i(7).s(b"log_dev_level").i(pick(g, &[0, 0, 1, 2, 3]));
        }),
        3 => g8.op(|p| {
            p.i(9).s(b"log_file").s(pick(g, &[&b"@a.log"[..], b"@b.log", b""]));
        }),
        4 => g8.op(|p| {
            p.i(63).i(g.coin(70) as i64);
        }),
        5 => g8.op(|p| {
            p.i(61).s(pick(g, &[&b"@a.log"[..], b"@c.log", b""]));
        }),
        6 => g8.op(|p| {
            p.i(62);
        }),
        7 => g8.op(|p| {
            p.i(6).s(b"log_githash").i(g.coin(50) as i64);
        }),
        _ => g8.op(|p| {
            p.i(65).i(g.below(2) as i64);
        }),
    };
}

// ----- models

fn names(g: &mut Gen, prefix: &str, n: usize) -> Vec<Vec<u8>> {
    let style = g.below(8);
    (0..n)
        .map(|k| match style {
            0 => format!("{prefix}{}", k % 3).into_bytes(),
            1 => {
                if g.coin(20) {
                    Vec::new()
                } else {
                    format!("{prefix}{k}").into_bytes()
                }
            }
            2 => format!("{prefix} {k}").into_bytes(),
            3 => format!("{prefix}_long_name_number_{k}").into_bytes(),
            _ => format!("{prefix}{k}").into_bytes(),
        })
        .collect()
}

fn random_hessian(g: &mut Gen, dim: usize) -> HighsHessian {
    let mut h = HighsHessian::new();
    h.dim_ = dim as HighsInt;
    h.format_ = if g.coin(70) { HessianFormat::Triangular } else { HessianFormat::Square };
    h.start_ = vec![0];
    h.index_.clear();
    h.value_.clear();
    let style = g.below(6);
    for c in 0..dim {
        for r in 0..dim {
            let take = match style {
                0 => r == c,
                1 => r >= c && g.coin(40),
                2 => g.coin(30),
                _ => (r == c && g.coin(80)) || (r > c && g.coin(25)),
            };
            if take {
                h.index_.push(r as HighsInt);
                h.value_.push(match g.below(8) {
                    0 => 0.0,
                    1 => -1.0,
                    2 => 1e-12,
                    _ => (1 + g.below(5)) as f64,
                });
                if g.coin(4) {
                    h.index_.push(r as HighsInt);
                    h.value_.push(1.0);
                }
            }
        }
        h.start_.push(h.index_.len() as HighsInt);
    }
    if g.coin(5) && !h.index_.is_empty() {
        let k = g.below(h.index_.len() as u64) as usize;
        h.index_[k] = dim as HighsInt + 1;
    }
    h
}

/// A random model: an LP from the 8a generator with names, integrality, a
/// sense, an offset and possibly a Hessian; sometimes damaged.
fn random_model(g: &mut Gen) -> HighsModel {
    let mut lp = random_lp(g);
    if lp.num_col_ > 40 || lp.num_row_ > 40 {
        lp = random_lp(g);
    }
    let (nc, nr) = (lp.num_col_ as usize, lp.num_row_ as usize);
    if g.coin(85) {
        // mostly no values at or above large_matrix_value, and no bounds
        // that are infinite on the wrong side
        for v in lp.a_matrix_.value_.iter_mut() {
            if v.abs() >= 1e15 || v.abs() <= 1e-9 {
                *v = 1.5;
            }
        }
        for (lo, up) in lp.col_lower_.iter_mut().zip(lp.col_upper_.iter_mut()).chain(lp.row_lower_.iter_mut().zip(lp.row_upper_.iter_mut())) {
            if *up <= -1e20 {
                *up = 5.0;
            }
            if *lo >= 1e20 {
                *lo = -5.0;
            }
            if *lo > *up && g.coin(80) {
                std::mem::swap(lo, up);
            }
        }
    }
    if g.coin(40) {
        lp.col_names_ = names(g, "c", nc);
    }
    if g.coin(40) {
        lp.row_names_ = names(g, "r", nr);
    }
    if g.coin(30) {
        lp.integrality_ =
            (0..nc).map(|_| pick(g, &[HighsVarType::Continuous, HighsVarType::Integer, HighsVarType::SemiContinuous, HighsVarType::SemiInteger, HighsVarType::ImplicitInteger, HighsVarType::Integer])).collect();
    }
    if g.coin(30) {
        lp.sense_ = ObjSense::Maximize;
    }
    if g.coin(30) {
        lp.offset_ = value(g);
    }
    if g.coin(40) {
        lp.model_name_ = pick(g, &[&b"rand"[..], b"a model", b""]).to_vec();
    }
    let mut hessian = HighsHessian::new();
    if g.coin(25) && nc > 0 {
        let dim = if g.coin(85) { nc } else { pick(g, &[nc - 1, nc + 1, 0]) };
        hessian = random_hessian(g, dim);
    }
    if g.coin(10) {
        // Damage
        match g.below(10) {
            0 => {
                lp.col_cost_.pop();
            }
            1 => {
                lp.row_upper_.push(1.0);
            }
            2 => {
                if !lp.a_matrix_.index_.is_empty() {
                    let k = g.below(lp.a_matrix_.index_.len() as u64) as usize;
                    lp.a_matrix_.index_[k] = pick(g, &[-1, 1000]);
                }
            }
            3 => {
                if !lp.col_cost_.is_empty() {
                    let k = g.below(nc as u64) as usize;
                    lp.col_cost_[k] = pick(g, &[f64::NAN, f64::INFINITY, -f64::INFINITY]);
                }
            }
            4 => {
                if nc > 0 {
                    let k = g.below(nc as u64) as usize;
                    lp.col_lower_[k] = 5.0;
                    lp.col_upper_[k] = pick(g, &[1.0, 5.0 - 1e-10, f64::NAN]);
                }
            }
            5 => {
                if nr > 0 {
                    let k = g.below(nr as u64) as usize;
                    lp.row_lower_[k] = pick(g, &[f64::INFINITY, f64::NAN, 2.0]);
                    lp.row_upper_[k] = pick(g, &[-f64::INFINITY, 1.0]);
                }
            }
            6 => lp.a_matrix_.format_ = MatrixFormat::RowwisePartitioned,
            7 => {
                if lp.a_matrix_.start_.len() > 1 {
                    let k = 1 + g.below(lp.a_matrix_.start_.len() as u64 - 1) as usize;
                    lp.a_matrix_.start_[k] = -1;
                }
            }
            8 => {
                lp.integrality_ = vec![HighsVarType::Integer; nc + 1];
            }
            _ => {
                if !lp.a_matrix_.value_.is_empty() {
                    let k = g.below(lp.a_matrix_.value_.len() as u64) as usize;
                    lp.a_matrix_.value_[k] = pick(g, &[0.0, 1e-12, 1e20, f64::NAN, f64::INFINITY]);
                }
            }
        }
    }
    HighsModel { lp_: lp, hessian_: hessian }
}

/// A model through one of the passModel forms (ops 26 to 29).
fn gen_pass_model(g8: &mut G8, g: &mut Gen, model: &HighsModel) {
    let lp = &model.lp_;
    match g.below(10) {
        0..=3 => {
            g8.op(|p| {
                p.i(26);
                enc_model(p, model);
            });
        }
        4 | 5 => {
            g8.op(|p| {
                p.i(27);
                enc_lp(p, lp);
            });
        }
        _ => {
            let qp = model.hessian_.dim_ > 0 || g.coin(30);
            let nc = lp.num_col_;
            let nr = lp.num_row_;
            let m = &lp.a_matrix_;
            let nnz = m.start_.last().copied().unwrap_or(0).max(0);
            let colwise = m.format_ != MatrixFormat::Rowwise;
            let num_vec = if colwise { nc } else { nr };
            // the arrays: present unless a null pointer is wanted
            let null_one = if g.coin(10) { g.below(14) as i64 } else { -1 };
            let d = |k: i64, v: &Vec<f64>| if k == null_one { None } else { Some(v.clone()) };
            let start: Vec<HighsInt> = m.start_.iter().take(num_vec.max(0) as usize).copied().collect();
            let cost = d(0, &lp.col_cost_);
            let cl = d(1, &lp.col_lower_);
            let cu = d(2, &lp.col_upper_);
            let rl = d(3, &lp.row_lower_);
            let ru = d(4, &lp.row_upper_);
            let a_s = if null_one == 5 { None } else { Some(start) };
            let a_i = if null_one == 6 { None } else { Some(m.index_.clone()) };
            let a_v = d(7, &m.value_);
            let a_format = if g.coin(5) { pick(g, &[0, 3, -1, 7]) } else if colwise { 1 } else { 2 };
            let sense = pick(g, &[1, -1, 0, 2, lp.sense_ as i64]);
            let integrality: Option<Vec<HighsInt>> = if g.coin(40) {
                Some((0..nc).map(|_| if g.coin(10) { pick(g, &[5, -1, 7, 255, 256]) } else { g.below(5) as HighsInt }).collect())
            } else {
                None
            };
            let h = &model.hessian_;
            let q_nnz = if qp { h.start_.last().copied().unwrap_or(0).max(0) } else { 0 };
            let q_s = if null_one == 8 { None } else { Some(h.start_.iter().take(nc.max(0) as usize).copied().collect::<Vec<_>>()) };
            let q_i = if null_one == 9 { None } else { Some(h.index_.clone()) };
            let q_v = if null_one == 10 { None } else { Some(h.value_.clone()) };
            let q_format = if g.coin(5) { pick(g, &[0, 3, -2]) } else if h.format_ == HessianFormat::Triangular { 1 } else { 2 };
            let neg = if g.coin(4) { g.below(4) as i64 } else { -1 };
            // The arrays must hold what the counts say (the original reads
            // that many): the generator rejects shorter ones via the notes.
            g8.op(|p| {
                p.i(if qp { 28 } else { 29 });
                p.i(if neg == 0 { -1 } else { nc as i64 });
                p.i(if neg == 1 { -2 } else { nr as i64 });
                p.i(if neg == 2 { -1 } else { nnz as i64 });
                if qp {
                    p.i(if neg == 3 { -1 } else { q_nnz as i64 });
                }
                p.i(a_format);
                if qp {
                    p.i(q_format);
                }
                p.i(sense).d(lp.offset_);
                enc_arr_d(p, &cost);
                enc_arr_d(p, &cl);
                enc_arr_d(p, &cu);
                enc_arr_d(p, &rl);
                enc_arr_d(p, &ru);
                enc_arr_i(p, &a_s);
                enc_arr_i(p, &a_i);
                enc_arr_d(p, &a_v);
                if qp {
                    enc_arr_i(p, &q_s);
                    enc_arr_i(p, &q_i);
                    enc_arr_d(p, &q_v);
                }
                enc_arr_i(p, &integrality);
            });
        }
    }
}

/// A Hessian for the incumbent model (ops 30 to 33).
fn gen_hessian_op(g8: &mut G8, g: &mut Gen) {
    let nc = g8.nc().max(0) as usize;
    match g.below(8) {
        0..=2 => {
            let dim = if g.coin(80) { nc } else { pick(g, &[nc + 1, nc.saturating_sub(1), 0]) };
            let h = random_hessian(g, dim);
            g8.op(|p| {
                p.i(30);
                enc_hessian(p, &h);
            });
        }
        3..=5 => {
            let dim = if g.coin(80) { nc } else { pick(g, &[nc + 1, nc.saturating_sub(1), 0]) };
            let h = random_hessian(g, dim);
            let num_nz = if g.coin(10) { pick(g, &[-1, 0]) } else { h.index_.len() as HighsInt };
            let format = if g.coin(10) { pick(g, &[0, 3, 9]) } else if h.format_ == HessianFormat::Triangular { 1 } else { 2 };
            let null_one = if g.coin(10) { g.below(3) as i64 } else { -1 };
            let dim_arg = if g.coin(5) { -1 } else { dim as HighsInt };
            let start: Vec<HighsInt> = h.start_.iter().take(dim).copied().collect();
            g8.op(|p| {
                p.i(31).i(dim_arg as i64).i(num_nz as i64).i(format as i64);
                enc_arr_i(p, &(null_one != 0).then_some(start));
                enc_arr_i(p, &(null_one != 1).then(|| h.index_.clone()));
                enc_arr_d(p, &(null_one != 2).then(|| h.value_.clone()));
            });
        }
        6 => {
            let dim = if g.coin(80) { nc as HighsInt } else { pick(g, &[0, -1, nc as HighsInt + 1]) };
            let kind = g.below(3) as i64;
            let qd = nc.max(1);
            let mut q: Vec<f64> = (0..qd * qd).map(|k| if k % (qd + 1) == 0 { 2.0 } else if g.coin(20) { 0.5 } else { 0.0 }).collect();
            if g.coin(80) {
                // symmetric
                for r in 0..qd {
                    for c in 0..r {
                        q[c * qd + r] = q[r * qd + c];
                    }
                }
            }
            if g8.op(|p| {
                p.i(32).i(dim as i64).i(kind).i(qd as i64).vd(&q);
            }) && g.coin(60)
            {
                g8.op(|p| {
                    p.i(33).i(g.coin(50) as i64);
                });
            }
        }
        _ => {
            g8.op(|p| {
                p.i(33).i(g.coin(50) as i64);
            });
        }
    };
}

/// Linear objectives (ops 34 to 36).
fn gen_objectives(g8: &mut G8, g: &mut Gen) {
    let nc = g8.nc().max(0) as usize;
    let obj = |g: &mut Gen| HighsLinearObjective {
        weight: value(g),
        offset: value(g),
        coefficients: (0..if g.coin(85) { nc } else { nc + 1 }).map(|_| value(g)).collect(),
        abs_tolerance: pick(g, &[-1.0, 0.0, 1e-6]),
        rel_tolerance: pick(g, &[-1.0, 0.1]),
        priority: g.below(3) as HighsInt,
    };
    match g.below(4) {
        0 => {
            let count = g.below(4) as usize;
            let v: Vec<HighsLinearObjective> = (0..count).map(|_| obj(g)).collect();
            let num = if g.coin(10) { -1 } else { count as HighsInt };
            let present = !(count > 0 && g.coin(10));
            g8.op(|p| {
                p.i(34).i(num as i64).i(present as i64).i(v.len() as i64);
                for lo in &v {
                    enc_objective(p, lo);
                }
            });
        }
        1 | 2 => {
            let lo = obj(g);
            let i_obj = pick(g, &[-1, 0, 3]);
            g8.op(|p| {
                p.i(35);
                enc_objective(p, &lo);
                p.i(i_obj);
            });
        }
        _ => {
            g8.op(|p| {
                p.i(36);
            });
        }
    };
}

fn gen_name(g: &mut Gen, prefix: &str) -> Vec<u8> {
    match g.below(8) {
        0 => Vec::new(),
        1 => format!("{prefix} sp").into_bytes(),
        2 => format!("{prefix}0").into_bytes(),
        _ => format!("{prefix}{}", g.below(6)).into_bytes(),
    }
}

fn gen_names_ops(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc() as i64, g8.nr() as i64);
    match g.below(9) {
        0 | 1 => {
            let col = if g.coin(85) && nc > 0 { g.below(nc as u64) as i64 } else { pick(g, &[-1, nc]) };
            let name = gen_name(g, "c");
            g8.op(|p| {
                p.i(37).i(col).s(&name);
            });
        }
        2 | 3 => {
            let row = if g.coin(85) && nr > 0 { g.below(nr as u64) as i64 } else { pick(g, &[-1, nr]) };
            let name = gen_name(g, "r");
            g8.op(|p| {
                p.i(38).i(row).s(&name);
            });
        }
        4 => {
            let name = gen_name(g, "m");
            g8.op(|p| {
                p.i(39).s(&name);
            });
        }
        5 => {
            let i = if g.coin(85) && nc > 0 { g.below(nc as u64) as i64 } else { pick(g, &[-1, nc]) };
            let op = if g.coin(50) { 52 } else { 56 };
            g8.op(|p| {
                p.i(op).i(i);
            });
        }
        6 => {
            let i = if g.coin(85) && nr > 0 { g.below(nr as u64) as i64 } else { pick(g, &[-1, nr]) };
            g8.op(|p| {
                p.i(53).i(i);
            });
        }
        7 => {
            let name = gen_name(g, "c");
            g8.op(|p| {
                p.i(54).s(&name);
            });
        }
        _ => {
            let name = gen_name(g, "r");
            g8.op(|p| {
                p.i(55).s(&name);
            });
        }
    };
}

// ----- bases and solutions

fn random_basis(g: &mut Gen, nc: usize, nr: usize) -> HighsBasis {
    let mut b = HighsBasis::default();
    let (nc2, nr2) = if g.coin(10) { (nc + pick(g, &[0, 1]), nr + pick(g, &[0, 1, 2])) } else { (nc, nr) };
    let (nc2, nr2) = if g.coin(5) { (nc2.saturating_sub(1), nr2) } else { (nc2, nr2) };
    let consistent = g.coin(70);
    let mut st: Vec<HighsBasisStatus> = (0..nc2 + nr2)
        .map(|_| pick(g, &[HighsBasisStatus::Lower, HighsBasisStatus::Upper, HighsBasisStatus::Zero, HighsBasisStatus::Nonbasic, HighsBasisStatus::Lower]))
        .collect();
    let num_basic = if consistent { nr2 } else { g.below((nc2 + nr2 + 1) as u64) as usize };
    let mut slots: Vec<usize> = (0..nc2 + nr2).collect();
    for k in 0..num_basic.min(slots.len()) {
        let j = k + g.below((slots.len() - k) as u64) as usize;
        slots.swap(k, j);
        st[slots[k]] = HighsBasisStatus::Basic;
    }
    b.col_status = st[..nc2].to_vec();
    b.row_status = st[nc2..].to_vec();
    b.valid = g.coin(50);
    b.alien = g.coin(40);
    b.useful = g.coin(50);
    b.was_alien = g.coin(30);
    b.debug_id = g.below(4) as HighsInt - 1;
    b.debug_update_count = g.below(3) as HighsInt - 1;
    b.debug_origin_name = pick(g, &[&b"None"[..], b"test", b""]).to_vec();
    b
}

fn random_solution(g: &mut Gen, h: &Highs) -> HighsSolution {
    let lp = h.get_lp();
    let (nc, nr) = (lp.num_col_ as usize, lp.num_row_ as usize);
    let pv = |g: &mut Gen, lo: f64, up: f64| match g.below(6) {
        0 if lo.is_finite() => lo,
        1 if up.is_finite() => up,
        2 => value(g),
        3 if lo.is_finite() => lo - 1e-7 * pick(g, &[0.5, 2.0, 1e3]),
        _ => {
            if lo.is_finite() && up.is_finite() {
                (lo + up) / 2.0
            } else if lo.is_finite() {
                lo + 1.0
            } else if up.is_finite() {
                up - 1.0
            } else {
                0.0
            }
        }
    };
    let ncv = if g.coin(10) { pick(g, &[nc + 1, nc.saturating_sub(1), 0]) } else { nc };
    let nrd = if g.coin(10) { pick(g, &[nr + 1, nr.saturating_sub(1), 0]) } else { nr };
    let col_value: Vec<f64> = (0..ncv)
        .map(|k| {
            let (lo, up) = if k < nc { (lp.col_lower_[k], lp.col_upper_[k]) } else { (0.0, 1.0) };
            if g.coin(3) {
                K_HIGHS_UNDEFINED
            } else {
                pv(g, lo, up)
            }
        })
        .collect();
    HighsSolution {
        value_valid: g.coin(50),
        dual_valid: g.coin(50),
        col_value: if g.coin(85) { col_value } else { Vec::new() },
        col_dual: (0..if g.coin(80) { nc } else { 0 }).map(|_| value(g)).collect(),
        row_value: (0..if g.coin(50) { nr } else { 0 }).map(|_| value(g)).collect(),
        row_dual: (0..if g.coin(70) { nrd } else { 0 }).map(|_| pick(g, &[0.0, -0.0, 1.0, -2.5, 1e-9])).collect(),
    }
}

fn gen_solution_basis(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    match g.below(7) {
        0 | 1 => {
            let s = random_solution(g, g8.h());
            g8.op(|p| {
                p.i(47);
                enc_solution(p, &s);
            });
        }
        2 => {
            let num = if g.coin(10) { -1 } else { g.below(nc as u64 + 2) as HighsInt };
            let index: Option<Vec<HighsInt>> = if g.coin(70) {
                Some((0..num.max(0)).map(|_| if g.coin(5) { pick(g, &[-1, nc as HighsInt]) } else { g.below(nc.max(1) as u64) as HighsInt }).collect())
            } else {
                None
            };
            let value_len = if index.is_some() { num.max(0) as usize } else { nc };
            let value: Option<Vec<f64>> = if g.coin(92) { Some((0..value_len).map(|_| value(g)).collect()) } else { None };
            g8.op(|p| {
                p.i(48).i(num as i64);
                enc_arr_i(p, &index);
                enc_arr_d(p, &value);
            });
        }
        3 | 4 => {
            let b = random_basis(g, nc, nr);
            let origin = pick(g, &[&b""[..], b"gen"]);
            g8.op(|p| {
                p.i(49);
                enc_basis(p, &b);
                p.s(origin);
            });
        }
        5 => {
            g8.op(|p| {
                p.i(50);
            });
        }
        _ => {
            g8.op(|p| {
                p.i(59);
            });
        }
    };
}

// ----- files

/// One of the program's model file names.
fn model_file(g: &mut Gen) -> &'static str {
    if g.coin(80) {
        pick(g, &["m.mps", "m.lp", "n.mps", "n.lp"])
    } else {
        pick(g, &["m", "m.xyz", "M.MPS", "sub/m.mps", "m.mps.gz", ".mps", "m.LP"])
    }
}

/// Whether reading `rel` with the shadow's options keeps the MPS readers
/// in their domain: the free-format reader without a hand-over, or the
/// fixed-format reader on a file Highs wrote that is in its domain (H21,
/// H23). `rel` is a name in the program's directory or an absolute path.
fn mps_read_ok(g8: &G8, rel: &str) -> bool {
    if !rel.to_ascii_lowercase().ends_with(".mps") {
        return true;
    }
    // An instance (absolute path) or a file of the program's directory
    let path = if rel.starts_with('/') { rel.to_string() } else { format!("{}/{rel}", g8.gen_dir) };
    let Ok(bytes) = std::fs::read(&path) else { return true };
    let free = g8.h().get_options().mps_parser_type_free;
    let handed_over = free && {
        let quiet = HighsOptions::new();
        quiet.output_flag.set(false);
        let mut reader = highs_rust::io::hmps_ff::HMpsFF::new(&quiet.log_options);
        let mut model = HighsModel::new();
        reader.load_problem(path.as_bytes(), &mut model) == highs_rust::io::hmps_ff::FreeFormatParserReturnCode::FixedFormat
    };
    let fixed_used = !free || handed_over;
    // Not the instances: some name rows that no ROWS section defines, and
    // the original prints such a line through a garbage pointer (H23).
    let trusted = g8.model_files.contains(rel);
    !fixed_used || (trusted && fixed_in_domain(&bytes))
}

/// The H21 domain of the fixed-format MPS reader (copied from phase4.rs).
fn fixed_in_domain(bytes: &[u8]) -> bool {
    if bytes.iter().any(|&b| b == 0 || b >= 0x7f) {
        return false;
    }
    let is_space = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let mut pos = 0usize;
    loop {
        let start = pos;
        while pos < bytes.len() && pos - start < 127 && bytes[pos] != b'\n' {
            pos += 1;
        }
        let chunk = &bytes[start..pos];
        if chunk.is_empty() {
            if pos >= bytes.len() {
                return true;
            }
            pos += 1;
            continue;
        }
        if chunk.len() < 127 && pos < bytes.len() && bytes[pos] == b'\n' {
            pos += 1;
        }
        let mut t = chunk.len();
        while t > 0 && is_space(chunk[t - 1]) {
            t -= 1;
        }
        if t <= 1 || chunk[0] == b'*' || chunk[0] != b' ' {
            if pos >= bytes.len() {
                return true;
            }
            continue;
        }
        let len = t.max(25);
        let mut line = chunk[..t].to_vec();
        if line.len() < 24 {
            line.resize(24, b' ');
        }
        if line.len() == 24 {
            line.push(b'0');
        }
        if &line[14..21] == b"'MARKER" {
            let c = line[22] as usize;
            if c >= len || !line[c..len].contains(&b'\'') {
                return false;
            }
        } else if len > 39 && len < 49 {
            return false;
        }
        if pos >= bytes.len() {
            return true;
        }
    }
}

/// Damages a text file: a line removed, duplicated, a token replaced, a
/// trailing space, CRLF endings, truncation.
fn damage(g: &mut Gen, bytes: &[u8]) -> Vec<u8> {
    let mut lines: Vec<Vec<u8>> = bytes.split(|&c| c == b'\n').map(|l| l.to_vec()).collect();
    if lines.is_empty() {
        return bytes.to_vec();
    }
    let k = g.below(lines.len() as u64) as usize;
    match g.below(8) {
        0 => {
            lines.remove(k);
        }
        1 => {
            let l = lines[k].clone();
            lines.insert(k, l);
        }
        2 => {
            let mut toks: Vec<Vec<u8>> = lines[k].split(|&c| c == b' ').map(|t| t.to_vec()).collect();
            let j = g.below(toks.len() as u64) as usize;
            toks[j] = pick(g, &[&b"x"[..], b"-1", b"7", b"1e400", b"", b"None", b"Valid", b"#"]).to_vec();
            lines[k] = toks.join(&b' ');
        }
        3 => lines[k].push(b' '),
        4 => {
            for l in lines.iter_mut() {
                l.push(b'\r');
            }
        }
        5 => {
            let cut = g.below(bytes.len() as u64 + 1) as usize;
            return bytes[..cut].to_vec();
        }
        6 => lines[k] = pick(g, &[&b"HiGHS v1"[..], b"Model status", b"# Columns 2", b"# Rows -1", b"T", b"Objective 1"]).to_vec(),
        _ => lines.truncate(k),
    }
    lines.join(&b'\n')
}

fn gen_files(g8: &mut G8, g: &mut Gen) {
    match g.below(16) {
        0 | 1 => {
            // writeModel / writePresolvedModel
            let rel = model_file(g);
            let op = if g.coin(85) { 43 } else { 44 };
            let f = if g.coin(10) { String::new() } else { format!("@{rel}") };
            if g8.op(|p| {
                p.i(op).s(f.as_bytes());
            }) {
                if op == 43 && !f.is_empty() {
                    g8.model_files.insert(rel.to_string());
                }
            }
        }
        2 | 3 => {
            let existing: Vec<String> = g8.model_files.iter().cloned().collect();
            let rel: String = if !existing.is_empty() && g.coin(70) {
                existing[g.below(existing.len() as u64) as usize].clone()
            } else {
                model_file(g).to_string()
            };
            let rel = rel.as_str();
            if !mps_read_ok(g8, rel) {
                reject("readModel (40): H21/H23 fixed-format reader outside its domain".to_string());
                return;
            }
            g8.op(|p| {
                p.i(40).s(format!("@{rel}").as_bytes());
            });
        }
        4 => {
            // writeLocalModel of a copy of the incumbent, with changes
            let mut m = g8.h().get_model().clone();
            if g.coin(50) {
                m.lp_.col_names_.clear();
            }
            if g.coin(20) {
                m.lp_.col_names_ = names(g, "c", m.lp_.num_col_.max(0) as usize);
            }
            let rel = model_file(g);
            let f = if g.coin(15) { String::new() } else { format!("@{rel}") };
            if g8.op(|p| {
                p.i(45);
                enc_model(p, &m);
                p.s(f.as_bytes());
            }) && !f.is_empty()
            {
                g8.model_files.insert(rel.to_string());
            }
        }
        5 => {
            g8.op(|p| {
                p.i(46).s(pick(g, &[&b"@b.bas"[..], b"", b"@sub/b.bas", b"@b.lp"]));
            });
        }
        6 => {
            if g8.file("b.bas").is_none() && g.coin(70) {
                g8.op(|p| {
                    p.i(46).s(b"@b.bas");
                });
            }
            if g.coin(30) {
                if let Some(bytes) = g8.file("b.bas") {
                    let d = damage(g, &bytes);
                    g8.op(|p| {
                        p.i(69).s(b"@b.bas").s(&d);
                    });
                }
            }
            g8.op(|p| {
                p.i(42).s(pick(g, &[&b"@b.bas"[..], b"@b.bas", b"@b.bas", b"@none.bas", b"@"]));
            });
        }
        7 | 8 => {
            let style = pick(g, &[-1, 0, 0, 1, 2, 3, 4, 5, 6]);
            let f: &[u8] = pick(g, &[&b"@s.sol"[..], b"", b"@s.md", b"@sub/s.sol"]);
            g8.op(|p| {
                p.i(57).s(f).i(style);
            });
        }
        9 => {
            if g8.file("s.sol").is_none() && g.coin(70) {
                if g.coin(70) {
                    // a primal solution that writeSolution writes: set
                    // and assessed
                    let mut sol = random_solution(g, g8.h());
                    sol.col_value.resize(g8.nc().max(0) as usize, 0.0);
                    g8.op(|p| {
                        p.i(47);
                        enc_solution(p, &sol);
                    });
                    g8.op(|p| {
                        p.i(59);
                    });
                }
                g8.op(|p| {
                    p.i(57).s(b"@s.sol").i(pick(g, &[0, 0, 4, 1, 5]));
                });
            }
            if g.coin(30) {
                if let Some(bytes) = g8.file("s.sol") {
                    let d = damage(g, &bytes);
                    g8.op(|p| {
                        p.i(69).s(b"@s.sol").s(&d);
                    });
                }
            }
            let style = pick(g, &[0, 0, 0, 4, 4, 5, 5, 1, -1]);
            g8.op(|p| {
                p.i(58).s(pick(g, &[&b"@s.sol"[..], b"@s.sol", b"@s.sol", b"@none.sol"])).i(style);
            });
        }
        10 => {
            let f: &[u8] = pick(g, &[&b"@o.set"[..], b"", b"@o.md", b"@sub/o.set"]);
            let dev = g.coin(50);
            if g.coin(85) {
                g8.op(|p| {
                    p.i(14).s(f).i(dev as i64);
                });
            } else {
                g8.op(|p| {
                    p.i(66).i(1).s(f).i(dev as i64);
                });
            }
        }
        11 => {
            if g.coin(40) {
                // An options file written here
                let mut text = Vec::new();
                for _ in 0..1 + g.below(4) {
                    let k = g.below(NUM_OPTIONS as u64) as usize;
                    let name = OPTION_RECORDS[k].name;
                    if RESTRICTED.contains(&name) {
                        continue;
                    }
                    match g.below(10) {
                        0 => text.extend_from_slice(b"# a comment\n"),
                        1 => text.extend_from_slice(b"\n   \n"),
                        2 => text.extend_from_slice(format!("{name} =\n").as_bytes()),
                        3 => text.extend_from_slice(format!("{name}\n").as_bytes()),
                        4 => text.extend_from_slice(b"no_such_option = 1\n"),
                        _ => {
                            text.extend_from_slice(format!("{} = ", if g.coin(20) { format!("'{name}'") } else { name.to_string() }).as_bytes());
                            text.extend_from_slice(&text_value_for(g, k));
                            text.push(b'\n');
                        }
                    }
                }
                if g.coin(20) && text.last() == Some(&b'\n') {
                    text.pop();
                }
                g8.op(|p| {
                    p.i(69).s(b"@r.set").s(&text);
                });
            } else if g.coin(30) {
                if let Some(bytes) = g8.file("o.set") {
                    let d = damage(g, &bytes);
                    g8.op(|p| {
                        p.i(69).s(b"@o.set").s(&d);
                    });
                }
            }
            let f: &[u8] = pick(g, &[&b"@r.set"[..], b"@o.set", b"", b"@none.set", b"@"]);
            let op_deprecated = g.coin(10);
            g8.op(|p| {
                if op_deprecated {
                    p.i(64).i(5).s(f);
                } else {
                    p.i(11).s(f);
                }
            });
        }
        12 => {
            let f: &[u8] = pick(g, &[&b"@i.txt"[..], b"", b"@i.md", b"@sub/i"]);
            let op = pick(g, &[23, 25, 25]);
            if g.coin(15) {
                g8.op(|p| {
                    p.i(66).i(0).s(f).i(0);
                });
            } else {
                g8.op(|p| {
                    p.i(op).s(f);
                });
            }
        }
        13 => {
            let a: &[u8] = pick(g, &[&b"@pic"[..], b"", b"@sub/pic"]);
            let b: &[u8] = pick(g, &[&b"@qpic"[..], b""]);
            g8.op(|p| {
                p.i(41).s(a).s(b);
            });
        }
        14 => {
            // a raw file for the readers
            let rel = pick(g, &["m.mps", "m.lp", "n.lp"]);
            let content: Vec<u8> = match g.below(4) {
                0 => b"NAME t\nROWS\n N obj\n L r0\nCOLUMNS\n x obj 1 r0 2\nRHS\n rhs r0 4\nBOUNDS\n UP bnd x 3\nENDATA\n".to_vec(),
                1 => b"max\n obj: x + 2 y\nst\n c0: x + y <= 4\nbounds\n x <= 3\ngeneral\n y\nend\n".to_vec(),
                2 => b"garbage\n".to_vec(),
                _ => match g8.file(rel) {
                    Some(b) => damage(g, &b),
                    None => Vec::new(),
                },
            };
            if g8.op(|p| {
                p.i(69).s(format!("@{rel}").as_bytes()).s(&content);
            }) {
                g8.model_files.remove(rel);
            }
        }
        _ => {
            let f: &[u8] = pick(g, &[&b"@d.log"[..], b"@a.log"]);
            g8.op(|p| {
                p.i(69).s(f).s(b"text\n");
            });
        }
    }
}

// ----- the rest

fn gen_option_queries(g8: &mut G8, g: &mut Gen) {
    match g.below(12) {
        0 => {
            let index = if g.coin(85) { g.below(NUM_OPTIONS as u64) as i64 } else { pick(g, &[-1, NUM_OPTIONS as i64, 1 << 20]) };
            g8.op(|p| {
                p.i(15).i(index).i(g.coin(90) as i64);
            });
        }
        1 => {
            let name = opt_name(g);
            g8.op(|p| {
                p.i(16).s(name.as_bytes()).i(g.coin(90) as i64);
            });
        }
        2..=5 => {
            let name = opt_name(g);
            let op = 17 + g.below(4) as i64;
            g8.op(|p| {
                p.i(op).s(name.as_bytes()).i(g.below(16) as i64);
            });
        }
        6 => {
            let name = opt_name(g);
            g8.op(|p| {
                p.i(21).i(g.below(4) as i64).s(name.as_bytes());
            });
        }
        7 => {
            let name = opt_name(g);
            let kind = 7 + g.below(5) as i64;
            g8.op(|p| {
                p.i(64).i(kind).s(name.as_bytes());
            });
        }
        8 => {
            g8.op(|p| {
                p.i(pick(g, &[13, 13, 1]));
            });
        }
        9 | 10 => {
            // passOptions with record values set directly (some illegal)
            let mode = g.below(2) as i64;
            let k = g.below(4) as usize;
            let mut sets: Vec<(usize, Prog)> = Vec::new();
            for _ in 0..k {
                let index = g.below(NUM_OPTIONS as u64) as usize;
                let name = OPTION_RECORDS[index].name;
                let mut v = Prog::default();
                match OPTION_RECORDS[index].def {
                    OptionDef::Bool { .. } => {
                        v.i(if RESTRICTED.contains(&name) { 0 } else { g.coin(50) as i64 });
                    }
                    OptionDef::Int { .. } => {
                        v.i(int_value_for(g, index) as i64);
                    }
                    OptionDef::Double { .. } => {
                        v.d(double_value_for(g, index));
                    }
                    OptionDef::Str { .. } => {
                        if name == "log_file" {
                            continue;
                        }
                        v.s(&string_value_for(g, index));
                    }
                }
                sets.push((index, v));
            }
            let deprecated = g.coin(10);
            g8.op(|p| {
                if deprecated {
                    p.i(64).i(6);
                } else {
                    p.i(12);
                }
                p.i(mode).i(sets.len() as i64);
                for (index, v) in &sets {
                    p.i(*index as i64);
                    p.ia.extend_from_slice(&v.ia);
                    p.da.extend_from_slice(&v.da);
                    p.sa.extend_from_slice(&v.sa);
                }
            });
        }
        _ => {
            g8.op(|p| {
                p.i(64).i(12);
            });
        }
    };
}

const INFO_NAMES_EXTRA: [&str; 4] = ["no_such_info", "", "Simplex_iteration_count", "objective_function_value "];

fn gen_info_queries(g8: &mut G8, g: &mut Gen) {
    let info = g.coin(70);
    let name: String = if g.coin(10) {
        pick(g, &INFO_NAMES_EXTRA).to_string()
    } else if info {
        INFO_RECORDS[g.below(INFO_RECORDS.len() as u64) as usize].name.to_string()
    } else {
        RUN_DATA_RECORDS[g.below(RUN_DATA_RECORDS.len() as u64) as usize].name.to_string()
    };
    let kinds: &[i64] = if cfg!(feature = "highsint64") { &[0, 2, 3] } else { &[0, 1, 2, 3] };
    let kind = pick(g, kinds);
    if info && g.coin(10) {
        g8.op(|p| {
            p.i(64).i(pick(g, &[13, 14])).s(name.as_bytes());
        });
        return;
    }
    g8.op(|p| {
        p.i(if info { 24 } else { 22 }).i(kind).s(name.as_bytes());
    });
}

fn gen_misc(g8: &mut G8, g: &mut Gen) {
    match g.below(12) {
        0 => {
            g8.op(|p| {
                p.i(pick(g, &[1, 2, 3, 4, 5]));
            });
        }
        1 => {
            g8.op(|p| {
                p.i(51).i(g.below(15) as i64);
            });
        }
        2 => {
            let kind = g.below(7) as i64;
            let v = match kind {
                0 => g.range_i64(-1, 1),
                1 => g.range_i64(-1, 11),
                2 => g.range_i64(0, 19),
                3 => g.range_i64(-2, 4),
                4 => g.range_i64(0, 4),
                5 => g.range_i64(-1, 2),
                _ => g.range_i64(-2, 26),
            };
            g8.op(|p| {
                p.i(60).i(kind).i(v);
            });
        }
        3 => {
            g8.op(|p| {
                p.i(67).i(g.below(4) as i64);
            });
        }
        4 => {
            g8.op(|p| {
                p.i(68);
            });
        }
        5 => {
            let kind = g.below(2) as i64;
            g8.op(|p| {
                p.i(70).i(kind);
                if kind == 0 {
                    p.s(b"my clock");
                }
            });
        }
        6 | 7 => {
            let kind = g.below(5) as i64;
            g8.op(|p| {
                p.i(71).i(kind);
                if kind == 1 {
                    p.i(1 + g.below(2) as i64);
                }
            });
        }
        8 => {
            g8.op(|p| {
                p.i(0);
            });
        }
        _ => gen_info_queries(g8, g),
    }
}

/// A model to work on: a random one through a passModel form, or a small
/// instance read from its file.
fn gen_model_load(g8: &mut G8, g: &mut Gen) {
    let small = small_instances();
    if g.coin(25) && !small.is_empty() {
        let path = small[g.below(small.len() as u64) as usize].clone();
        if mps_read_ok(g8, &path) {
            g8.op(|p| {
                p.i(40).s(path.as_bytes());
            });
        }
    } else {
        let m = random_model(g);
        gen_pass_model(g8, g, &m);
    }
}

/// One random operation.
fn gen_step(g8: &mut G8, g: &mut Gen, instance: Option<&str>) {
    if instance.is_none() && g8.nc() == 0 && g8.nr() == 0 && g.coin(40) {
        gen_model_load(g8, g);
        return;
    }
    match g.below(100) {
        0..=7 => gen_set_option(g8, g),
        8..=11 => gen_log_route(g8, g),
        12..=17 => gen_option_queries(g8, g),
        18..=21 => gen_info_queries(g8, g),
        22..=31 => {
            let small = small_instances();
            if let (Some(path), true) = (instance, g.coin(30)) {
                g8.op(|p| {
                    p.i(40).s(path.as_bytes());
                });
            } else if g.coin(12) && !small.is_empty() {
                let path = small[g.below(small.len() as u64) as usize].clone();
                if mps_read_ok(g8, &path) {
                    g8.op(|p| {
                        p.i(40).s(path.as_bytes());
                    });
                }
            } else {
                let m = random_model(g);
                gen_pass_model(g8, g, &m);
            }
        }
        32..=36 => gen_hessian_op(g8, g),
        37..=40 => gen_objectives(g8, g),
        41..=50 => gen_names_ops(g8, g),
        51..=64 => gen_solution_basis(g8, g),
        65..=86 => gen_files(g8, g),
        _ => gen_misc(g8, g),
    }
}

pub(super) fn report_gen(t: &Tally, what: &str) {
    t.report(what);
    report_volume();
    OPS.with(|c| {
        let c = c.borrow();
        let used: Vec<String> = c.iter().enumerate().filter(|(_, &v)| v > 0).map(|(k, v)| format!("{}:{v}", OP_NAMES[k])).collect();
        let unused: Vec<&str> = c.iter().enumerate().filter(|(_, &v)| v == 0).map(|(k, _)| OP_NAMES[k]).collect();
        eprintln!("    operations: {}", used.join(", "));
        if !unused.is_empty() {
            eprintln!("    operations not generated: {}", unused.join(", "));
        }
    });
    REJECTIONS.with(|c| {
        let c = c.borrow();
        if !c.is_empty() {
            eprintln!("    rejected: {c:?}");
        }
    });
    STATUSES.with(|c| {
        let c = c.borrow();
        let mut by: BTreeMap<i64, Vec<String>> = BTreeMap::new();
        for (&(op, s), &v) in c.iter() {
            by.entry(op).or_default().push(format!("{}={v}", match s {
                -1 => "E",
                0 => "O",
                1 => "W",
                _ => "-",
            }));
        }
        let text: Vec<String> = by.iter().map(|(op, v)| format!("{}[{}]", OP_NAMES[*op as usize], v.join(" "))).collect();
        eprintln!("    statuses: {}", text.join(", "));
    });
}

/// The files of `check/instances` (absolute paths) with their sizes.
fn instance_files() -> Vec<(String, u64)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances").canonicalize().unwrap();
    let mut v: Vec<(String, u64)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (e.path().to_str().unwrap().to_string(), e.metadata().unwrap().len())
        })
        .collect();
    v.sort();
    v
}

/// The instance models of at most 20 kB.
fn small_instances() -> Vec<String> {
    thread_local! {
        static SMALL: Vec<String> = instance_files().into_iter().filter(|(_, n)| *n <= 20_000).map(|(p, _)| p).collect();
    }
    SMALL.with(|v| v.clone())
}

/// Random programs.
#[test]
fn highs_object_programs_match() {
    ensure_header();
    let mut g = Gen::new(0x8b8b_0001);
    let mut t = Tally::default();
    for case in 0..n(150) {
        let mut g8 = G8::new();
        let len = 5 + g.below(40);
        for _ in 0..len {
            gen_step(&mut g8, &mut g, None);
        }
        let (p, dir) = g8.finish();
        check_prog_in("highs object programs", case, &p, dir);
        t.cases += 1;
    }
    report_gen(&t, "Highs object programs");
}


/// Encodes the raw passModel forms (ops 28 and 29) for a model that passed:
/// column-wise, all arrays present.
fn gen_raw_pass(g8: &mut G8, model: &HighsModel, qp: bool, with_integrality: bool) -> bool {
    let lp = &model.lp_;
    let m = &lp.a_matrix_;
    let nc = lp.num_col_.max(0) as usize;
    let nnz = m.start_.get(nc).copied().unwrap_or(0);
    let h = &model.hessian_;
    let q_nnz = if qp && h.dim_ > 0 { h.start_[h.dim_ as usize] } else { 0 };
    let integrality: Option<Vec<HighsInt>> =
        if with_integrality && !lp.integrality_.is_empty() { Some(lp.integrality_.iter().map(|&t| t as u8 as HighsInt).collect()) } else { None };
    g8.op(|p| {
        p.i(if qp { 28 } else { 29 });
        p.i(lp.num_col_ as i64).i(lp.num_row_ as i64).i(nnz as i64);
        if qp {
            p.i(q_nnz as i64);
        }
        p.i(1);
        if qp {
            p.i(1);
        }
        p.i(lp.sense_ as i64).d(lp.offset_);
        enc_arr_d(p, &Some(lp.col_cost_.clone()));
        enc_arr_d(p, &Some(lp.col_lower_.clone()));
        enc_arr_d(p, &Some(lp.col_upper_.clone()));
        enc_arr_d(p, &Some(lp.row_lower_.clone()));
        enc_arr_d(p, &Some(lp.row_upper_.clone()));
        enc_arr_i(p, &Some(m.start_.iter().take(nc).copied().collect()));
        enc_arr_i(p, &Some(m.index_.iter().take(nnz.max(0) as usize).copied().collect()));
        enc_arr_d(p, &Some(m.value_.iter().take(nnz.max(0) as usize).copied().collect()));
        if qp {
            enc_arr_i(p, &Some(h.start_.iter().take(nc).copied().collect()));
            enc_arr_i(p, &Some(h.index_.clone()));
            enc_arr_d(p, &Some(h.value_.clone()));
        }
        enc_arr_i(p, &integrality);
    })
}

/// A program on one instance: read, report, write in every format, read
/// back, pass again through every passModel form, names, options, info,
/// solutions and bases, then random operations.
fn instance_program(g: &mut Gen, path: &str, size: u64) -> (Prog, String) {
    let mut g8 = G8::new();
    let big = size > 300_000;
    // Logging
    match g.below(5) {
        0 => {
            g8.op(|p| {
                p.i(7).s(b"log_dev_level").i(pick(g, &[1, 2, 3]));
            });
        }
        1 => {
            g8.op(|p| {
                p.i(63).i(1);
            });
            g8.op(|p| {
                p.i(6).s(b"log_to_console").i(0);
            });
        }
        2 => {
            g8.op(|p| {
                p.i(9).s(b"log_file").s(b"@i.log");
            });
        }
        _ => {}
    }
    let fixed_first = g.coin(25);
    if fixed_first {
        g8.op(|p| {
            p.i(6).s(b"mps_parser_type_free").i(0);
        });
    }
    if mps_read_ok(&g8, path) {
        g8.op(|p| {
            p.i(40).s(path.as_bytes());
        });
    } else {
        reject("readModel (40): H21/H23 fixed-format reader outside its domain".to_string());
    }
    if fixed_first {
        g8.op(|p| {
            p.i(6).s(b"mps_parser_type_free").i(1);
        });
    }
    let model = g8.h().get_model().clone();
    if model.lp_.num_nz() + model.hessian_.num_nz() < 1500 && g.coin(60) {
        g8.op(|p| {
            p.i(43).s(b"");
        });
    }
    for f in ["@x.mps", "@x.lp"] {
        if g8.op(|p| {
            p.i(43).s(f.as_bytes());
        }) {
            g8.model_files.insert(f[1..].to_string());
        }
    }
    if !big || g.coin(30) {
        g8.op(|p| {
            p.i(6).s(b"mps_parser_type_free").i(0);
        });
        if g8.op(|p| {
            p.i(43).s(b"@xf.mps");
        }) {
            g8.model_files.insert("xf.mps".to_string());
        }
        if mps_read_ok(&g8, "xf.mps") {
            g8.op(|p| {
                p.i(40).s(b"@xf.mps");
            });
        } else {
            reject("readModel (40): H21/H23 fixed-format reader outside its domain".to_string());
        }
        g8.op(|p| {
            p.i(6).s(b"mps_parser_type_free").i(1);
        });
    }
    for f in ["x.lp", "x.mps"] {
        if mps_read_ok(&g8, f) {
            g8.op(|p| {
                p.i(40).s(format!("@{f}").as_bytes());
            });
        }
    }
    // Every passModel form, with the model as it is now
    let model = g8.h().get_model().clone();
    let qp = model.hessian_.dim_ > 0;
    if !big || g.coin(50) {
        g8.op(|p| {
            p.i(26);
            enc_model(p, &model);
        });
        g8.op(|p| {
            p.i(27);
            enc_lp(p, &model.lp_);
        });
        gen_raw_pass(&mut g8, &model, qp, true);
        gen_raw_pass(&mut g8, &model, false, g.coin(50));
        if qp {
            g8.op(|p| {
                p.i(26);
                enc_model(p, &model);
            });
        }
    }
    // Names
    let (nc, nr) = (g8.nc(), g8.nr());
    if nc > 0 {
        let c = g.below(nc as u64) as i64;
        g8.op(|p| {
            p.i(52).i(c);
        });
        let name = g8.h().get_lp().col_names_.get(c as usize).cloned().unwrap_or_default();
        g8.op(|p| {
            p.i(54).s(&name);
        });
        g8.op(|p| {
            p.i(37).i(c).s(b"dup");
        });
        g8.op(|p| {
            p.i(37).i((c + 1) % nc as i64).s(b"dup");
        });
        g8.op(|p| {
            p.i(54).s(b"dup");
        });
        g8.op(|p| {
            p.i(56).i(c);
        });
    }
    if nr > 0 {
        let r = g.below(nr as u64) as i64;
        g8.op(|p| {
            p.i(53).i(r);
        });
        let name = g8.h().get_lp().row_names_.get(r as usize).cloned().unwrap_or_default();
        g8.op(|p| {
            p.i(55).s(&name);
        });
        g8.op(|p| {
            p.i(38).i(r).s(b"rdup");
        });
    }
    // Options and info
    g8.op(|p| {
        p.i(14).s(b"@o.set").i(g.coin(50) as i64);
    });
    g8.op(|p| {
        p.i(11).s(b"@o.set");
    });
    g8.op(|p| {
        p.i(24).i(0).s(b"simplex_iteration_count");
    });
    g8.op(|p| {
        p.i(25).s(b"@i.txt");
    });
    // A solution and a basis
    let mut sol = random_solution(g, g8.h());
    sol.col_value.resize(nc.max(0) as usize, 0.0);
    sol.row_dual.resize(nr.max(0) as usize, 0.0);
    g8.op(|p| {
        p.i(47);
        enc_solution(p, &sol);
    });
    g8.op(|p| {
        p.i(59);
    });
    for (f, style) in [("@s.sol", 0), ("@t.sol", pick(g, &[1, 2, 3, 4, 5, -1]))] {
        g8.op(|p| {
            p.i(57).s(f.as_bytes()).i(style);
        });
    }
    g8.op(|p| {
        p.i(58).s(b"@s.sol").i(0);
    });
    let mut b = random_basis(g, nc.max(0) as usize, nr.max(0) as usize);
    b.col_status.resize(nc.max(0) as usize, HighsBasisStatus::Lower);
    b.row_status.resize(nr.max(0) as usize, HighsBasisStatus::Basic);
    b.alien = g.coin(50) && !big;
    g8.op(|p| {
        p.i(49);
        enc_basis(p, &b);
        p.s(b"inst");
    });
    g8.op(|p| {
        p.i(46).s(b"@b.bas");
    });
    g8.op(|p| {
        p.i(42).s(b"@b.bas");
    });
    // Random operations
    let more = if big { 3 } else { 10 + g.below(15) };
    for _ in 0..more {
        gen_step(&mut g8, g, Some(path));
    }
    g8.finish()
}

/// Every file of `check/instances`.
#[test]
fn highs_object_on_instances_match() {
    ensure_header();
    let mut g = Gen::new(0x8b8b_0002);
    let mut t = Tally::default();
    let files = instance_files();
    let rounds = n(1);
    for round in 0..rounds {
        for (k, (path, size)) in files.iter().enumerate() {
            let (p, dir) = instance_program(&mut g, path, *size);
            check_prog_in("highs object on instances", round * files.len() as u64 + k as u64, &p, dir);
            t.cases += 1;
        }
    }
    report_gen(&t, "Highs object on the instance models");
}

// ---------------------------------------------------------------------
// Deterministic edges: one program per group, aimed at the error and
// warning returns of the stage 8b code.

/// A small LP: 3 columns, 2 rows, with names.
pub(super) fn small_lp(names: bool) -> HighsLp {
    let mut lp = HighsLp::new();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, -2.0, 0.5];
    lp.col_lower_ = vec![0.0, -1.0, 0.0];
    lp.col_upper_ = vec![f64::INFINITY, 4.0, 1.0];
    lp.row_lower_ = vec![-f64::INFINITY, 1.0];
    lp.row_upper_ = vec![4.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 2, 3, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 1.0, -1.0];
    lp.set_matrix_dimensions();
    if names {
        lp.col_names_ = vec![b"x".to_vec(), b"y".to_vec(), b"z".to_vec()];
        lp.row_names_ = vec![b"r0".to_vec(), b"r1".to_vec()];
    }
    lp
}

pub(super) fn small_model(names: bool) -> HighsModel {
    HighsModel { lp_: small_lp(names), hessian_: HighsHessian::new() }
}

pub(super) fn diag_hessian(dim: usize) -> HighsHessian {
    let mut h = HighsHessian::new();
    h.dim_ = dim as HighsInt;
    h.start_ = (0..=dim as HighsInt).collect();
    h.index_ = (0..dim as HighsInt).collect();
    h.value_ = vec![2.0; dim];
    h
}

/// The edge programs, built on the shadow: `(name, ops that must be
/// rejected)`; every other operation must be kept.
fn edge_programs() -> Vec<(&'static str, Prog, String, usize)> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut G8)| {
        let mut g8 = G8::new();
        let before: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        f(&mut g8);
        let after: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        let (p, dir) = g8.finish();
        out.push((name, p, dir, (after - before) as usize));
    };
    let pm = |g8: &mut G8, m: &HighsModel| {
        g8.op(|p| {
            p.i(26);
            enc_model(p, m);
        })
    };
    let op = |g8: &mut G8, f: &dyn Fn(&mut Prog)| g8.op(f);

    add("options and option files", &|g8| {
        op(g8, &|p| {
            p.i(11).s(b"");
        });
        op(g8, &|p| {
            p.i(11).s(b"@none.set");
        });
        op(g8, &|p| {
            p.i(11).s(b"@");
        });
        for (k, text) in [
            &b"presolve = off\nsolver=simplex\n# c\n\n  \ntime_limit = 7\n"[..],
            b"presolve = off\nnonsense line\n",
            b"presolve =\n",
            b"=5\n",
            b"no_such = 1\n",
            b"threads = -4\n",
            b"time_limit = abc\n",
            b"'output_flag' = \"true\"\r\n",
            b"mip_rel_gap = 1e-3",
            b"random_seed = 2.5\n",
        ]
        .iter()
        .enumerate()
        {
            let f = format!("@r{k}.set");
            op(g8, &|p| {
                p.i(69).s(f.as_bytes()).s(text);
            });
            op(g8, &|p| {
                p.i(11).s(f.as_bytes());
            });
        }
        op(g8, &|p| {
            p.i(11).s(b"/home/claude/highs-rust/upstream/HiGHS/check/instances/WithInf.set");
        });
        for (f, dev) in [("@o.set", 0), ("@d.set", 1), ("", 0), ("", 1), ("@o.md", 0), ("@sub/o.set", 0), ("@o.lp", 1), ("@.mps", 0)] {
            op(g8, &|p| {
                p.i(14).s(f.as_bytes()).i(dev);
            });
        }
        op(g8, &|p| {
            p.i(11).s(b"@o.set");
        });
        op(g8, &|p| {
            p.i(11).s(b"@d.set");
        });
        // passOptions: legal, illegal int, double, string
        let k_threads = index_of("threads").unwrap() as i64;
        let k_time = index_of("time_limit").unwrap() as i64;
        let k_presolve = index_of("presolve").unwrap() as i64;
        let k_flag = index_of("log_to_console").unwrap() as i64;
        op(g8, &|p| {
            p.i(12).i(1).i(2).i(k_threads).i(3).i(k_flag).i(0);
        });
        op(g8, &|p| {
            p.i(12).i(0).i(1).i(k_threads).i(-1);
        });
        op(g8, &|p| {
            p.i(12).i(0).i(1).i(k_time).d(-1.0);
        });
        op(g8, &|p| {
            p.i(12).i(1).i(1).i(k_presolve).s(b"sometimes");
        });
        op(g8, &|p| {
            p.i(64).i(6).i(0).i(0);
        });
        // getOptionName / getOptionType
        for (i, nn) in [(0, 1), (-1, 1), (NUM_OPTIONS as i64, 1), (5, 0), (166, 1)] {
            op(g8, &|p| {
                p.i(15).i(i).i(nn);
            });
        }
        for (name, nn) in [("presolve", 1), ("presolve", 0), ("nope", 1), ("threads", 1)] {
            op(g8, &|p| {
                p.i(16).s(name.as_bytes()).i(nn);
            });
        }
        for name in ["output_flag", "threads", "time_limit", "solver", "nope"] {
            for code in 17..=20 {
                op(g8, &|p| {
                    p.i(code).s(name.as_bytes()).i(15);
                });
            }
            for kind in 0..4 {
                op(g8, &|p| {
                    p.i(21).i(kind).s(name.as_bytes());
                });
                op(g8, &|p| {
                    p.i(64).i(7 + kind).s(name.as_bytes());
                });
            }
            op(g8, &|p| {
                p.i(64).i(11).s(name.as_bytes());
            });
        }
        op(g8, &|p| {
            p.i(13);
        });
        op(g8, &|p| {
            p.i(64).i(12);
        });
        op(g8, &|p| {
            p.i(66).i(1).s(b"@w.set").i(1);
        });
        op(g8, &|p| {
            p.i(66).i(1).s(b"@sub/w.set").i(1);
        });
    });

    add("info and run data", &|g8| {
        let names = ["simplex_iteration_count", "objective_function_value", "mip_node_count", "nope", "valid", "presolved_model_num_col", "solve_time"];
        let kinds: &[i64] = if cfg!(feature = "highsint64") { &[0, 2, 3] } else { &[0, 1, 2, 3] };
        for name in names {
            for &kind in kinds {
                op(g8, &|p| {
                    p.i(24).i(kind).s(name.as_bytes());
                });
                op(g8, &|p| {
                    p.i(22).i(kind).s(name.as_bytes());
                });
            }
            op(g8, &|p| {
                p.i(64).i(13).s(name.as_bytes());
            });
            op(g8, &|p| {
                p.i(64).i(14).s(name.as_bytes());
            });
        }
        for f in ["", "@i.txt", "@i.md", "@sub/i.txt"] {
            op(g8, &|p| {
                p.i(25).s(f.as_bytes());
            });
            op(g8, &|p| {
                p.i(23).s(f.as_bytes());
            });
            op(g8, &|p| {
                p.i(66).i(0).s(f.as_bytes()).i(0);
            });
        }
        // a valid info: assessPrimalSolution sets the primal status only;
        // info stays invalid in this stage (no run)
        pm(g8, &small_model(true));
        let s = HighsSolution { col_value: vec![0.0, 1.0, 0.0], ..Default::default() };
        op(g8, &|p| {
            p.i(47);
            enc_solution(p, &s);
        });
        op(g8, &|p| {
            p.i(59);
        });
        for name in names {
            op(g8, &|p| {
                p.i(24).i(0).s(name.as_bytes());
            });
        }
    });

    add("passModel(HighsModel) errors and warnings", &|g8| {
        let mut m = small_model(true);
        m.lp_.a_matrix_.format_ = MatrixFormat::RowwisePartitioned;
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.col_cost_.pop();
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.col_cost_[0] = f64::NAN;
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.col_lower_[0] = 1e21;
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.col_upper_[2] = 1e25;
        m.lp_.row_lower_[0] = -1e30;
        m.lp_.col_cost_[1] = 1e30;
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.a_matrix_.value_[0] = 1e-12;
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.a_matrix_.index_[1] = 5;
        pm(g8, &m);
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(4);
        pm(g8, &m);
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(2);
        m.hessian_.start_[0] = 1;
        pm(g8, &m);
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(2);
        m.hessian_.value_ = vec![0.0, 0.0];
        pm(g8, &m);
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(2);
        pm(g8, &m);
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(3);
        m.hessian_.format_ = HessianFormat::Square;
        m.hessian_.index_ = vec![0, 1, 1, 0, 2];
        m.hessian_.value_ = vec![2.0, 1.0, 2.0, 1.0, 2.0];
        m.hessian_.start_ = vec![0, 2, 4, 5];
        pm(g8, &m);
        let mut m = small_model(true);
        m.lp_.integrality_ = vec![HighsVarType::Integer, HighsVarType::SemiContinuous, HighsVarType::SemiInteger];
        m.lp_.col_upper_[0] = 1e30;
        pm(g8, &m);
        let mut m = small_model(false);
        m.lp_.num_row_ = 0;
        m.lp_.row_lower_.clear();
        m.lp_.row_upper_.clear();
        pm(g8, &m);
        let mut m = small_model(false);
        m.lp_.num_col_ = 0;
        m.lp_.col_cost_.clear();
        m.lp_.col_lower_.clear();
        m.lp_.col_upper_.clear();
        m.lp_.col_names_ = vec![b"a".to_vec(), b"a".to_vec()];
        pm(g8, &m);
        op(g8, &|p| {
            p.i(43).s(b"@dup.mps");
        });
        op(g8, &|p| {
            p.i(7).s(b"highs_analysis_level").i(1);
        });
        pm(g8, &small_model(true));
        op(g8, &|p| {
            p.i(7).s(b"highs_debug_level").i(3);
        });
        pm(g8, &small_model(false));
        op(g8, &|p| {
            p.i(27);
            enc_lp(p, &small_lp(true));
        });
    });

    add("raw passModel", &|g8| {
        let lp = small_lp(false);
        let base = |p: &mut Prog, qp: bool, counts: [i64; 4], fmt: (i64, i64), sense: i64, nulls: u32, integrality: Option<Vec<HighsInt>>| {
            p.i(if qp { 28 } else { 29 }).i(counts[0]).i(counts[1]).i(counts[2]);
            if qp {
                p.i(counts[3]);
            }
            p.i(fmt.0);
            if qp {
                p.i(fmt.1);
            }
            p.i(sense).d(1.5);
            let d = |p: &mut Prog, k: u32, v: &[f64]| enc_arr_d(p, &(nulls & (1 << k) == 0).then(|| v.to_vec()));
            let i = |p: &mut Prog, k: u32, v: &[HighsInt]| enc_arr_i(p, &(nulls & (1 << k) == 0).then(|| v.to_vec()));
            d(p, 0, &lp.col_cost_);
            d(p, 1, &lp.col_lower_);
            d(p, 2, &lp.col_upper_);
            d(p, 3, &lp.row_lower_);
            d(p, 4, &lp.row_upper_);
            i(p, 5, &lp.a_matrix_.start_[..3]);
            i(p, 6, &lp.a_matrix_.index_);
            d(p, 7, &lp.a_matrix_.value_);
            if qp {
                i(p, 8, &[0, 1, 2]);
                i(p, 9, &[0, 1, 2]);
                d(p, 10, &[1.0, 2.0, 3.0]);
            }
            enc_arr_i(p, &integrality);
        };
        for k in 0..4 {
            let mut c = [3, 2, 4, 3];
            c[k] = -1;
            op(g8, &|p| base(p, true, c, (1, 1), 1, 0, None));
        }
        for k in 0..11 {
            op(g8, &|p| base(p, true, [3, 2, 4, 3], (1, 1), 1, 1 << k, None));
        }
        op(g8, &|p| base(p, true, [3, 2, 4, 3], (3, 1), 1, 0, None));
        op(g8, &|p| base(p, true, [3, 2, 4, 3], (1, 0), 1, 0, None));
        op(g8, &|p| base(p, true, [3, 2, 0, 0], (9, 9), -1, 0b111_1110_0000, None));
        op(g8, &|p| base(p, false, [3, 2, 4, 0], (1, 0), 7, 0, Some(vec![0, 1, 9])));
        op(g8, &|p| base(p, false, [3, 2, 4, 0], (1, 0), -1, 0, Some(vec![2, 3, 4])));
        op(g8, &|p| base(p, false, [3, 2, 4, 0], (1, 0), -1, 0, Some(vec![-1, 0, 0])));
        op(g8, &|p| base(p, true, [3, 2, 4, 3], (1, 2), 1, 0, Some(vec![1, 0, 1])));
        op(g8, &|p| base(p, false, [0, 0, 0, 0], (1, 0), 1, 0b1111_1111, None));
        // row-wise
        let rw = super::rowwise(&lp);
        op(g8, &|p| {
            p.i(29).i(3).i(2).i(4).i(2).i(1).d(0.0);
            enc_arr_d(p, &Some(lp.col_cost_.clone()));
            enc_arr_d(p, &Some(lp.col_lower_.clone()));
            enc_arr_d(p, &Some(lp.col_upper_.clone()));
            enc_arr_d(p, &Some(lp.row_lower_.clone()));
            enc_arr_d(p, &Some(lp.row_upper_.clone()));
            enc_arr_i(p, &Some(rw.a_matrix_.start_[..2].to_vec()));
            enc_arr_i(p, &Some(rw.a_matrix_.index_.clone()));
            enc_arr_d(p, &Some(rw.a_matrix_.value_.clone()));
            enc_arr_i(p, &None);
        });
    });

    add("Hessians and oracles", &|g8| {
        pm(g8, &small_model(true));
        let mut h = diag_hessian(4);
        op(g8, &|p| {
            p.i(30);
            enc_hessian(p, &h);
        });
        h = diag_hessian(2);
        h.index_[0] = 7;
        op(g8, &|p| {
            p.i(30);
            enc_hessian(p, &h);
        });
        h = diag_hessian(2);
        h.value_ = vec![0.0, 0.0];
        op(g8, &|p| {
            p.i(30);
            enc_hessian(p, &h);
        });
        h = diag_hessian(3);
        h.index_ = vec![0, 0, 2];
        h.value_ = vec![1.0, 1.0, 1e-12];
        op(g8, &|p| {
            p.i(30);
            enc_hessian(p, &h);
        });
        op(g8, &|p| {
            p.i(30);
            enc_hessian(p, &diag_hessian(2));
        });
        let raw = |p: &mut Prog, dim: i64, nnz: i64, fmt: i64, nulls: u32| {
            p.i(31).i(dim).i(nnz).i(fmt);
            enc_arr_i(p, &(nulls & 1 == 0).then(|| vec![0, 1, 2]));
            enc_arr_i(p, &(nulls & 2 == 0).then(|| vec![0, 1, 2]));
            enc_arr_d(p, &(nulls & 4 == 0).then(|| vec![1.0, 2.0, 3.0]));
        };
        op(g8, &|p| raw(p, -1, 3, 1, 0));
        op(g8, &|p| raw(p, 3, -1, 1, 0));
        op(g8, &|p| raw(p, 3, 3, 1, 1));
        op(g8, &|p| raw(p, 3, 3, 1, 2));
        op(g8, &|p| raw(p, 3, 3, 1, 4));
        op(g8, &|p| raw(p, 3, 3, 5, 0));
        op(g8, &|p| raw(p, 3, 0, 5, 6));
        op(g8, &|p| raw(p, 0, 0, 1, 7));
        op(g8, &|p| raw(p, 3, 3, 2, 0));
        op(g8, &|p| raw(p, 3, 3, 1, 0));
        op(g8, &|p| {
            p.i(33).i(0);
        });
        let q3: Vec<f64> = vec![2.0, 0.5, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.0];
        for (dim, kind) in [(0, 1), (2, 1), (3, 0), (3, 2), (3, 1)] {
            op(g8, &|p| {
                p.i(32).i(dim).i(kind).i(3).vd(&q3);
            });
        }
        op(g8, &|p| {
            p.i(33).i(0);
        });
        op(g8, &|p| {
            p.i(43).s(b"@o.mps");
        });
        op(g8, &|p| {
            p.i(43).s(b"");
        });
        let qa: Vec<f64> = vec![2.0, 0.5, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0];
        op(g8, &|p| {
            p.i(32).i(3).i(1).i(3).vd(&qa);
        });
        op(g8, &|p| {
            p.i(33).i(1);
        });
        op(g8, &|p| {
            p.i(33).i(0);
        });
        op(g8, &|p| {
            p.i(35);
            enc_objective(p, &HighsLinearObjective { coefficients: vec![1.0; 3], ..Default::default() });
            p.i(0);
        });
    });

    add("linear objectives", &|g8| {
        pm(g8, &small_model(false));
        let lo = |n: usize, pr: HighsInt| HighsLinearObjective { weight: 1.0, offset: 0.5, coefficients: vec![1.0; n], abs_tolerance: -1.0, rel_tolerance: 0.1, priority: pr };
        op(g8, &|p| {
            p.i(34).i(-1).i(1).i(0);
        });
        op(g8, &|p| {
            p.i(34).i(2).i(0).i(0);
        });
        op(g8, &|p| {
            p.i(34).i(2).i(1).i(2);
            enc_objective(p, &lo(3, 0));
            enc_objective(p, &lo(2, 1));
        });
        op(g8, &|p| {
            p.i(34).i(2).i(1).i(2);
            enc_objective(p, &lo(3, 0));
            enc_objective(p, &lo(3, 0));
        });
        op(g8, &|p| {
            p.i(6).s(b"blend_multi_objectives").i(0);
        });
        op(g8, &|p| {
            p.i(34).i(2).i(1).i(2);
            enc_objective(p, &lo(3, 2));
            enc_objective(p, &lo(3, 2));
        });
        op(g8, &|p| {
            p.i(36);
        });
        op(g8, &|p| {
            p.i(35);
            enc_objective(p, &lo(3, 1));
            p.i(-1);
        });
        op(g8, &|p| {
            p.i(35);
            enc_objective(p, &lo(3, 1));
            p.i(-1);
        });
        op(g8, &|p| {
            p.i(35);
            enc_objective(p, &lo(4, 2));
            p.i(-1);
        });
        op(g8, &|p| {
            p.i(35);
            enc_objective(p, &lo(4, 2));
            p.i(5);
        });
    });

    add("names", &|g8| {
        pm(g8, &small_model(false));
        for (code, i, name) in [(37, -1, &b"a"[..]), (37, 3, b"a"), (37, 0, b""), (37, 0, b"a"), (37, 1, b"a"), (37, 2, b"b c"), (38, 2, b"r"), (38, -1, b"r"), (38, 0, b""), (38, 0, b"r"), (38, 1, b"r")] {
            op(g8, &|p| {
                p.i(code).i(i).s(name);
            });
        }
        for (code, i) in [(52, -1), (52, 3), (52, 0), (53, 1), (53, 2), (56, -1), (56, 3), (56, 1)] {
            op(g8, &|p| {
                p.i(code).i(i);
            });
        }
        for (code, name) in [(54, &b"a"[..]), (54, b"b c"), (54, b"zz"), (55, b"r"), (55, b"zz")] {
            op(g8, &|p| {
                p.i(code).s(name);
            });
        }
        op(g8, &|p| {
            p.i(43).s(b"@n.mps");
        });
        op(g8, &|p| {
            p.i(43).s(b"@n.lp");
        });
        op(g8, &|p| {
            p.i(71).i(4);
        });
        for (code, i) in [(52, 0), (53, 0)] {
            op(g8, &|p| {
                p.i(code).i(i);
            });
        }
        for code in [54, 55] {
            op(g8, &|p| {
                p.i(code).s(b"x");
            });
        }
        let mut m = small_model(false);
        m.lp_.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::SemiInteger];
        pm(g8, &m);
        op(g8, &|p| {
            p.i(56).i(2);
        });
        op(g8, &|p| {
            p.i(71).i(0);
        });
        op(g8, &|p| {
            p.i(56).i(2);
        });
        op(g8, &|p| {
            p.i(39).s(b"a name");
        });
    });

    add("model files", &|g8| {
        for f in ["@m", "@m.xyz", "@m.mps", "@m.lp", "@m.mps.gz", "/home/claude/highs-rust/upstream/HiGHS/check/instances/model.xyz"] {
            op(g8, &|p| {
                p.i(40).s(f.as_bytes());
            });
        }
        op(g8, &|p| {
            p.i(69).s(b"@bad.mps").s(b"NAME\nROWS\n N obj\n X r\nENDATA\n");
        });
        op(g8, &|p| {
            p.i(40).s(b"@bad.mps");
        });
        op(g8, &|p| {
            p.i(69).s(b"@w.mps").s(b"NAME w\nROWS\n N obj\n L r0\nCOLUMNS\n x obj 1 r0 2\n x r0 3\nRHS\n rhs r0 4\nENDATA\n");
        });
        op(g8, &|p| {
            p.i(40).s(b"@w.mps");
        });
        op(g8, &|p| {
            p.i(69).s(b"@bad.lp").s(b"min\n obj: x +\nst\nend\n");
        });
        op(g8, &|p| {
            p.i(40).s(b"@bad.lp");
        });
        pm(g8, &small_model(true));
        for f in ["@m.xyz", "@sub/m.mps", "@m.mps", "@m.lp", "", "@m"] {
            op(g8, &|p| {
                p.i(43).s(f.as_bytes());
            });
        }
        op(g8, &|p| {
            p.i(44).s(b"@p.mps");
        });
        op(g8, &|p| {
            p.i(44).s(b"");
        });
        // writeLocalModel: illegal dimensions, starts, indices, repeated names
        let mut m = small_model(true);
        m.lp_.col_cost_.pop();
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.mps");
        });
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(3);
        m.hessian_.index_.pop();
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.mps");
        });
        let mut m = small_model(true);
        m.lp_.a_matrix_.start_[1] = 5;
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.mps");
        });
        let mut m = small_model(true);
        m.lp_.a_matrix_.index_[0] = 9;
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.mps");
        });
        let mut m = small_model(false);
        m.lp_.num_col_ = 0;
        m.lp_.col_cost_.clear();
        m.lp_.col_lower_.clear();
        m.lp_.col_upper_.clear();
        m.lp_.a_matrix_.start_ = vec![0];
        m.lp_.a_matrix_.index_.clear();
        m.lp_.a_matrix_.value_.clear();
        m.lp_.col_names_ = vec![b"a".to_vec(), b"a".to_vec()];
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.mps");
        });
        m.lp_.col_names_.clear();
        m.lp_.num_row_ = 0;
        m.lp_.row_lower_.clear();
        m.lp_.row_upper_.clear();
        m.lp_.row_names_ = vec![b"a".to_vec(), b"a".to_vec()];
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.mps");
        });
        let mut m = small_model(true);
        m.lp_.col_names_[1] = b"x".to_vec();
        m.hessian_ = diag_hessian(3);
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@l.lp");
        });
        op(g8, &|p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"");
        });
        // pictures
        op(g8, &|p| {
            p.i(41).s(b"@pic").s(b"@qpic");
        });
        op(g8, &|p| {
            p.i(41).s(b"").s(b"");
        });
        op(g8, &|p| {
            p.i(30);
            enc_hessian(p, &diag_hessian(3));
        });
        op(g8, &|p| {
            p.i(41).s(b"@pic2").s(b"@qpic2");
        });
        op(g8, &|p| {
            p.i(2);
        });
        op(g8, &|p| {
            p.i(41).s(b"@pic3").s(b"");
        });
    });

    add("bases", &|g8| {
        op(g8, &|p| {
            p.i(42).s(b"@b.bas");
        });
        op(g8, &|p| {
            p.i(46).s(b"@b.bas");
        });
        pm(g8, &small_model(true));
        op(g8, &|p| {
            p.i(46).s(b"@sub/b.bas");
        });
        op(g8, &|p| {
            p.i(46).s(b"");
        });
        let b = |alien: bool, c: Vec<HighsInt>, r: Vec<HighsInt>| HighsBasis {
            valid: true,
            alien,
            useful: true,
            was_alien: false,
            debug_id: 3,
            debug_update_count: 0,
            debug_origin_name: b"edge".to_vec(),
            col_status: c.into_iter().map(status_of).collect(),
            row_status: r.into_iter().map(status_of).collect(),
        };
        op(g8, &|p| {
            p.i(7).s(b"log_dev_level").i(1);
        });
        for (alien, c, r, origin) in [
            (false, vec![1, 0, 0], vec![1, 1], &b""[..]),
            (false, vec![1, 0], vec![1, 1], b""),
            (false, vec![1, 0, 0], vec![1, 0], b"o"),
            (true, vec![1, 0], vec![1, 1], b""),
            (true, vec![1, 1, 1], vec![0, 1], b"alien"),
            (true, vec![0, 2, 3], vec![0, 0], b""),
            (true, vec![1, 0, 4], vec![1, 1], b""),
        ] {
            let bb = b(alien, c, r);
            op(g8, &|p| {
                p.i(49);
                enc_basis(p, &bb);
                p.s(origin);
            });
        }
        op(g8, &|p| {
            p.i(46).s(b"@b.bas");
        });
        op(g8, &|p| {
            p.i(42).s(b"@b.bas");
        });
        op(g8, &|p| {
            p.i(46).s(b"");
        });
        op(g8, &|p| {
            p.i(69).s(b"@c.bas").s(b"HiGHS_basis_file v2\nValid\n# Columns 3\nx 1\ny 1\nz 1\n# Rows 2\nr0 1\nr1 1\n");
        });
        op(g8, &|p| {
            p.i(42).s(b"@c.bas");
        });
        op(g8, &|p| {
            p.i(69).s(b"@d.bas").s(b"HiGHS_basis_file v2\nNone\n");
        });
        op(g8, &|p| {
            p.i(42).s(b"@d.bas");
        });
        op(g8, &|p| {
            p.i(50);
        });
        // no rows: an alien basis is made nonbasic
        let mut m = small_model(false);
        m.lp_.num_row_ = 0;
        m.lp_.row_lower_.clear();
        m.lp_.row_upper_.clear();
        pm(g8, &m);
        let bb = b(true, vec![1, 0, 1], vec![]);
        op(g8, &|p| {
            p.i(49);
            enc_basis(p, &bb);
            p.s(b"");
        });
        // H56: a shorter alien basis (rejected)
        let bb = b(true, vec![1], vec![]);
        op(g8, &|p| {
            p.i(49);
            enc_basis(p, &bb);
            p.s(b"");
        });
    });

    add("solutions", &|g8| {
        let s = |cv: Vec<f64>, rd: Vec<f64>| HighsSolution { value_valid: true, dual_valid: false, col_value: cv, col_dual: vec![], row_value: vec![], row_dual: rd };
        op(g8, &|p| {
            p.i(47);
            enc_solution(p, &s(vec![1.0], vec![]));
        });
        op(g8, &|p| {
            p.i(48).i(1).i(1).vi(&[0]).i(1).vd(&[1.0]);
        });
        pm(g8, &small_model(true));
        for (cv, rd) in [
            (vec![], vec![]),
            (vec![0.0, 1.0], vec![0.5]),
            (vec![0.0, 1.0, 0.0, 9.0], vec![]),
            (vec![], vec![0.5, -1.0, 3.0]),
            (vec![0.0, 1.0, 0.0], vec![]),
            (vec![], vec![0.5, -1.0]),
            (vec![-1.0, 9.0, 0.5], vec![1.0, 1.0]),
            (vec![K_HIGHS_UNDEFINED, 1.0, 0.0], vec![1.0, 1.0]),
        ] {
            op(g8, &|p| {
                p.i(47);
                enc_solution(p, &s(cv.clone(), rd.clone()));
            });
            op(g8, &|p| {
                p.i(59);
            });
        }
        for (num, index, value) in [
            (-1, Some(vec![0]), Some(vec![1.0])),
            (2, Some(vec![0, 1]), None),
            (0, Some(vec![]), None),
            (0, None, None),
            (2, Some(vec![0, 0]), Some(vec![1.0, 2.0])),
            (2, Some(vec![0, 7]), Some(vec![1.0, 2.0])),
            (1, None, Some(vec![1.0, 2.0, 3.0])),
            (3, Some(vec![2, 1, 0]), Some(vec![0.5, 1.0, 1.0])),
        ] {
            op(g8, &|p| {
                p.i(48).i(num);
                enc_arr_i(p, &index);
                enc_arr_d(p, &value);
            });
        }
        for style in [-1, 0, 1, 2, 3, 4, 5, 6] {
            op(g8, &|p| {
                p.i(57).s(format!("@s{}.sol", style + 1).as_bytes()).i(style);
            });
        }
        op(g8, &|p| {
            p.i(57).s(b"").i(1);
        });
        op(g8, &|p| {
            p.i(57).s(b"@sub/s.sol").i(0);
        });
        for (f, style) in [("@s1.sol", 0), ("@s5.sol", 4), ("@s6.sol", 5), ("@s2.sol", 1), ("@none.sol", 0), ("@s1.sol", 4)] {
            op(g8, &|p| {
                p.i(58).s(f.as_bytes()).i(style);
            });
        }
        op(g8, &|p| {
            p.i(9).s(b"ranging").s(b"on");
        });
        op(g8, &|p| {
            p.i(57).s(b"@r.sol").i(0);
        });
        let mut m = small_model(true);
        m.lp_.integrality_ = vec![HighsVarType::Integer; 3];
        pm(g8, &m);
        let sol = s(vec![0.0, 1.0, 0.5], vec![]);
        op(g8, &|p| {
            p.i(47);
            enc_solution(p, &sol);
        });
        op(g8, &|p| {
            p.i(59);
        });
        op(g8, &|p| {
            p.i(57).s(b"@r.sol").i(1);
        });
        op(g8, &|p| {
            p.i(9).s(b"ranging").s(b"off");
        });
        op(g8, &|p| {
            p.i(57).s(b"@g.sol").i(2);
        });
    });

    #[cfg(feature = "zlib")]
    add("compressed model files (zlib builds)", &|g8| {
        let inst = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
        for (src, rel, format) in [("afiro.mps", "c.mps.gz", 0), ("avgas.mps", "d.mps.gz", 1), ("semi-integer.lp", "e.lp.gz", 0)] {
            let input = inst.join(src);
            let tmp = format!("{}/z.tmp", g8.gen_dir);
            let ci = std::ffi::CString::new(input.to_str().unwrap()).unwrap();
            let co = std::ffi::CString::new(tmp.as_str()).unwrap();
            let rc = unsafe { highs_oracle::ffi_zlib::oracle_zcompress(ci.as_ptr(), co.as_ptr(), format, 6) };
            assert_eq!(rc, 0);
            let bytes = std::fs::read(&tmp).unwrap();
            let _ = std::fs::remove_file(&tmp);
            op(g8, &|p| {
                p.i(69).s(format!("@{rel}").as_bytes()).s(&bytes);
            });
            op(g8, &|p| {
                p.i(40).s(format!("@{rel}").as_bytes());
            });
            op(g8, &|p| {
                p.i(68);
            });
        }
        op(g8, &|p| {
            p.i(69).s(b"@bad.mps.gz").s(b"\x1f\x8b\x08\x00garbage");
        });
        op(g8, &|p| {
            p.i(40).s(b"@bad.mps.gz");
        });
    });

    add("logging, deprecated and the rest", &|g8| {
        pm(g8, &small_model(true));
        op(g8, &|p| {
            p.i(63).i(1);
        });
        op(g8, &|p| {
            p.i(6).s(b"log_to_console").i(0);
        });
        op(g8, &|p| {
            p.i(9).s(b"log_file").s(b"@a.log");
        });
        op(g8, &|p| {
            p.i(43).s(b"");
        });
        op(g8, &|p| {
            p.i(9).s(b"log_file").s(b"@a.log");
        });
        op(g8, &|p| {
            p.i(62);
        });
        op(g8, &|p| {
            p.i(9).s(b"log_file").s(b"@a.log");
        });
        op(g8, &|p| {
            p.i(61).s(b"@b.log");
        });
        op(g8, &|p| {
            p.i(7).s(b"log_dev_level").i(3);
        });
        op(g8, &|p| {
            p.i(14).s(b"").i(1);
        });
        op(g8, &|p| {
            p.i(13);
        });
        op(g8, &|p| {
            p.i(15).i(0).i(1);
        });
        op(g8, &|p| {
            p.i(6).s(b"output_flag").i(0);
        });
        op(g8, &|p| {
            p.i(43).s(b"");
        });
        op(g8, &|p| {
            p.i(6).s(b"output_flag").i(1);
        });
        op(g8, &|p| {
            p.i(63).i(0);
        });
        op(g8, &|p| {
            p.i(61).s(b"");
        });
        for kind in 0..15 {
            op(g8, &|p| {
                p.i(51).i(kind);
            });
        }
        for kind in 0..4 {
            op(g8, &|p| {
                p.i(67).i(kind);
            });
        }
        for (kind, v) in [(0, -1), (0, 0), (0, 1), (1, -1), (1, 11), (2, 0), (2, 19), (3, -1), (3, 3), (4, 0), (4, 4), (5, 0), (5, 7), (6, -1), (6, 0), (6, 23), (6, 24)] {
            op(g8, &|p| {
                p.i(60).i(kind).i(v);
            });
        }
        op(g8, &|p| {
            p.i(68);
        });
        op(g8, &|p| {
            p.i(70).i(0).s(b"c1");
        });
        op(g8, &|p| {
            p.i(70).i(1);
        });
        for kind in 0..5 {
            op(g8, &|p| {
                p.i(71).i(kind);
                if kind == 1 {
                    p.i(2);
                }
            });
            op(g8, &|p| {
                p.i(43).s(b"@f.lp");
            });
        }
        op(g8, &|p| {
            p.i(64).i(0).s(b"output_flag").i(1);
        });
        op(g8, &|p| {
            p.i(64).i(1).s(b"threads").i(2);
        });
        op(g8, &|p| {
            p.i(64).i(2).s(b"time_limit").d(5.0);
        });
        op(g8, &|p| {
            p.i(64).i(3).s(b"presolve").s(b"off");
        });
        op(g8, &|p| {
            p.i(64).i(4).s(b"presolve").s(b"bad");
        });
        op(g8, &|p| {
            p.i(65).i(0);
        });
        op(g8, &|p| {
            p.i(43).s(b"");
        });
        op(g8, &|p| {
            p.i(6).s(b"output_flag").i(1);
        });
        op(g8, &|p| {
            p.i(65).i(1);
        });
        for code in [3, 4, 5, 1, 2] {
            op(g8, &|p| {
                p.i(code);
            });
        }
        op(g8, &|p| {
            p.i(0);
        });
    });
    out
}

#[test]
fn highs_object_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir, rejected)) in edge_programs().into_iter().enumerate() {
        if std::env::var("HIGHS_ORACLE_SHOW_EDGES").is_ok() {
            eprintln!("edge {case}: {name}, {rejected} operations rejected");
        }
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report_gen(&t, "Highs object edges");
}

// ---------------------------------------------------------------------
// Every option through every setOptionValue overload

/// The text values for record `index` that the options test passes through
/// the string overloads: valid, boundary and invalid ones.
fn option_texts(index: usize) -> Vec<Vec<u8>> {
    let name = OPTION_RECORDS[index].name;
    match OPTION_RECORDS[index].def {
        OptionDef::Bool { .. } => ["true", "false", "T", "F", "on", "off", "1", "0", "maybe", ""].iter().map(|s| s.as_bytes().to_vec()).collect(),
        OptionDef::Int { default, lower, upper } => {
            let mut v: Vec<String> = vec![default.to_string(), lower.to_string(), upper.to_string(), (lower as i128 - 1).to_string(), (upper as i128 + 1).to_string()];
            v.extend(["1.5", "abc", " 3 ", "+2", "-0", "", "99999999999999999999"].iter().map(|s| s.to_string()));
            v.into_iter().map(String::into_bytes).collect()
        }
        OptionDef::Double { default, lower, upper } => {
            let mut v: Vec<String> = Vec::new();
            for x in [default, lower, upper] {
                v.push(if x.is_infinite() { if x > 0.0 { "inf".to_string() } else { "-inf".to_string() } } else { format!("{x:e}") });
            }
            v.extend(["-1", "1e400", "-1e400", "abc", "", "+inf", "INF", "0.5", "1e-300", "2,5"].iter().map(|s| s.to_string()));
            v.into_iter().map(String::into_bytes).collect()
        }
        OptionDef::Str { .. } => {
            if name == "log_file" {
                return vec![b"@a.log".to_vec(), b"@a.log".to_vec(), b"@b.log".to_vec(), b"".to_vec()];
            }
            let mut v: Vec<Vec<u8>> = STRING_VALUES.iter().map(|s| s.as_bytes().to_vec()).collect();
            if name.ends_with("_file") {
                v.push(b"@f.out".to_vec());
            }
            v
        }
    }
}

/// One program over records `from..to`.
fn options_program(from: usize, to: usize) -> (Prog, String) {
    let mut g8 = G8::new();
    for index in from..to {
        let r = OPTION_RECORDS[index];
        let name = r.name.as_bytes();
        let image = r.name == "write_matrix_image" || r.name == "write_hessian_image";
        // The typed overloads with values of their type
        match r.def {
            OptionDef::Bool { default } => {
                for v in [!default, default] {
                    if image && v {
                        continue;
                    }
                    g8.op(|p| {
                        p.i(6).s(name).i(v as i64);
                    });
                }
            }
            OptionDef::Int { default, lower, upper } => {
                for v in [lower, upper, lower.wrapping_sub(1), upper.wrapping_add(1), default] {
                    g8.op(|p| {
                        p.i(7).s(name).i(v as i64);
                    });
                }
            }
            OptionDef::Double { default, lower, upper } => {
                let below = if lower.is_finite() { lower - 1.0 } else { lower };
                let above = if upper.is_finite() { upper * 2.0 + 1.0 } else { upper };
                for v in [lower, upper, below, above, f64::NAN, -f64::INFINITY, default] {
                    g8.op(|p| {
                        p.i(8).s(name).d(v);
                    });
                }
            }
            OptionDef::Str { default } => {
                for v in option_texts(index).into_iter().chain([default.as_bytes().to_vec()]) {
                    for code in [9, 10] {
                        g8.op(|p| {
                            p.i(code).s(name).s(&v);
                        });
                    }
                }
            }
        }
        // The other overloads: wrong types (an int for a double is taken)
        if !image {
            g8.op(|p| {
                p.i(6).s(name).i(1);
            });
        }
        g8.op(|p| {
            p.i(7).s(name).i(1);
        });
        g8.op(|p| {
            p.i(8).s(name).d(0.25);
        });
        // The string overloads with text for any type
        if !matches!(r.def, OptionDef::Str { .. }) {
            for v in option_texts(index) {
                if image && (v == b"true" || v == b"T" || v == b"on" || v == b"1") {
                    continue;
                }
                for code in [9, 10] {
                    g8.op(|p| {
                        p.i(code).s(name).s(&v);
                    });
                }
            }
        }
        // The deprecated setters
        g8.op(|p| {
            p.i(64).i(2).s(name).d(0.5);
        });
        // Queries
        g8.op(|p| {
            p.i(16).s(name).i(1);
        });
        for code in 17..=20 {
            g8.op(|p| {
                p.i(code).s(name).i(15);
            });
        }
        for kind in 0..4 {
            g8.op(|p| {
                p.i(21).i(kind).s(name);
            });
        }
    }
    for (f, dev) in [("@o.set", 0), ("@d.set", 1), ("", 1), ("", 0), ("@o.md", 1)] {
        g8.op(|p| {
            p.i(14).s(f.as_bytes()).i(dev);
        });
    }
    g8.op(|p| {
        p.i(66).i(1).s(b"@h.set").i(1);
    });
    g8.op(|p| {
        p.i(13);
    });
    g8.op(|p| {
        p.i(14).s(b"@reset.set").i(1);
    });
    for f in ["@o.set", "@d.set", "@h.set"] {
        g8.op(|p| {
            p.i(11).s(f.as_bytes());
        });
    }
    g8.op(|p| {
        p.i(14).s(b"@again.set").i(1);
    });
    // Damaged option files
    let mut g = Gen::new(from as u64);
    if let Some(bytes) = g8.file("o.set") {
        for k in 0..3 {
            let d = damage(&mut g, &bytes);
            let f = format!("@x{k}.set");
            g8.op(|p| {
                p.i(69).s(f.as_bytes()).s(&d);
            });
            g8.op(|p| {
                p.i(11).s(f.as_bytes());
            });
        }
    }
    g8.op(|p| {
        p.i(64).i(12);
    });
    g8.finish()
}

#[test]
fn highs_object_options_match() {
    ensure_header();
    let mut t = Tally::default();
    let batch = 6;
    let mut case = 0;
    for from in (0..NUM_OPTIONS).step_by(batch) {
        let (p, dir) = options_program(from, (from + batch).min(NUM_OPTIONS));
        check_prog_in("highs object options", case, &p, dir);
        case += 1;
        t.cases += 1;
    }
    report_gen(&t, "Highs object options");
}

/// Replays a program written by `HIGHS_ORACLE_LAST_PROG` (set
/// `HIGHS_ORACLE_REPLAY` to its path): the port's operations are listed,
/// then the reference runs it (under a debugger, to locate a crash of the
/// reference). Does nothing without the variable.
#[test]
fn highs_object_replay() {
    let Ok(path) = std::env::var("HIGHS_ORACLE_REPLAY") else { return };
    ensure_header();
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let _title = lines.next();
    let items = |l: &str| -> Vec<String> {
        l.trim_matches(|c| c == '[' || c == ']').split(", ").filter(|s| !s.is_empty()).map(|s| s.to_string()).collect()
    };
    let ia: Vec<i64> = items(lines.next().unwrap()).iter().map(|s| s.parse().unwrap()).collect();
    let da: Vec<f64> = items(lines.next().unwrap()).iter().map(|s| f64::from_bits(s.parse().unwrap())).collect();
    let sa: Vec<u8> = items(lines.next().unwrap()).iter().map(|s| s.parse().unwrap()).collect();
    let p = Prog { ia, da, sa };
    let dir = new_dir("replay");
    let mut st = Interp::new(&dir);
    let mut r = Reader::new(&p);
    let mut k = 0;
    while r.more() {
        let mut o = Dump::default();
        let (code, out) = capture_printf(|| step(&mut st, &mut r, &mut o));
        let status = status_in(&o.s);
        eprintln!("op {k}: {code} {} status {status}; {} bytes printed", OP_NAMES[code as usize], out.len());
        k += 1;
    }
    st.h = None;
    take_files(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    check_prog("replay", 0, &p);
}
