//! Phase 6 equivalence gate: basis factorization (`HFactor`) against the
//! reference library.
//!
//! As in Phase 5, each test builds programs: streams of operations with
//! their arguments. The shim (`shim/phase6.cpp`) runs a program with the
//! reference library, the functions below run it with the port, and the
//! two dumps (every member of the factor, doubles bit for bit), logs and
//! standard outputs must be equal. Programs are generated op by op against
//! the port's own state, so that every operation stays inside the
//! original's domain.

use highs_oracle::dump::{first_diff, Dump};
use highs_oracle::ffi5::{Prog, Reader};
use highs_oracle::ffi6::run;
use highs_oracle::{Gen, Tally, NAN_PAYLOAD_DIFFS};
use highs_rust::cxx::printf::capture_printf;
use highs_rust::cxx::ub;
use highs_rust::io::highs_io::HighsLogOptions;
use highs_rust::lp_data::hconst::MatrixFormat;
use highs_rust::util::hfactor::{FactorMatrix, HFactor, InvertibleRepresentation};
use highs_rust::util::hfactor_const::*;
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_sparse_matrix::HighsSparseMatrix;
use highs_rust::util::hvector::HVector;
use highs_rust::lp_data::hconst::HighsLogType;
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::simplex::hsimplex_nla::HSimplexNla;
use std::cell::{Cell, RefCell};

#[path = "harness/nla_dump.rs"]
mod nla_dump;
use nla_dump::*;
use std::rc::Rc;

fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

fn n(base: u64) -> u64 {
    base * scale()
}

/// The shim redirects the process's standard output, so calls must not
/// overlap.
static SHIM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// ---------------------------------------------------------------------
// Comparison (as in Phase 5)

/// NaN is compared as a class (H17): 16-digit hex tokens of NaNs and
/// printed NaNs (`nan`, `-nan`, with their padding) become "nan", and the
/// lengths of dumped strings are dropped. `reportLu` prints vector
/// capacities, which are libstdc++'s (H39): they are masked.
fn nan_class(d: &[u8]) -> Vec<u8> {
    string_lengths_dropped(&printed_nan_class(&hex_nan_class(d)))
}

/// `debugCheckData` prints matrix addresses after "pointer error: ".
fn pointers_masked(d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len());
    let mut i = 0;
    while i < d.len() {
        if d[i..].starts_with(b"0x") && i > 0 && (d[i - 1] == b' ') {
            out.extend_from_slice(b"0x#");
            i += 2;
            while i < d.len() && d[i].is_ascii_hexdigit() {
                i += 1;
            }
        } else {
            out.push(d[i]);
            i += 1;
        }
    }
    out
}

fn capacity_masked(d: &[u8]) -> Vec<u8> {
    let d = &pointers_masked(d);
    let mut out = Vec::with_capacity(d.len());
    let pat = b"; cap ";
    let mut i = 0;
    while i < d.len() {
        if d[i..].starts_with(pat) {
            out.extend_from_slice(b"; cap #");
            i += pat.len();
            while i < d.len() && (d[i] == b' ' || d[i].is_ascii_digit()) {
                i += 1;
            }
        } else {
            out.push(d[i]);
            i += 1;
        }
    }
    out
}

fn string_lengths_dropped(d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len());
    let mut i = 0;
    while i < d.len() {
        if d[i] == b'(' {
            let mut j = i + 1;
            while j < d.len() && d[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && j + 1 < d.len() && d[j] == b')' && d[j + 1] == b'=' {
                out.extend_from_slice(b"(#)=");
                i = j + 2;
                continue;
            }
        }
        out.push(d[i]);
        i += 1;
    }
    out
}

fn printed_nan_class(d: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(d.len());
    let mut i = 0;
    while i < d.len() {
        let word = i + 3 <= d.len()
            && d[i..i + 3].eq_ignore_ascii_case(b"nan")
            && (i == 0 || !d[i - 1].is_ascii_alphanumeric())
            && (i + 3 == d.len() || !d[i + 3].is_ascii_alphanumeric());
        if word {
            if matches!(out.last(), Some(b'-' | b'+')) {
                out.pop();
            }
            while out.last() == Some(&b' ') {
                out.pop();
            }
            out.extend_from_slice(b"nan");
            i += 3;
            while i < d.len() && d[i] == b' ' {
                i += 1;
            }
        } else {
            out.push(d[i]);
            i += 1;
        }
    }
    out
}

fn hex_nan_class(d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len());
    let mut i = 0;
    let is_hex = |c: u8| c.is_ascii_digit() || (b'a'..=b'f').contains(&c);
    while i < d.len() {
        let start_ok = i == 0 || !is_hex(d[i - 1]);
        if start_ok && i + 16 <= d.len() && d[i..i + 16].iter().all(|&c| is_hex(c)) && (i + 16 == d.len() || !is_hex(d[i + 16])) {
            let bits = u64::from_str_radix(std::str::from_utf8(&d[i..i + 16]).unwrap(), 16).unwrap();
            if f64::from_bits(bits).is_nan() {
                out.extend_from_slice(b"nan");
            } else {
                out.extend_from_slice(&d[i..i + 16]);
            }
            i += 16;
        } else {
            out.push(d[i]);
            i += 1;
        }
    }
    out
}

fn compare(what: &str, case: u64, cpp: &(Vec<u8>, Vec<u8>, Vec<u8>), rust: &(Vec<u8>, Vec<u8>, Vec<u8>)) {
    let parts = ["dump", "log", "stdout"];
    for (k, (a, b)) in [(&cpp.0, &rust.0), (&cpp.1, &rust.1), (&cpp.2, &rust.2)].into_iter().enumerate() {
        let (a, b) = if k == 2 { (capacity_masked(a), capacity_masked(b)) } else { (a.clone(), b.clone()) };
        if a == b {
            continue;
        }
        let (na, nb) = (nan_class(&a), nan_class(&b));
        if na == nb {
            NAN_PAYLOAD_DIFFS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if std::env::var("HIGHS_ORACLE_SHOW_NAN").is_ok() {
                eprintln!("{what} case {case}: NaN payloads or signs differ:{}", first_diff(&a, &b));
            }
            continue;
        }
        if std::env::var("HIGHS_ORACLE_SHOW_PROG").is_ok() {
            PROG_SHOWN.with(|p| {
                let p = p.borrow();
                eprintln!("--- program: ia {:?}\n    da {:?}", p.0, p.1);
            });
        }
        if std::env::var("HIGHS_ORACLE_SHOW_DUMPS").is_ok() {
            eprintln!("--- C++ {}:\n{}", parts[k], String::from_utf8_lossy(&a));
            eprintln!("--- Rust {}:\n{}", parts[k], String::from_utf8_lossy(&b));
        }
        panic!("{what} case {case}: {} differs:{}", parts[k], first_diff(&na, &nb));
    }
}

thread_local! {
    static PROG_SHOWN: RefCell<(Vec<i64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    static VOLUME: RefCell<(u64, u64, u64)> = const { RefCell::new((0, 0, 0)) };
}

/// Runs a program in both and compares.
fn check(what: &str, case: u64, prog: i32, p: &Prog, rust: impl FnOnce(&Prog) -> Dump) {
    if std::env::var("HIGHS_ORACLE_SHOW_PROG").is_ok() {
        PROG_SHOWN.with(|s| *s.borrow_mut() = (p.ia.clone(), p.da.clone()));
    }
    if std::env::var("HIGHS_ORACLE_TRACE").is_ok() {
        eprintln!("--- {what} case {case}: ia {:?}\n    da {:?}", p.ia, p.da);
    }
    let cpp = {
        let _l = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run(prog, p, 0)
    };
    let (dump, out) = capture_printf(|| rust(p));
    let r = (dump.s, Vec::new(), out);
    compare(what, case, &cpp, &r);
    VOLUME.with(|v| {
        let mut v = v.borrow_mut();
        v.0 += r.0.len() as u64;
        v.2 += r.2.len() as u64;
    });
}

/// Options with output on at `log_dev_level` and the log captured as the
/// shim captures it.
fn rust_options(log: &Rc<RefCell<Vec<u8>>>, log_dev_level: HighsInt) -> HighsOptions {
    let mut opt = HighsOptions::new();
    opt.output_flag.set(true);
    opt.log_to_console.set(false);
    opt.log_dev_level.set(log_dev_level);
    let l = log.clone();
    opt.log_options.user_log_callback = Some(Rc::new(move |t: HighsLogType, msg: &[u8]| {
        let mut b = l.borrow_mut();
        b.extend_from_slice((t as i32).to_string().as_bytes());
        b.push(b'|');
        b.extend_from_slice(msg);
        b.push(0x1f);
    }));
    opt
}

/// `check` with options and their log compared too.
fn check_opt(what: &str, case: u64, prog: i32, p: &Prog, dev: i32, rust: impl FnOnce(&Prog, &HighsOptions) -> Dump) {
    if std::env::var("HIGHS_ORACLE_SHOW_PROG").is_ok() {
        PROG_SHOWN.with(|s| *s.borrow_mut() = (p.ia.clone(), p.da.clone()));
    }
    if std::env::var("HIGHS_ORACLE_TRACE").is_ok() {
        eprintln!("--- {what} case {case}: ia {:?}\n    da {:?}", p.ia, p.da);
    }
    let cpp = {
        let _l = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run(prog, p, dev)
    };
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, dev as HighsInt);
    let (dump, out) = capture_printf(|| rust(p, &opt));
    let r = (dump.s, log.borrow().clone(), out);
    compare(what, case, &cpp, &r);
    VOLUME.with(|v| {
        let mut v = v.borrow_mut();
        v.0 += r.0.len() as u64;
        v.1 += r.1.len() as u64;
        v.2 += r.2.len() as u64;
    });
}

fn report(t: &Tally, what: &str) {
    t.report(what);
    VOLUME.with(|v| {
        let v = v.borrow();
        eprintln!("    compared: {} KiB of dumps, {} KiB of log, {} KiB of standard output", v.0 >> 10, v.1 >> 10, v.2 >> 10);
    });
}

fn hint(r: &mut Reader) -> HighsInt {
    r.i() as HighsInt
}

// ---------------------------------------------------------------------
// Program 1: HFactor

/// The program state (mirror of the shim's `FState`).
#[derive(Clone)]
struct FState {
    num_col: HighsInt,
    num_row: HighsInt,
    a_start: Vec<HighsInt>,
    a_index: Vec<HighsInt>,
    a_value: Vec<f64>,
    basic_index: Vec<HighsInt>,
    f: HFactor,
    reg: Vec<HVector>,
    saved: InvertibleRepresentation,
    log_dev: HighsInt,
    // Generator bookkeeping (not part of the program's semantics).
    built_ok: bool,
    updates_since_build: HighsInt,
    rows_added: bool,
    saved_rows: HighsInt,
}

impl FState {
    fn new() -> Self {
        let mut reg = vec![HVector::default(); 8];
        for v in reg.iter_mut() {
            v.setup(0);
        }
        FState {
            num_col: 0,
            num_row: 0,
            a_start: vec![0],
            a_index: Vec::new(),
            a_value: Vec::new(),
            basic_index: Vec::new(),
            f: HFactor::new(),
            reg,
            saved: InvertibleRepresentation::default(),
            log_dev: 0,
            built_ok: false,
            updates_since_build: 0,
            rows_added: false,
            saved_rows: -1,
        }
    }

    #[allow(dead_code)]
    fn fm(&self) -> FactorMatrix<'_> {
        FactorMatrix { start: &self.a_start, index: &self.a_index, value: &self.a_value }
    }

    fn lo(&self) -> HighsLogOptions {
        HighsLogOptions {
            output_flag: Some(Rc::new(Cell::new(true))),
            log_to_console: Some(Rc::new(Cell::new(true))),
            log_dev_level: Some(Rc::new(Cell::new(self.log_dev))),
            ..Default::default()
        }
    }

    fn m(&self) -> HighsSparseMatrix {
        let mut m = HighsSparseMatrix::new();
        m.format_ = MatrixFormat::Colwise;
        m.num_col_ = self.num_col;
        m.num_row_ = self.num_row;
        m.start_ = self.a_start.clone();
        m.index_ = self.a_index.clone();
        m.value_ = self.a_value.clone();
        m
    }
}

fn step_factor(st: &mut FState, r: &mut Reader, o: &mut Dump, dump_every: bool) {
    let op = r.i();
    o.i("op", op);
    match op {
        0 => {
            st.num_col = hint(r);
            st.num_row = hint(r);
            st.a_start = r.vi();
            st.a_index = r.vi();
            st.a_value = r.vd();
        }
        1 => st.basic_index = r.vi(),
        2 => {
            let kind = r.i();
            let pt = r.d();
            let ptol = r.d();
            let dl = hint(r);
            let use_log = r.i() != 0;
            let orig = r.i() != 0;
            let um = hint(r);
            let num_basic = hint(r);
            st.log_dev = hint(r);
            let lo = st.lo();
            let lo = if use_log { Some(&lo) } else { None };
            let fm = FactorMatrix { start: &st.a_start, index: &st.a_index, value: &st.a_value };
            match kind {
                0 => st.f.setup(st.num_col, st.num_row, fm, pt, ptol, dl, lo, orig, um),
                1 => st.f.setup_general_raw(st.num_col, st.num_row, num_basic, fm, pt, ptol, dl, lo, orig, um),
                2 => {
                    let m = st.m();
                    st.f.setup_from_matrix(&m, &st.basic_index, pt, ptol, dl, lo)
                }
                _ => {
                    let m = st.m();
                    st.f.setup_general(&m, num_basic, pt, ptol, dl, lo)
                }
            }
        }
        3 => st.f.setup_matrix(),
        4 => {
            let fm = FactorMatrix { start: &st.a_start, index: &st.a_index, value: &st.a_value };
            let rd = st.f.build(fm, &mut st.basic_index, None);
            o.i("build", rd as i64);
            o.vi("basic_index", &st.basic_index);
            st.built_ok = rd >= 0 && st.f.num_basic >= st.f.num_row;
            st.updates_since_build = 0;
        }
        5 => st.f.refactor_info_.use_ = r.i() != 0,
        6 => {
            let k = r.i() as usize;
            let size = hint(r);
            let mode = r.i();
            let v = &mut st.reg[k];
            v.setup(size);
            if mode == 0 {
                let a = r.vd();
                for (j, x) in a.into_iter().enumerate() {
                    v.array[j] = x;
                }
                v.count = -1;
            } else {
                let ix: Vec<HighsInt> = r.vi();
                let a = r.vd();
                v.count = 0;
                for (j, &i) in ix.iter().enumerate() {
                    v.array[i as usize] = a[j];
                    v.index[v.count as usize] = i;
                    v.count += 1;
                }
            }
            v.pack_flag = r.i() != 0;
        }
        7 => {
            let k = r.i() as usize;
            let d = r.d();
            st.f.ftran_call(&mut st.reg[k], d, None);
            dump_hvector(o, "reg", &st.reg[k]);
        }
        8 => {
            let k = r.i() as usize;
            let d = r.d();
            st.f.btran_call(&mut st.reg[k], d, None);
            dump_hvector(o, "reg", &st.reg[k]);
        }
        9 => {
            let mut v = r.vd();
            st.f.ftran_call_vec(&mut v, None);
            o.vd("vec", &v);
        }
        10 => {
            let mut v = r.vd();
            st.f.btran_call_vec(&mut v, None);
            o.vd("vec", &v);
        }
        11 => {
            let a = r.i() as usize;
            let b = r.i() as usize;
            let row = hint(r);
            let mut h = hint(r);
            let fm = FactorMatrix { start: &st.a_start, index: &st.a_index, value: &st.a_value };
            st.f.update(&st.reg[a], &st.reg[b], row, &mut h, fm, &st.basic_index);
            o.i("hint", h as i64);
            st.updates_since_build += 1;
        }
        12 => {
            let n = r.i();
            let mut rows = Vec::new();
            let mut aq = Vec::new();
            let mut ep = Vec::new();
            for _ in 0..n {
                aq.push(r.i() as usize);
                ep.push(r.i() as usize);
                rows.push(hint(r));
            }
            let aqv: Vec<&HVector> = aq.iter().map(|&k| &st.reg[k]).collect();
            let epv: Vec<&HVector> = ep.iter().map(|&k| &st.reg[k]).collect();
            st.f.update_multi(&aqv, &epv, &rows);
            st.updates_since_build += n as HighsInt;
        }
        13 => {
            let pos = r.i() as usize;
            st.basic_index[pos] = hint(r);
        }
        14 => {
            let v = st.f.set_pivot_threshold(r.d());
            o.i("setPivotThreshold", v as i64);
        }
        15 => st.f.set_time_limit(r.d()),
        16 => st.f.add_cols(hint(r)),
        17 => st.f.delete_nonbasic_cols(hint(r)),
        18 => {
            let mut ar = HighsSparseMatrix::new();
            ar.format_ = MatrixFormat::Rowwise;
            ar.num_row_ = hint(r);
            ar.num_col_ = st.num_col;
            ar.start_ = r.vi();
            ar.index_ = r.vi();
            ar.value_ = r.vd();
            st.f.add_rows(&ar, &st.basic_index);
            st.rows_added = true;
        }
        19 => {
            st.saved = st.f.get_invert();
            dump_invert(o, &st.saved);
        }
        20 => st.f.set_invert(&st.saved),
        21 => {
            let which = hint(r);
            let full = r.i() != 0;
            st.f.report_lu(which, full);
        }
        22 => st.f.report_asm(),
        23 => st.f.set_debug_report(r.i() != 0),
        24 => st.f.invalid_a_matrix_action(),
        25 => {
            st.f.refactor_info_.use_ = r.i() != 0;
            st.f.refactor_info_.pivot_row = r.vi();
            st.f.refactor_info_.pivot_var = r.vi();
            let t: Vec<HighsInt> = r.vi();
            st.f.refactor_info_.pivot_type = t.iter().map(|&x| x as i8).collect();
            st.f.refactor_info_.build_synthetic_tick = r.d();
        }
        _ => unreachable!("op {op}"),
    }
    if dump_every || !r.more() {
        dump_factor(o, &st.f);
        o.vi("st.basic_index", &st.basic_index);
    }
}

fn run_factor(p: &Prog, dump_every: bool) -> Dump {
    let mut st = FState::new();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_factor(&mut st, &mut r, &mut o, dump_every);
    }
    o
}

/// Runs one generated operation on the generator's state. An operation is
/// kept if the port noted no undefined behaviour of the original; any
/// panic is a port error (or a gap in the generator) and fails the test.
fn shadow_step(st: &mut FState, one: &Prog) -> bool {
    let saved = st.clone();
    if std::env::var("HIGHS_ORACLE_TRACE").is_ok() {
        eprintln!(
            "shadow: nc {} f.nc {} nr {} f.nr {} f.nb {} basic {:?} one.ia {:?}",
            st.num_col, st.f.num_col, st.num_row, st.f.num_row, st.f.num_basic, st.basic_index, one.ia
        );
    }
    let (_, notes) = ub::capture(|| {
        capture_printf(|| {
            let mut r = Reader::new(one);
            while r.more() {
                step_factor(st, &mut r, &mut Dump::default(), false);
            }
        })
    });
    if notes.is_empty() {
        true
    } else {
        *st = saved;
        false
    }
}

// ---------------------------------------------------------------------
// Generators

/// A matrix value: small integers, ones (unit columns), values near the
/// pivot tolerance, and wide magnitudes.
fn m_value(g: &mut Gen) -> f64 {
    match g.below(20) {
        0..=6 => {
            let v = g.range_i64(-9, 9);
            if v == 0 {
                1.0
            } else {
                v as f64
            }
        }
        7..=10 => (g.range_i64(-1000, 1000) as f64) / 97.0 + 0.125,
        11 | 12 => 1.0,
        13 => [1e-11, -3e-11, 1e-10, -1e-10, 2e-10][g.below(5) as usize],
        14 => [1e-7, -1e7, 1e-3, 3e5][g.below(4) as usize],
        15 => -1.0,
        16 => 0.0,
        _ => [0.5, -2.0, 3.0, 0.25, 1.5][g.below(5) as usize],
    }
}

/// A column-wise matrix: `nc` columns over `nr` rows, distinct row indices
/// per column in random order, some duplicate and empty columns.
fn gen_matrix(g: &mut Gen, nc: HighsInt, nr: HighsInt) -> (Vec<HighsInt>, Vec<HighsInt>, Vec<f64>) {
    let mut start = vec![0 as HighsInt];
    let mut index: Vec<HighsInt> = Vec::new();
    let mut value: Vec<f64> = Vec::new();
    let max_count = nr.min(1 + g.below(4) as HighsInt);
    for c in 0..nc {
        if c > 0 && g.coin(8) {
            // A copy (or a multiple) of an earlier column.
            let src = g.below(c as u64) as usize;
            let mult = [1.0, -1.0, 2.0][g.below(3) as usize];
            let (s, e) = (start[src] as usize, start[src + 1] as usize);
            for k in s..e {
                index.push(index[k]);
                value.push(value[k] * mult);
            }
        } else {
            let count = if g.coin(5) { 0 } else { 1 + g.below(max_count.max(1) as u64) as HighsInt };
            let mut rows: Vec<HighsInt> = (0..nr).collect();
            for k in 0..count.min(nr) as usize {
                let j = k + g.below((nr as usize - k) as u64) as usize;
                rows.swap(k, j);
                index.push(rows[k]);
                value.push(m_value(g));
            }
        }
        start.push(index.len() as HighsInt);
    }
    (start, index, value)
}

/// `n` distinct variables of `0..nc + nr`, preferring structurals.
fn gen_basic(g: &mut Gen, nc: HighsInt, nr: HighsInt, n: HighsInt) -> Vec<HighsInt> {
    let total = nc + nr;
    let mut all: Vec<HighsInt> = (0..total).collect();
    let mut out = Vec::new();
    let mut avail = all.len();
    while (out.len() as HighsInt) < n.min(total) {
        // Structurals first with probability 70%.
        let j = if g.coin(70) && nc > 0 {
            let structurals: Vec<usize> = (0..avail).filter(|&j| all[j] < nc).collect();
            if structurals.is_empty() {
                g.below(avail as u64) as usize
            } else {
                structurals[g.below(structurals.len() as u64) as usize]
            }
        } else {
            g.below(avail as u64) as usize
        };
        out.push(all[j]);
        all.swap(j, avail - 1);
        avail -= 1;
    }
    out
}

fn pick<T: Copy>(g: &mut Gen, v: &[T]) -> T {
    v[g.below(v.len() as u64) as usize]
}

/// The nonbasic variables of `0..num_col + num_row`.
fn nonbasic(st: &FState) -> Vec<HighsInt> {
    let n = (st.num_col + st.f.num_row).max(0) as usize;
    let mut basic = vec![false; n];
    for &v in &st.basic_index {
        if v >= 0 && (v as usize) < n {
            basic[v as usize] = true;
        }
    }
    (0..n as HighsInt).filter(|&v| !basic[v as usize]).collect()
}

/// Column `q` of `[A I]` as (indices, values).
fn column(st: &FState, q: HighsInt) -> (Vec<HighsInt>, Vec<f64>) {
    if q >= st.num_col {
        (vec![q - st.num_col], vec![1.0])
    } else {
        let (s, e) = (st.a_start[q as usize] as usize, st.a_start[q as usize + 1] as usize);
        (st.a_index[s..e].to_vec(), st.a_value[s..e].to_vec())
    }
}

/// Emits op 6: register `k` holding (indices, values) in sparse or dense
/// form.
fn load_reg(g: &mut Gen, p: &mut Prog, k: i64, size: HighsInt, ix: &[HighsInt], vals: &[f64], pack: bool) {
    p.i(6).i(k).i(size as i64);
    if g.coin(30) {
        let mut dense = vec![0.0; size as usize];
        for (j, &i) in ix.iter().enumerate() {
            dense[i as usize] = vals[j];
        }
        p.i(0).vd(&dense);
    } else {
        p.i(1).vi(ix).vd(vals);
    }
    p.i(pack as i64);
}

fn density(g: &mut Gen) -> f64 {
    pick(g, &[0.0, 0.0, 0.01, 0.05, 0.1, 0.12, 0.2, 1.0])
}

/// Appends `one` to `p` if its shadow run stays in the domain.
fn try_op(st: &mut FState, p: &mut Prog, one: Prog) -> bool {
    if shadow_step(st, &one) {
        p.ia.extend_from_slice(&one.ia);
        p.da.extend_from_slice(&one.da);
        p.sa.extend_from_slice(&one.sa);
        true
    } else {
        false
    }
}

/// A random RHS of size `nr`.
fn rhs(g: &mut Gen, nr: HighsInt) -> (Vec<HighsInt>, Vec<f64>) {
    let count = if g.coin(40) { 1 } else { 1 + g.below(nr as u64) as HighsInt };
    let mut rows: Vec<HighsInt> = (0..nr).collect();
    let mut ix = Vec::new();
    let mut v = Vec::new();
    for k in 0..count as usize {
        let j = k + g.below((nr as usize - k) as u64) as usize;
        rows.swap(k, j);
        ix.push(rows[k]);
        v.push(if g.coin(10) { pick(g, &[1e-15, -1e-13, 1e300, f64::INFINITY]) } else { m_value(g) });
    }
    (ix, v)
}

/// One random operation after the first build.
fn gen_factor_op(g: &mut Gen, st: &mut FState, p: &mut Prog) {
    let nr = st.f.num_row;
    let valid = st.built_ok;
    let square = st.f.num_basic == st.f.num_row && !st.rows_added;
    match g.below(20) {
        // Solves with an HVector
        0..=4 if valid => {
            let (ix, v) = rhs(g, nr);
            let mut one = Prog::default();
            let pack = g.coin(30);
            load_reg(g, &mut one, 2, nr, &ix, &v, pack);
            let d = density(g);
            one.i(if g.coin(50) { 7 } else { 8 }).i(2).d(d);
            try_op(st, p, one);
        }
        // Solves with a std::vector
        5 if valid && !st.rows_added => {
            let (ix, v) = rhs(g, nr);
            let mut dense = vec![0.0; nr as usize];
            for (j, &i) in ix.iter().enumerate() {
                dense[i as usize] = v[j];
            }
            let mut one = Prog::default();
            one.i(if g.coin(50) { 9 } else { 10 }).vd(&dense);
            try_op(st, p, one);
        }
        // One update
        6..=10 if valid && square => {
            let nonbasic = nonbasic(st);
            if nonbasic.is_empty() {
                return;
            }
            let q = pick(g, &nonbasic);
            let (ix, v) = column(st, q);
            if ix.is_empty() {
                return;
            }
            let mut one = Prog::default();
            load_reg(g, &mut one, 0, nr, &ix, &v, true);
            one.i(7).i(0).d(density(g));
            if !try_op(st, p, one) {
                return;
            }
            let aq = &st.reg[0];
            let rows: Vec<HighsInt> = (0..nr).filter(|&i| aq.array[i as usize].abs() > 1e-3).collect();
            if rows.is_empty() {
                return;
            }
            let row = pick(g, &rows);
            let mut one = Prog::default();
            load_reg(g, &mut one, 1, nr, &[row], &[1.0], true);
            one.i(8).i(1).d(density(g));
            one.i(11).i(0).i(1).i(row as i64).i(0);
            one.i(13).i(row as i64).i(q as i64);
            try_op(st, p, one);
        }
        // Several updates at once (PAMI)
        11 if valid && square && st.f.update_method == K_UPDATE_METHOD_FT => {
            let nonbasic = nonbasic(st);
            let n_up = 2 + g.below(2) as usize;
            if nonbasic.len() < n_up || (nr as usize) < n_up {
                return;
            }
            let mut used_rows: Vec<HighsInt> = Vec::new();
            let mut ups: Vec<(HighsInt, HighsInt)> = Vec::new();
            let mut one = Prog::default();
            let mut shadow = st.clone();
            for u in 0..n_up {
                let q = nonbasic[(g.below(nonbasic.len() as u64) as usize + u) % nonbasic.len()];
                if ups.iter().any(|&(qq, _)| qq == q) {
                    return;
                }
                let (ix, v) = column(st, q);
                if ix.is_empty() {
                    return;
                }
                let k = (2 * u) as i64;
                let mut a = Prog::default();
                load_reg(g, &mut a, k, nr, &ix, &v, true);
                a.i(7).i(k).d(density(g));
                if !shadow_step(&mut shadow, &a) {
                    return;
                }
                let aq = &shadow.reg[k as usize];
                let rows: Vec<HighsInt> =
                    (0..nr).filter(|&i| aq.array[i as usize].abs() > 1e-3 && !used_rows.contains(&i)).collect();
                if rows.is_empty() {
                    return;
                }
                let row = pick(g, &rows);
                let mut b = Prog::default();
                load_reg(g, &mut b, k + 1, nr, &[row], &[1.0], true);
                b.i(8).i(k + 1).d(density(g));
                if !shadow_step(&mut shadow, &b) {
                    return;
                }
                one.ia.extend_from_slice(&a.ia);
                one.da.extend_from_slice(&a.da);
                one.ia.extend_from_slice(&b.ia);
                one.da.extend_from_slice(&b.da);
                used_rows.push(row);
                ups.push((q, row));
            }
            one.i(12).i(n_up as i64);
            for (u, &(_, row)) in ups.iter().enumerate() {
                one.i(2 * u as i64).i(2 * u as i64 + 1).i(row as i64);
            }
            for &(q, row) in &ups {
                one.i(13).i(row as i64).i(q as i64);
            }
            try_op(st, p, one);
        }
        // Refactorization from the recorded pivots
        12 if valid
            && square
            && !st.f.refactor_info_.use_
            && st.f.refactor_info_.pivot_row.len() as HighsInt >= nr
            && st.updates_since_build == 0 =>
        {
            // The basic variables in another order: refactorization puts
            // them back in pivot order.
            let mut b = st.basic_index.clone();
            for k in (1..b.len()).rev() {
                let j = g.below(k as u64 + 1) as usize;
                b.swap(k, j);
            }
            let mut one = Prog::default();
            one.i(1).vi(&b).i(5).i(1).i(4);
            try_op(st, p, one);
        }
        // A fresh build
        13 if !st.rows_added => {
            let mut one = Prog::default();
            one.i(4);
            try_op(st, p, one);
        }
        // Invert copies: restore only an invert of this factor's size
        14 => {
            let mut one = Prog::default();
            if g.coin(50) || !valid || st.saved_rows != nr {
                one.i(19);
                if valid {
                    st.saved_rows = nr;
                } else {
                    st.saved_rows = -1;
                }
            } else {
                one.i(20);
            }
            try_op(st, p, one);
        }
        // Reports
        15 => {
            let mut one = Prog::default();
            if g.coin(70) || st.rows_added {
                one.i(21).i(g.range_i64(0, 4)).i(g.coin(50) as i64);
            } else {
                one.i(22);
            }
            try_op(st, p, one);
        }
        // Settings
        16 => {
            let mut one = Prog::default();
            match g.below(4) {
                0 => one.i(14).d(pick(g, &[0.1, 8e-4, 7e-4, 0.5, 0.51, 0.3])),
                1 => one.i(15).d(pick(g, &[-1.0, 1e9])),
                2 => one.i(23).i(g.coin(50) as i64),
                _ => one.i(24),
            };
            try_op(st, p, one);
        }
        // Columns added (nonbasic, appended) or removed (the last ones, if
        // nonbasic); logicals are renumbered and the factor rebuilt.
        17 if !st.rows_added => {
            let delta = g.range_i64(1, 3) as HighsInt;
            let nc = st.num_col;
            let add = g.coin(60) || nc < delta || st.basic_index.iter().any(|&b| b >= nc - delta && b < nc);
            let mut start = st.a_start.clone();
            let mut index = st.a_index.clone();
            let mut value = st.a_value.clone();
            let new_nc = if add {
                for _ in 0..delta {
                    if g.coin(50) {
                        index.push(g.below(nr as u64) as HighsInt);
                        value.push(m_value(g));
                    }
                    start.push(index.len() as HighsInt);
                }
                nc + delta
            } else {
                let keep = start[(nc - delta) as usize] as usize;
                start.truncate((nc - delta + 1) as usize);
                index.truncate(keep);
                value.truncate(keep);
                nc - delta
            };
            let b: Vec<HighsInt> = st.basic_index.iter().map(|&v| if v >= nc { v - nc + new_nc } else { v }).collect();
            let mut one = Prog::default();
            one.i(if add { 16 } else { 17 }).i(delta as i64);
            one.i(0).i(new_nc as i64).i(nr as i64).vi(&start).vi(&index).vd(&value);
            one.i(1).vi(&b);
            one.i(3).i(4);
            try_op(st, p, one);
        }
        // Rows added (FT and a full basis only)
        18 if valid && square && st.f.update_method == K_UPDATE_METHOD_FT && g.coin(30) => {
            let k = 1 + g.below(2) as HighsInt;
            let mut start = vec![0 as HighsInt];
            let mut index = Vec::new();
            let mut value = Vec::new();
            for _ in 0..k {
                for c in 0..st.num_col {
                    if g.coin(30) {
                        index.push(c);
                        value.push(m_value(g));
                    }
                }
                start.push(index.len() as HighsInt);
            }
            let mut one = Prog::default();
            one.i(18).i(k as i64).vi(&start).vi(&index).vd(&value);
            try_op(st, p, one);
        }
        _ => {}
    }
}

/// A random program: a matrix, a basis, a setup, a build and up to 40
/// further operations.
fn gen_factor_program(g: &mut Gen) -> Prog {
    let mut st = FState::new();
    let mut p = Prog::default();
    let big = g.coin(10);
    let nr = 1 + g.below(if big { 30 } else { 10 }) as HighsInt;
    let nc = g.below(12) as HighsInt;
    let (s, i, v) = gen_matrix(g, nc, nr);
    // setup kind and number of basic variables
    let kind = g.below(4);
    let num_basic = if kind == 1 || kind == 3 {
        match g.below(6) {
            0 => (nr - 1 - g.below(2) as HighsInt).max(1),
            1 => nr + 1 + g.below(2) as HighsInt,
            _ => nr,
        }
    } else {
        nr
    };
    let b = gen_basic(g, nc, nr, num_basic);
    let num_basic = b.len() as HighsInt;
    let um = if kind <= 1 { pick(g, &[K_UPDATE_METHOD_FT, K_UPDATE_METHOD_FT, K_UPDATE_METHOD_PF, K_UPDATE_METHOD_MPF, K_UPDATE_METHOD_APF]) } else { K_UPDATE_METHOD_FT };
    let mut one = Prog::default();
    one.i(0).i(nc as i64).i(nr as i64).vi(&s).vi(&i).vd(&v);
    one.i(1).vi(&b);
    one.i(2)
        .i(kind as i64)
        .d(pick(g, &[0.1, 0.1, 0.5, 8e-4, 1e-5, 0.9, f64::NAN]))
        .d(pick(g, &[1e-10, 1e-10, 0.0, 1e-3, 0.5, 2.0]))
        .i(pick(g, &[0, 0, 0, 1, 2]))
        .i(g.coin(80) as i64)
        .i(g.coin(50) as i64)
        .i(um as i64)
        .i(num_basic as i64)
        .i(pick(g, &[0, 0, 1, 2, 3]));
    one.i(4);
    if !try_op(&mut st, &mut p, one) {
        return Prog::default();
    }
    let n_ops = g.below(40);
    for _ in 0..n_ops {
        gen_factor_op(g, &mut st, &mut p);
    }
    p
}

#[test]
fn factor_operations_match() {
    let mut g = Gen::new(0x6f61_6374);
    let mut t = Tally::default();
    for case in 0..n(1500) {
        let p = gen_factor_program(&mut g);
        if p.ia.is_empty() {
            continue;
        }
        check("factor", case, 1, &p, |p| run_factor(p, true));
        t.cases += 1;
    }
    report(&t, "HFactor");
}

/// The instance models' matrices (read with the Phase 4 readers) with
/// random bases that favour structurals, so that the kernels are large:
/// Markowitz search, fill-in, space growth, hyper-sparse solves. Only the
/// final state and the solve results are dumped.
#[test]
fn factor_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::lp_data::highs_options::HighsOptions;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(0x696e_7374);
    let mut t = Tally::default();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    for round in 0..scale() {
        for (case, f) in files.iter().enumerate() {
            let path = f.to_str().unwrap().as_bytes().to_vec();
            let mut model = HighsModel::default();
            let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else { continue };
            let _ = reader.read_model_from_file(&quiet, &path, &mut model);
            let mut lp = model.lp_;
            lp.set_matrix_dimensions();
            lp.a_matrix_.ensure_colwise();
            let (nc, nr) = (lp.num_col_, lp.num_row_);
            if nr == 0 || lp.a_matrix_.start_.len() != nc as usize + 1 {
                continue;
            }
            let m = &lp.a_matrix_;
            // A basis: a share of structurals, logicals for the rest.
            let share = pick(&mut g, &[0.3, 0.6, 0.9, 1.0]);
            let want = ((nr as f64 * share) as HighsInt).min(nc);
            let mut cols: Vec<HighsInt> = (0..nc).collect();
            for k in 0..want as usize {
                let j = k + g.below((nc as usize - k) as u64) as usize;
                cols.swap(k, j);
            }
            let mut basic: Vec<HighsInt> = cols[..want as usize].to_vec();
            let mut rows: Vec<HighsInt> = (0..nr).collect();
            for k in 0..(nr - want) as usize {
                let j = k + g.below((nr as usize - k) as u64) as usize;
                rows.swap(k, j);
                basic.push(nc + rows[k]);
            }
            let mut st = FState::new();
            let mut p = Prog::default();
            let mut one = Prog::default();
            one.i(0).i(nc as i64).i(nr as i64).vi(&m.start_).vi(&m.index_).vd(&m.value_);
            one.i(1).vi(&basic);
            let um = pick(&mut g, &[K_UPDATE_METHOD_FT, K_UPDATE_METHOD_FT, K_UPDATE_METHOD_FT, K_UPDATE_METHOD_PF, K_UPDATE_METHOD_MPF]);
            one.i(2)
                .i(pick(&mut g, &[0, 2]))
                .d(pick(&mut g, &[0.1, 0.1, 0.5, 8e-4]))
                .d(1e-10)
                .i(pick(&mut g, &[0, 0, 1]))
                .i(1)
                .i(1)
                .i(um as i64)
                .i(nr as i64)
                .i(pick(&mut g, &[0, 1]));
            one.i(4);
            if !try_op(&mut st, &mut p, one) {
                continue;
            }
            if g.coin(50) && st.f.refactor_info_.pivot_row.len() as HighsInt >= nr {
                // Refactorization of a large kernel from a permuted basis.
                let mut b = st.basic_index.clone();
                for k in (1..b.len()).rev() {
                    let j = g.below(k as u64 + 1) as usize;
                    b.swap(k, j);
                }
                let mut one = Prog::default();
                one.i(1).vi(&b).i(5).i(1).i(4);
                try_op(&mut st, &mut p, one);
            }
            for _ in 0..10 + g.below(20) {
                gen_factor_op(&mut g, &mut st, &mut p);
            }
            check("factor instance", round * 1000 + case as u64, 2, &p, |p| run_factor(p, false));
            t.cases += 1;
        }
    }
    report(&t, "HFactor on the instance models");
}

/// Deterministic programs: a build that times out in the kernel (time
/// limit 0, a tridiagonal matrix of 150 rows, so the check at Markowitz
/// step 100 fires) followed by the kernel and LU reports.
#[test]
fn factor_edges_match() {
    let mut t = Tally::default();
    let n: HighsInt = 150;
    let mut start = vec![0 as HighsInt];
    let mut index = Vec::new();
    let mut value = Vec::new();
    for c in 0..n {
        for r in [c - 1, c, c + 1] {
            if r >= 0 && r < n {
                index.push(r);
                value.push(if r == c { 2.0 } else { 1.0 });
            }
        }
        start.push(index.len() as HighsInt);
    }
    let basic: Vec<HighsInt> = (0..n).collect();
    for (case, threshold) in [0.5, 0.1].into_iter().enumerate() {
        let mut p = Prog::default();
        p.i(0).i(n as i64).i(n as i64).vi(&start).vi(&index).vd(&value);
        p.i(1).vi(&basic);
        p.i(2).i(0).d(threshold).d(1e-10).i(0).i(0).i(1).i(K_UPDATE_METHOD_FT as i64).i(n as i64).i(0);
        p.i(15).d(0.0);
        p.i(4);
        p.i(22);
        p.i(21).i(3).i(0);
        check("factor edges (timeout)", case as u64, 2, &p, |p| run_factor(p, false));
        t.cases += 1;
    }
    // Refactorization with Markowitz pivots only: a dense first column,
    // then a column with entries in rows 1, 50 and 70, whose FtranL is
    // hyper-sparse (the running density is still 0.05) and lists the rows
    // in a different order from the sparse solve.
    let n: HighsInt = 100;
    let mut start = vec![0 as HighsInt];
    let mut index = Vec::new();
    let mut value = Vec::new();
    for c in 0..n {
        let rows: Vec<HighsInt> = match c {
            0 => (0..n).collect(),
            1 => vec![1, 50, 70],
            _ => vec![c],
        };
        for r in rows {
            index.push(r);
            value.push(if r == c { 4.0 } else { 0.5 + (r % 7) as f64 });
        }
        start.push(index.len() as HighsInt);
    }
    let basic: Vec<HighsInt> = (0..n).collect();
    let mut p = Prog::default();
    p.i(0).i(n as i64).i(n as i64).vi(&start).vi(&index).vd(&value);
    p.i(1).vi(&basic);
    p.i(2).i(0).d(0.1).d(1e-10).i(0).i(0).i(1).i(K_UPDATE_METHOD_FT as i64).i(n as i64).i(0);
    p.i(25).i(1).vi(&basic).vi(&basic).vi(&vec![4i64; n as usize]).d(123.0);
    p.i(4);
    check("factor edges (Markowitz refactorization)", 2, 2, &p, |p| run_factor(p, false));
    t.cases += 1;
    // A long FT update chain on a dense matrix from the logical basis: the
    // stored U columns are dense, so UR rows run out of their initial space
    // (5 entries each) and are moved to the end (updateFT's row move). A UR
    // row holds at most num_row - 1 entries, so this needs more than 6
    // rows, and pivots that replace logicals first.
    let (nr, nc): (HighsInt, HighsInt) = (10, 24);
    let mut start = vec![0 as HighsInt];
    let mut index = Vec::new();
    let mut value = Vec::new();
    for c in 0..nc {
        for r in 0..nr {
            index.push(r);
            value.push(1.0 + ((r * 7 + c * 3) % 11) as f64 / 4.0);
        }
        start.push(index.len() as HighsInt);
    }
    let mut g = Gen::new(0x7572_6d76);
    for (case, (density_ftran, density_btran)) in [(1.0, 1.0), (0.0, 0.0)].into_iter().enumerate() {
        let mut st = FState::new();
        let mut p = Prog::default();
        let mut one = Prog::default();
        one.i(0).i(nc as i64).i(nr as i64).vi(&start).vi(&index).vd(&value);
        one.i(1).vi(&(nc..nc + nr).collect::<Vec<HighsInt>>());
        one.i(2).i(0).d(0.1).d(1e-10).i(0).i(0).i(1).i(K_UPDATE_METHOD_FT as i64).i(nr as i64).i(0);
        one.i(4);
        assert!(try_op(&mut st, &mut p, one));
        for q in 0..nc {
            if st.basic_index.contains(&q) {
                continue;
            }
            let (ix, v) = column(&st, q);
            let mut a = Prog::default();
            load_reg(&mut g, &mut a, 0, nr, &ix, &v, true);
            a.i(7).i(0).d(density_ftran);
            assert!(try_op(&mut st, &mut p, a));
            // The first row with a sound pivot whose basic variable is a
            // logical, else the largest pivot.
            let aq = &st.reg[0];
            let sound = |i: HighsInt| aq.array[i as usize].abs() > 1e-2;
            let row = match (0..nr).find(|&i| sound(i) && st.basic_index[i as usize] >= nc) {
                Some(i) => i,
                None => (0..nr).fold(0, |b, i| if aq.array[i as usize].abs() > aq.array[b as usize].abs() { i } else { b }),
            };
            let mut b = Prog::default();
            load_reg(&mut g, &mut b, 1, nr, &[row], &[1.0], true);
            b.i(8).i(1).d(density_btran);
            b.i(11).i(0).i(1).i(row as i64).i(0);
            b.i(13).i(row as i64).i(q as i64);
            assert!(try_op(&mut st, &mut p, b));
        }
        check("factor edges (UR row moves)", 3 + case as u64, 1, &p, |p| run_factor(p, true));
        t.cases += 1;
    }
    report(&t, "HFactor edges");
}

// ---------------------------------------------------------------------
// Program 3: HSimplexNla

#[derive(Clone)]
struct NState {
    lp: HighsLp,
    fmat: HighsSparseMatrix,
    use_lp_matrix: bool,
    basic_index: Vec<HighsInt>,
    nla: HSimplexNla,
    reg: Vec<HVector>,
    opt: Option<HighsOptions>,
    // Generator bookkeeping.
    valid: bool,
}

impl NState {
    fn new() -> Self {
        let mut reg = vec![HVector::default(); 8];
        for v in reg.iter_mut() {
            v.setup(0);
        }
        NState {
            lp: HighsLp::new(),
            fmat: HighsSparseMatrix::new(),
            use_lp_matrix: true,
            basic_index: Vec::new(),
            nla: HSimplexNla::new(),
            reg,
            opt: None,
            valid: false,
        }
    }
}

fn step_nla(st: &mut NState, r: &mut Reader, o: &mut Dump, opt0: &HighsOptions, dump_every: bool) {
    if st.opt.is_none() {
        st.opt = Some(opt0.clone());
    }
    let op = r.i();
    o.i("op", op);
    NLA_PENDING.with(|q| q.borrow_mut()[op as usize] += 1);
    let NState { lp, fmat, use_lp_matrix, basic_index, nla, reg, opt, valid } = st;
    let opt = opt.as_mut().unwrap();
    let fm = if *use_lp_matrix { FactorMatrix::of(&lp.a_matrix_) } else { FactorMatrix::of(fmat) };
    match op {
        0 => {
            let mut l = HighsLp::new();
            l.num_col_ = hint(r);
            l.num_row_ = hint(r);
            l.a_matrix_.format_ = MatrixFormat::Colwise;
            l.a_matrix_.num_col_ = l.num_col_;
            l.a_matrix_.num_row_ = l.num_row_;
            l.a_matrix_.start_ = r.vi();
            l.a_matrix_.index_ = r.vi();
            l.a_matrix_.value_ = r.vd();
            l.scale_.has_scaling = r.i() != 0;
            l.scale_.num_col = l.num_col_;
            l.scale_.num_row = l.num_row_;
            l.scale_.col = r.vd();
            l.scale_.row = r.vd();
            l.is_scaled_ = r.i() != 0;
            l.col_cost_ = vec![1.0; l.num_col_ as usize];
            l.col_lower_ = vec![0.0; l.num_col_ as usize];
            l.col_upper_ = vec![1.0; l.num_col_ as usize];
            l.row_lower_ = vec![-1.0; l.num_row_ as usize];
            l.row_upper_ = vec![1.0; l.num_row_ as usize];
            let mut f = l.a_matrix_.clone();
            if l.scale_.has_scaling {
                f.apply_scale(&l.scale_);
            }
            *lp = l;
            *fmat = f;
        }
        1 => *basic_index = r.vi(),
        2 => *use_lp_matrix = r.i() != 0,
        3 => {
            let pt = r.d();
            nla.setup(lp, opt, fm, pt);
            *valid = false;
        }
        4 => {
            let rd = nla.invert(fm, basic_index, None);
            o.i("invert", rd as i64);
            o.vi("basic_index", basic_index);
            *valid = rd >= 0;
        }
        5 => {
            let k = r.i() as usize;
            let size = hint(r);
            let mode = r.i();
            let v = &mut reg[k];
            v.setup(size);
            if mode == 0 {
                let a = r.vd();
                for (j, x) in a.into_iter().enumerate() {
                    v.array[j] = x;
                }
                v.count = -1;
            } else {
                let ix: Vec<HighsInt> = r.vi();
                let a = r.vd();
                v.count = 0;
                for (j, &i) in ix.iter().enumerate() {
                    v.array[i as usize] = a[j];
                    v.index[v.count as usize] = i;
                    v.count += 1;
                }
            }
            v.pack_flag = r.i() != 0;
        }
        6..=9 => {
            let k = r.i() as usize;
            let d = r.d();
            match op {
                6 => nla.ftran(lp, basic_index, &mut reg[k], d, None),
                7 => nla.btran(lp, basic_index, &mut reg[k], d, None),
                8 => nla.ftran_in_scaled_space(&mut reg[k], d, None),
                _ => nla.btran_in_scaled_space(&mut reg[k], d, None),
            }
            dump_hvector(o, "reg", &reg[k]);
        }
        10 => {
            let a = r.i() as usize;
            let b = r.i() as usize;
            let row = hint(r);
            let mut h = hint(r);
            nla.update(lp, &reg[a], &reg[b], row, &mut h, fm, basic_index);
            o.i("hint", h as i64);
        }
        11 => {
            let a = r.i() as usize;
            let b = r.i() as usize;
            let var_in = hint(r);
            let row_out = hint(r);
            let mut aq = std::mem::take(&mut reg[a]);
            let mut ep = std::mem::take(&mut reg[b]);
            nla.transform_for_update(lp, basic_index, &mut aq, &mut ep, var_in, row_out);
            reg[a] = aq;
            reg[b] = ep;
            dump_hvector(o, "aq", &reg[a]);
            dump_hvector(o, "ep", &reg[b]);
        }
        12 => {
            let row = hint(r);
            let k = r.i() as usize;
            o.d("rowEp2Norm", nla.row_ep_2norm_in_scaled_space(lp, basic_index, row, &reg[k]));
        }
        13 => {
            let kind = r.i();
            let a = hint(r);
            match kind {
                0 => o.d("variableScaleFactor", nla.variable_scale_factor(lp, a)),
                1 => o.d("basicColScaleFactor", nla.basic_col_scale_factor(lp, basic_index, a)),
                _ => {
                    let k = r.i() as usize;
                    let row = hint(r);
                    o.d("pivotInScaledSpace", nla.pivot_in_scaled_space(lp, basic_index, &reg[k], a, row));
                }
            }
        }
        14 => nla.set_pivot_threshold(r.d()),
        15 => {
            let kind = r.i();
            let k = r.i() as usize;
            match kind {
                0 => nla.apply_basis_matrix_row_scale(lp, &mut reg[k]),
                1 => nla.apply_basis_matrix_col_scale(lp, basic_index, &mut reg[k]),
                _ => nla.unapply_basis_matrix_row_scale(lp, &mut reg[k]),
            }
            dump_hvector(o, "reg", &reg[k]);
        }
        16 => {
            let nr = hint(r);
            nla.update_.setup(nr, r.d());
        }
        17 => nla.update_.clear(),
        18 => nla.put_invert(),
        19 => nla.get_invert(),
        20 => nla.simplex_iterate_.clear(),
        21 => {
            let kind = r.i();
            let msg = String::from_utf8(r.s()).unwrap();
            let force = r.i() != 0;
            if kind == 3 {
                let num_index = hint(r);
                let values = r.vd();
                let index: Vec<HighsInt> = r.vi();
                nla.report_vector(lp, &msg, num_index, &values, &index, force);
            } else {
                let offset = hint(r);
                let k = r.i() as usize;
                match kind {
                    0 => nla.report_array(lp, &msg, offset, &reg[k], force),
                    1 => nla.report_array_sparse(lp, &msg, offset, &reg[k], force),
                    _ => nla.report_pack_value(lp, &msg, &reg[k], force),
                }
            }
        }
        22 => nla.report_ = r.i() != 0,
        23 => {
            let msg = String::from_utf8(r.s()).unwrap();
            let alt = hint(r);
            o.i("debugCheckInvert", nla.debug_check_invert(lp, basic_index, opt, &msg, alt) as i64);
        }
        24 => {
            let msg = String::from_utf8(r.s()).unwrap();
            o.i("debugCheckData", nla.debug_check_data(lp, fm, opt, &msg) as i64);
        }
        25 => {
            opt.highs_debug_level = hint(r);
            opt.log_dev_level.set(hint(r));
            opt.factor_pivot_tolerance = r.d();
        }
        26 => nla.set_lp_and_scale_pointers(lp),
        27 => lp.is_scaled_ = r.i() != 0,
        28 => {
            let with = r.i() != 0;
            nla.set_pointers(lp, with);
        }
        29 => nla.clear(),
        30 => nla.add_cols(lp),
        31 => {
            let count = hint(r);
            let dim = hint(r);
            let (use_indices, to_entry) = nla.sparse_loop_style(count, dim);
            o.i("use_indices", use_indices as i64);
            o.i("to_entry", to_entry as i64);
        }
        32 => {
            let k = r.i() as usize;
            nla.update_.ftran(&mut reg[k]);
            dump_hvector(o, "reg", &reg[k]);
        }
        33 => {
            let k = r.i() as usize;
            nla.update_.btran(&mut reg[k]);
            dump_hvector(o, "reg", &reg[k]);
        }
        34 => {
            let k = hint(r);
            lp.num_row_ += k;
            lp.a_matrix_.num_row_ = lp.num_row_;
            lp.a_matrix_.start_ = r.vi();
            lp.a_matrix_.index_ = r.vi();
            lp.a_matrix_.value_ = r.vd();
            lp.scale_.num_row = lp.num_row_;
            lp.scale_.row = r.vd();
            lp.row_lower_ = vec![-1.0; lp.num_row_ as usize];
            lp.row_upper_ = vec![1.0; lp.num_row_ as usize];
            *fmat = lp.a_matrix_.clone();
            if lp.scale_.has_scaling {
                fmat.apply_scale(&lp.scale_);
            }
            for i in 0..k {
                basic_index.push(lp.num_col_ + lp.num_row_ - k + i);
            }
            let mut ar = HighsSparseMatrix::new();
            ar.format_ = MatrixFormat::Rowwise;
            ar.num_row_ = k;
            ar.num_col_ = lp.num_col_;
            ar.start_ = r.vi();
            ar.index_ = r.vi();
            ar.value_ = r.vd();
            nla.add_rows(lp, basic_index, &ar);
        }
        _ => unreachable!("op {op}"),
    }
    if dump_every || !r.more() {
        dump_nla(o, &st.nla);
        o.vi("st.basic_index", &st.basic_index);
    }
}

fn run_nla(p: &Prog, opt: &HighsOptions, dump_every: bool) -> Dump {
    let mut st = NState::new();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_nla(&mut st, &mut r, &mut o, opt, dump_every);
    }
    o
}

fn shadow_nla(st: &mut NState, one: &Prog, opt: &HighsOptions) -> bool {
    NLA_PENDING.with(|q| q.borrow_mut().iter_mut().for_each(|x| *x = 0));
    let saved = st.clone();
    let (_, notes) = ub::capture(|| {
        capture_printf(|| {
            let mut r = Reader::new(one);
            while r.more() {
                step_nla(st, &mut r, &mut Dump::default(), opt, false);
            }
        })
    });
    if notes.is_empty() {
        true
    } else {
        *st = saved;
        false
    }
}

thread_local! {
    static NLA_OPS: RefCell<Vec<u64>> = RefCell::new(vec![0; 35]);
    static NLA_PENDING: RefCell<Vec<u64>> = RefCell::new(vec![0; 35]);
}

fn try_nla(st: &mut NState, p: &mut Prog, one: Prog, opt: &HighsOptions) -> bool {
    if shadow_nla(st, &one, opt) {
        NLA_PENDING.with(|q| {
            NLA_OPS.with(|c| {
                for (a, b) in c.borrow_mut().iter_mut().zip(q.borrow().iter()) {
                    *a += b;
                }
            })
        });
        p.ia.extend_from_slice(&one.ia);
        p.da.extend_from_slice(&one.da);
        p.sa.extend_from_slice(&one.sa);
        true
    } else {
        false
    }
}

fn scale_value(g: &mut Gen) -> f64 {
    pick(g, &[0.5, 2.0, 4.0, 0.25, 1.0, 3.0, 0.125, 1.5])
}

/// Column `q` of `[A I]` of the LP.
fn lp_column(lp: &HighsLp, q: HighsInt) -> (Vec<HighsInt>, Vec<f64>) {
    if q >= lp.num_col_ {
        (vec![q - lp.num_col_], vec![1.0])
    } else {
        let m = &lp.a_matrix_;
        let (s, e) = (m.start_[q as usize] as usize, m.start_[q as usize + 1] as usize);
        (m.index_[s..e].to_vec(), m.value_[s..e].to_vec())
    }
}

/// Rows appended to the LP: the new column-wise matrix, the row scales,
/// and the new rows' row-wise matrix as the simplex solver passes it,
/// scaled when the LP's scaling is in use.
fn nla_add_rows(g: &mut Gen, st: &NState, one: &mut Prog) {
    let lp = &st.lp;
    let (nc, nr) = (lp.num_col_, lp.num_row_);
    let k = 1 + g.below(3) as HighsInt;
    let mut rows: Vec<Vec<(HighsInt, f64)>> = Vec::new();
    for _ in 0..k {
        let mut row = Vec::new();
        for j in 0..nc {
            if g.coin(30) {
                row.push((j, m_value(g)));
            }
        }
        rows.push(row);
    }
    let new_row_scale: Vec<f64> = (0..k).map(|_| scale_value(g)).collect();
    let m = &lp.a_matrix_;
    let (mut start, mut index, mut value) = (vec![0 as HighsInt], Vec::new(), Vec::new());
    for j in 0..nc {
        for el in m.start_[j as usize]..m.start_[j as usize + 1] {
            index.push(m.index_[el as usize]);
            value.push(m.value_[el as usize]);
        }
        for (i, row) in rows.iter().enumerate() {
            for &(c, v) in row {
                if c == j {
                    index.push(nr + i as HighsInt);
                    value.push(v);
                }
            }
        }
        start.push(index.len() as HighsInt);
    }
    let mut row_scale = lp.scale_.row.clone();
    row_scale.extend_from_slice(&new_row_scale);
    let (mut ar_start, mut ar_index, mut ar_value) = (vec![0 as HighsInt], Vec::new(), Vec::new());
    for (i, row) in rows.iter().enumerate() {
        for &(c, v) in row {
            ar_index.push(c);
            ar_value.push(if st.nla.scale_set { v * lp.scale_.col[c as usize] * new_row_scale[i] } else { v });
        }
        ar_start.push(ar_index.len() as HighsInt);
    }
    one.i(34).i(k as i64).vi(&start).vi(&index).vd(&value).vd(&row_scale).vi(&ar_start).vi(&ar_index).vd(&ar_value);
}

/// An update: FTRAN of the entering column, BTRAN of the unit vector of
/// the leaving row, the scaled values transformed, then the update and
/// the basis change.
fn nla_update(g: &mut Gen, st: &mut NState, p: &mut Prog, opt: &HighsOptions) -> bool {
    let nr = st.lp.num_row_;
    let n = (st.lp.num_col_ + nr) as usize;
    let mut is_basic = vec![false; n];
    for &b in &st.basic_index {
        if (b as usize) < n {
            is_basic[b as usize] = true;
        }
    }
    let nonbasic: Vec<HighsInt> = (0..n as HighsInt).filter(|&v| !is_basic[v as usize]).collect();
    if nonbasic.is_empty() {
        return false;
    }
    let q = pick(g, &nonbasic);
    let (ix, v) = lp_column(&st.lp, q);
    if ix.is_empty() {
        return false;
    }
    let mut a = Prog::default();
    a.i(5).i(0).i(nr as i64).i(1).vi(&ix).vd(&v).i(1);
    a.i(6).i(0).d(density(g));
    if !try_nla(st, p, a, opt) {
        return false;
    }
    // Mostly a sound pivot; sometimes any listed row, tiny or zero pivots
    // included.
    let rows: Vec<HighsInt> = if g.coin(10) {
        let c = &st.reg[0];
        c.index[..c.count.max(0) as usize].to_vec()
    } else {
        (0..nr).filter(|&i| st.reg[0].array[i as usize].abs() > 1e-3).collect()
    };
    if rows.is_empty() {
        return false;
    }
    let row = pick(g, &rows);
    let mut one = Prog::default();
    one.i(5).i(1).i(nr as i64).i(1).vi(&[row]).vd(&[1.0]).i(1);
    one.i(7).i(1).d(density(g));
    one.i(11).i(0).i(1).i(q as i64).i(row as i64);
    if g.coin(20) {
        one.i(12).i(row as i64).i(1);
        one.i(13).i(2).i(q as i64).i(0).i(row as i64);
    }
    one.i(10).i(0).i(1).i(row as i64).i(0);
    let mut b = st.basic_index.clone();
    b[row as usize] = q;
    one.i(1).vi(&b);
    try_nla(st, p, one, opt)
}

fn gen_nla_program(g: &mut Gen, opt: &HighsOptions) -> Prog {
    let mut st = NState::new();
    let mut p = Prog::default();
    let nr = 1 + g.below(10) as HighsInt;
    let nc = g.below(10) as HighsInt;
    let (s, i, v) = gen_matrix(g, nc, nr);
    let has_scaling = g.coin(60);
    let col: Vec<f64> = (0..nc).map(|_| scale_value(g)).collect();
    let row: Vec<f64> = (0..nr).map(|_| scale_value(g)).collect();
    let is_scaled = g.coin(25);
    let scale_set = has_scaling && !is_scaled;
    let basic = gen_basic(g, nc, nr, nr);
    let use_lp = if g.coin(10) { scale_set } else { !scale_set };
    let mut one = Prog::default();
    one.i(0).i(nc as i64).i(nr as i64).vi(&s).vi(&i).vd(&v).i(has_scaling as i64).vd(&col).vd(&row).i(is_scaled as i64);
    one.i(1).vi(&basic);
    one.i(2).i(use_lp as i64);
    one.i(25).i(pick(g, &[0, 0, 1, 2, 3])).i(pick(g, &[0, 1, 2, 3])).d(pick(g, &[1e-10, 1e-10, 0.0, 1e-3]));
    one.i(3).d(pick(g, &[0.1, 0.1, 0.5, 8e-4]));
    one.i(4);
    if !try_nla(&mut st, &mut p, one, opt) {
        return Prog::default();
    }
    for _ in 0..g.below(30) {
        let nr = st.lp.num_row_;
        let mut one = Prog::default();
        match g.below(22) {
            0..=3 if st.valid => {
                let (ix, v) = rhs(g, nr);
                one.i(5).i(2).i(nr as i64).i(1).vi(&ix).vd(&v).i(g.coin(30) as i64);
                one.i(pick(g, &[6, 7, 8, 9])).i(2).d(density(g));
            }
            4..=7 if st.valid => {
                nla_update(g, &mut st, &mut p, opt);
                continue;
            }
            8 if st.valid => {
                // Product form: set up, then FTRAN and BTRAN through it.
                if !st.nla.update_.valid_ || g.coin(10) {
                    one.i(16).i(nr as i64).d(density(g));
                } else {
                    let (ix, v) = rhs(g, nr);
                    one.i(5).i(3).i(nr as i64).i(1).vi(&ix).vd(&v).i(0);
                    one.i(if g.coin(50) { 32 } else { 33 }).i(3);
                }
            }
            9 => {
                one.i(pick(g, &[17, 18, 19, 20]));
                // A stored invert is for the rows it was taken with
                // (getInvert after addRows reads past it in the original).
                let it = &st.nla.simplex_iterate_;
                if one.ia[0] == 19 && (!it.valid_ || it.invert_.l_pivot_index.len() != nr as usize) {
                    continue;
                }
            }
            10 => {
                let mut k = g.below(3) as i64;
                if k == 2 && st.reg[0].size != nr {
                    k = 0;
                }
                one.i(13).i(k).i(if k == 1 { g.below(nr as u64) as i64 } else { g.below((st.lp.num_col_ + nr) as u64) as i64 });
                if k == 2 {
                    one.i(0).i(g.below(nr as u64) as i64);
                }
            }
            11 if st.valid => {
                let (ix, v) = rhs(g, nr);
                one.i(5).i(4).i(nr as i64).i(if g.coin(30) { 0 } else { 1 });
                if one.ia[3] == 0 {
                    let mut dense = vec![0.0; nr as usize];
                    for (j, &i) in ix.iter().enumerate() {
                        dense[i as usize] = v[j];
                    }
                    one.vd(&dense);
                } else {
                    one.vi(&ix).vd(&v);
                }
                one.i(0);
                one.i(15).i(g.below(3) as i64).i(4);
                if g.coin(30) {
                    one.i(12).i(g.below(nr as u64) as i64).i(4);
                }
            }
            12 => {
                let kind = g.below(4) as i64;
                let msg: &[u8] = pick(g, &[b"msg".as_slice(), b"Check col".as_slice(), b"".as_slice()]);
                one.i(21).i(kind).s(msg).i(g.coin(70) as i64);
                if kind == 3 {
                    let k0 = g.below(30) as HighsInt;
                    let k = pick(g, &[k0, k0, 24, 25, 26]);
                    let values: Vec<f64> = (0..k).map(|_| m_value(g)).collect();
                    let index: Vec<HighsInt> = (0..k).map(|_| g.below(nr as u64) as HighsInt).collect();
                    one.i(pick(g, &[k, k, 0, -1]) as i64).vd(&values).vi(&index);
                } else {
                    // A register of the LP's size: the packed FTRAN result
                    // of the last update, or a fresh one.
                    let k = if st.reg[0].size == nr && g.coin(50) {
                        0
                    } else {
                        let (ix, v) = rhs(g, nr);
                        let mut pre = Prog::default();
                        pre.i(5).i(5).i(nr as i64).i(1).vi(&ix).vd(&v).i(0);
                        try_nla(&mut st, &mut p, pre, opt);
                        5
                    };
                    one.i(pick(g, &[0, 0, 3])).i(k);
                }
            }
            13 => {
                one.i(22).i(g.coin(30) as i64);
            }
            14 if st.valid => {
                one.i(23).s(b"check").i(pick(g, &[-1, 1, 2, 3]));
            }
            15 => {
                one.i(24).s(b"data");
            }
            16 => {
                one.i(25).i(pick(g, &[0, 1, 2, 3])).i(pick(g, &[0, 1, 2, 3])).d(1e-10);
            }
            17 => {
                one.i(27).i(g.coin(50) as i64);
                one.i(pick(g, &[26, 28]));
                if one.ia[2] == 28 {
                    one.i(g.coin(50) as i64);
                }
            }
            18 if g.coin(15) => {
                // Set up again (the factor is then unbuilt until invert).
                one.i(3).d(pick(g, &[0.1, 0.5]));
                if g.coin(70) {
                    one.i(4);
                }
            }
            18 => {
                one.i(pick(g, &[29, 30, 14]));
                if one.ia[0] == 14 {
                    one.d(pick(g, &[0.1, 7e-4, 0.5]));
                }
            }
            19 => {
                one.i(31).i(pick(g, &[-1, 0, 3, 10])).i(pick(g, &[0, 5, 10, 30]));
            }
            20 if st.valid && g.coin(50) => {
                nla_add_rows(g, &st, &mut one);
            }
            _ => {
                one.i(4);
            }
        }
        try_nla(&mut st, &mut p, one, opt);
    }
    p
}

#[test]
fn nla_operations_match() {
    let mut g = Gen::new(0x6e6c_6120);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, 1);
    for case in 0..n(1500) {
        let p = gen_nla_program(&mut g, &gen_opt);
        if p.ia.is_empty() {
            continue;
        }
        let dev = pick(&mut g, &[0, 1, 2]);
        check_opt("nla", case, 3, &p, dev, |p, opt| run_nla(p, opt, true));
        t.cases += 1;
    }
    if std::env::var("HIGHS_ORACLE_OPS").is_ok() {
        NLA_OPS.with(|c| eprintln!("    ops: {:?}", c.borrow()));
    }
    report(&t, "HSimplexNla");
}

#[test]
fn nla_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(0x6e6c_6169);
    let mut t = Tally::default();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, 0);
    for round in 0..scale() {
        for (case, f) in files.iter().enumerate() {
            let path = f.to_str().unwrap().as_bytes().to_vec();
            let mut model = HighsModel::default();
            let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else { continue };
            let _ = reader.read_model_from_file(&quiet, &path, &mut model);
            let mut lp = model.lp_;
            lp.set_matrix_dimensions();
            lp.a_matrix_.ensure_colwise();
            let (nc, nr) = (lp.num_col_, lp.num_row_);
            if nr == 0 || lp.a_matrix_.start_.len() != nc as usize + 1 {
                continue;
            }
            let m = &lp.a_matrix_;
            let share = pick(&mut g, &[0.3, 0.6, 0.9, 1.0]);
            let want = ((nr as f64 * share) as HighsInt).min(nc);
            let mut cols: Vec<HighsInt> = (0..nc).collect();
            for k in 0..want as usize {
                let j = k + g.below((nc as usize - k) as u64) as usize;
                cols.swap(k, j);
            }
            let mut basic: Vec<HighsInt> = cols[..want as usize].to_vec();
            let mut rows: Vec<HighsInt> = (0..nr).collect();
            for k in 0..(nr - want) as usize {
                let j = k + g.below((nr as usize - k) as u64) as usize;
                rows.swap(k, j);
                basic.push(nc + rows[k]);
            }
            let has_scaling = g.coin(60);
            let col: Vec<f64> = (0..nc).map(|_| scale_value(&mut g)).collect();
            let row: Vec<f64> = (0..nr).map(|_| scale_value(&mut g)).collect();
            let mut st = NState::new();
            let mut p = Prog::default();
            let mut one = Prog::default();
            one.i(0).i(nc as i64).i(nr as i64).vi(&m.start_).vi(&m.index_).vd(&m.value_).i(has_scaling as i64).vd(&col).vd(&row).i(0);
            one.i(1).vi(&basic);
            one.i(2).i(!has_scaling as i64);
            one.i(3).d(pick(&mut g, &[0.1, 0.1, 0.5, 8e-4]));
            one.i(4);
            if !try_nla(&mut st, &mut p, one, &gen_opt) {
                continue;
            }
            for _ in 0..1 + g.below(3) {
                if g.coin(30) {
                    let mut one = Prog::default();
                    one.i(16).i(nr as i64).d(density(&mut g));
                    try_nla(&mut st, &mut p, one, &gen_opt);
                }
                for _ in 0..g.below(if st.nla.update_.valid_ { 70 } else { 25 }) {
                    nla_update(&mut g, &mut st, &mut p, &gen_opt);
                }
                if g.coin(30) || (20..30).contains(&nr) {
                    let mut one = Prog::default();
                    one.i(25).i(pick(&mut g, &[1, 2])).i(pick(&mut g, &[0, 2])).d(1e-10);
                    one.i(23).s(b"inst").i(-1);
                    one.i(25).i(0).i(0).d(1e-10);
                    try_nla(&mut st, &mut p, one, &gen_opt);
                }
                let mut one = Prog::default();
                one.i(4);
                try_nla(&mut st, &mut p, one, &gen_opt);
            }
            if st.valid {
                let (ix, v) = rhs(&mut g, nr);
                let mut one = Prog::default();
                one.i(5).i(2).i(nr as i64).i(1).vi(&ix).vd(&v).i(0);
                one.i(pick(&mut g, &[6, 7])).i(2).d(density(&mut g));
                try_nla(&mut st, &mut p, one, &gen_opt);
            }
            check_opt("nla instance", round as u64 * 1000 + case as u64, 4, &p, 0, |p, opt| run_nla(p, opt, false));
            t.cases += 1;
        }
    }
    report(&t, "HSimplexNla on instances");
}

/// Cases the generator reaches too rarely: set-up after `report_` was set,
/// `reportVector` at exactly the item limit, the basis listing of
/// `debugCheckInvert` (fewer than 20 rows, log-dev level 2) with 25 rows,
/// and FT updates that make the representation unstable, so that the
/// last check of `debugCheckInvert` sees a "Large" residual.
#[test]
fn nla_edges_match() {
    let mut t = Tally::default();
    let lp2 = |one: &mut Prog, eps: f64| {
        one.i(0).i(2).i(2).vi(&[0, 2, 4]).vi(&[0, 1, 0, 1]).vd(&[eps, 1.0, 1.0, 1.0]).i(0).vd(&[1.0, 1.0]).vd(&[1.0, 1.0]).i(0);
        one.i(1).vi(&[2, 3]);
        one.i(2).i(1);
        one.i(25).i(0).i(0).d(1e-10);
        one.i(3).d(0.1);
        one.i(4);
    };
    // Set-up after report_ was set; reportVector at 25 items.
    let mut p = Prog::default();
    lp2(&mut p, 0.5);
    p.i(22).i(1);
    p.i(3).d(0.1);
    let values: Vec<f64> = (0..25).map(|i| 0.5 + i as f64).collect();
    let index: Vec<HighsInt> = (0..25).map(|i| i % 2).collect();
    p.i(21).i(3).s(b"vec").i(1).i(25).vd(&values).vi(&index);
    check_opt("nla edge", 0, 3, &p, 0, |p, opt| run_nla(p, opt, true));
    t.cases += 1;
    // The basis listing with 25 rows (all logicals).
    let mut p = Prog::default();
    let z: Vec<HighsInt> = vec![0];
    p.i(0).i(0).i(25).vi(&z).vi::<HighsInt>(&[]).vd(&[]).i(0).vd(&[]).vd(&vec![1.0; 25]).i(0);
    p.i(1).vi(&(0..25).collect::<Vec<HighsInt>>());
    p.i(2).i(1);
    p.i(25).i(2).i(2).d(1e-10);
    p.i(3).d(0.1);
    p.i(4);
    p.i(23).s(b"basis").i(-1);
    check_opt("nla edge", 1, 3, &p, 2, |p, opt| run_nla(p, opt, true));
    t.cases += 1;
    // Unstable updates: from the logical basis, column [eps, 1] enters at
    // row 0, then [1, 1] at row 1.
    for (case, eps) in [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11].into_iter().enumerate() {
        let mut p = Prog::default();
        lp2(&mut p, eps);
        for (q, col, row, basic) in [(0i64, [eps, 1.0], 0i64, [0, 3]), (1, [1.0, 1.0], 1, [0, 1])] {
            p.i(5).i(0).i(2).i(1).vi(&[0, 1]).vd(&col).i(1);
            p.i(6).i(0).d(1.0);
            p.i(5).i(1).i(2).i(1).vi(&[row as HighsInt]).vd(&[1.0]).i(1);
            p.i(7).i(1).d(1.0);
            p.i(11).i(0).i(1).i(q).i(row);
            p.i(10).i(0).i(1).i(row).i(0);
            p.i(1).vi(&basic);
        }
        p.i(23).s(b"unstable").i(2);
        p.i(23).s(b"unstable").i(3);
        check_opt("nla edge", 2 + case as u64, 3, &p, 1, |p, opt| run_nla(p, opt, true));
        t.cases += 1;
    }
    report(&t, "HSimplexNla edges");
}
