//! Phase 5 equivalence gate: the LP and model utilities and the rest of the
//! data model, against the reference library.
//!
//! Each test builds programs: streams of operations with their arguments.
//! The shim (`shim/phase5.cpp`) runs a program with the reference library,
//! the functions below run it with the port, and the two dumps (every
//! field, doubles bit for bit), logs and `printf` outputs must be equal.
//! Programs are generated op by op against the port's own state, so that
//! every operation stays inside its domain (the original's preconditions,
//! often only `assert`s).

use highs_oracle::dump::{dump_matrix, first_diff, Dump};
use highs_oracle::ffi5::{run, Prog, Reader};
use highs_oracle::{Gen, Tally, NAN_PAYLOAD_DIFFS};
use highs_rust::cxx::printf::capture_printf;
use highs_rust::lp_data::hconst::{HighsLogType, MatrixFormat};
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::lp_data::hstruct::HighsScale;
use highs_rust::util::highs_cdouble::HighsCDouble;
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_matrix_utils as mu;
use highs_rust::util::highs_sparse_matrix::HighsSparseMatrix;
use highs_rust::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use highs_rust::util::highs_utils as hu;
use highs_rust::util::hvector::{HVector, HVectorBase, HVectorQuad, Real};
use std::cell::RefCell;
use std::rc::Rc;

fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

fn n(base: u64) -> u64 {
    base * scale()
}

/// The shim captures the log in one global buffer and redirects the
/// process's standard output, so calls must not overlap.
static SHIM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

/// Replaces every 16-digit hex token that encodes a NaN with "nan", and every
/// printed NaN (`nan`, `-nan`, `+nan`, `NAN`, ... with the blanks that pad it)
/// with "nan": NaN is compared as a class (H17). A computed NaN gets its sign
/// from the operand order the compiler picks for a commutative operation, and
/// `%g` prints that sign. (Decimal integers cannot look like a NaN pattern.)
fn nan_class(d: &[u8]) -> Vec<u8> {
    string_lengths_dropped(&printed_nan_class(&hex_nan_class(d)))
}

/// Replaces the length of each dumped string, `(123)=`, by `(#)=`: a printed
/// `-nan` is one byte longer than `nan`. The strings are compared in full.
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
            && (d[i..i + 3].eq_ignore_ascii_case(b"nan"))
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

/// Compares the C++ and Rust results of one program.
fn compare(what: &str, case: u64, cpp: &(Vec<u8>, Vec<u8>, Vec<u8>), rust: &(Vec<u8>, Vec<u8>, Vec<u8>)) {
    let parts = ["dump", "log", "stdout"];
    for (k, (a, b)) in [(&cpp.0, &rust.0), (&cpp.1, &rust.1), (&cpp.2, &rust.2)].into_iter().enumerate() {
        if a == b {
            continue;
        }
        let (na, nb) = (nan_class(a), nan_class(b));
        if na == nb {
            NAN_PAYLOAD_DIFFS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if std::env::var("HIGHS_ORACLE_SHOW_NAN").is_ok() {
                eprintln!("{what} case {case}: NaN payloads or signs differ:{}", first_diff(a, b));
            }
            continue;
        }
        if std::env::var("HIGHS_ORACLE_SHOW_PROG").is_ok() {
            eprintln!("--- program: ia {:?}\n    da {:?}\n    sa {:?}", PROG_SHOWN.with(|p| p.borrow().0.clone()), PROG_SHOWN.with(|p| p.borrow().1.clone()), PROG_SHOWN.with(|p| String::from_utf8_lossy(&p.borrow().2).into_owned()));
        }
        if std::env::var("HIGHS_ORACLE_SHOW_DUMPS").is_ok() {
            eprintln!("--- C++ {}:\n{}", parts[k], String::from_utf8_lossy(a).replace('\x1f', "\n"));
            eprintln!("--- Rust {}:\n{}", parts[k], String::from_utf8_lossy(b).replace('\x1f', "\n"));
        }
        panic!("{what} case {case}: {} differs:{}", parts[k], first_diff(&na, &nb));
    }
}

thread_local! {
    /// The program being compared, for `HIGHS_ORACLE_SHOW_PROG`.
    static PROG_SHOWN: RefCell<(Vec<i64>, Vec<f64>, Vec<u8>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Runs a program in both and compares.
fn check(what: &str, case: u64, prog: i32, p: &Prog, dev: i32, rust: impl FnOnce(&Prog, &HighsOptions) -> Dump) {
    if std::env::var("HIGHS_ORACLE_SHOW_PROG").is_ok() {
        PROG_SHOWN.with(|s| *s.borrow_mut() = (p.ia.clone(), p.da.clone(), p.sa.clone()));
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

thread_local! {
    /// Bytes compared per test: dump, log, standard output.
    static VOLUME: RefCell<(u64, u64, u64)> = const { RefCell::new((0, 0, 0)) };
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

fn cd_of(r: &mut Reader) -> HighsCDouble {
    let hi = r.d();
    let lo = r.d();
    HighsCDouble::from_raw_parts(hi, lo)
}

fn put_cd(p: &mut Prog, c: (f64, f64)) {
    p.d(c.0).d(c.1);
}

fn cd_hex(o: &mut Dump, c: &HighsCDouble) {
    let (hi, lo) = c.raw_parts();
    o.hex(hi);
    o.s.push(b':');
    o.hex(lo);
}

fn dcd(o: &mut Dump, k: &str, c: &HighsCDouble) {
    o.key(k);
    o.s.push(b'=');
    cd_hex(o, c);
    o.s.push(b'\n');
}

fn vcd(o: &mut Dump, k: &str, v: &[HighsCDouble]) {
    o.key(k);
    o.s.extend_from_slice(format!("[{}]=", v.len()).as_bytes());
    for c in v {
        cd_hex(o, c);
        o.s.push(b',');
    }
    o.s.push(b'\n');
}

fn b(v: bool) -> i64 {
    v as i64
}

// ------------------------------------------------- 1: index collections --

fn dump_ic(o: &mut Dump, ic: &hu::HighsIndexCollection) {
    o.i("ic.dimension_", ic.dimension_ as i64);
    o.i("ic.is_interval_", b(ic.is_interval_));
    o.i("ic.from_", ic.from_ as i64);
    o.i("ic.to_", ic.to_ as i64);
    o.i("ic.is_set_", b(ic.is_set_));
    o.i("ic.set_num_entries_", ic.set_num_entries_ as i64);
    o.vi("ic.set_", &ic.set_);
    o.i("ic.is_mask_", b(ic.is_mask_));
    o.vi("ic.mask_", &ic.mask_);
}

fn ic_defined(ic: &hu::HighsIndexCollection) -> bool {
    ic.is_interval_ || ic.is_set_ || ic.is_mask_
}

fn ic_ok_quiet(ic: &hu::HighsIndexCollection) -> bool {
    capture_printf(|| hu::index_collection_ok(ic)).0
}

/// One operation of program 1.
fn step_index(ic: &mut hu::HighsIndexCollection, r: &mut Reader, o: &mut Dump) {
    let op = r.i();
    o.i("op", op);
    match op {
        0 => {
            let (from, to, dim) = (hint(r), hint(r), hint(r));
            o.i("rc", hu::create_interval(ic, from, to, dim) as i64);
        }
        1 => {
            let set: Vec<HighsInt> = r.vi();
            let dim = hint(r);
            o.i("rc", hu::create_set(ic, &set, dim) as i64);
        }
        2 => {
            let dim = hint(r);
            let mask: Vec<HighsInt> = r.vi();
            o.i("rc", hu::create_mask(ic, &mask, dim) as i64);
        }
        3 => o.i("ok", b(hu::index_collection_ok(ic))),
        4 => {
            let (from, to) = hu::limits(ic);
            o.i("from", from as i64);
            o.i("to", to as i64);
        }
        5 => o.i("dataSize", hu::data_size(ic) as i64),
        6 => {
            let (from_k, to_k) = hu::limits(ic);
            let (mut out_from, mut out_to, mut in_from, mut in_to, mut cur) = (-9, -9, -9, -1, 0);
            for _k in from_k..=to_k {
                hu::update_out_in_index(ic, &mut out_from, &mut out_to, &mut in_from, &mut in_to, &mut cur);
                o.i("out_from", out_from as i64);
                o.i("out_to", out_to as i64);
                o.i("in_from", in_from as i64);
                o.i("in_to", in_to as i64);
                o.i("cur", cur as i64);
                if in_to >= ic.dimension_ - 1 {
                    break;
                }
            }
        }
        7 => *ic = hu::HighsIndexCollection::default(),
        8 => {
            let v = r.vd();
            o.d("norm2", hu::get_norm2(&v));
        }
        9 => {
            let (a, c) = (r.d(), r.d());
            o.d("reldiff", hu::highs_relative_difference(a, c));
        }
        10 => o.d("pow2scale", hu::nearest_power_of_two_scale(r.d())),
        11 => {
            let (v, lb, ub, eps) = (r.d(), r.d(), r.d(), r.d());
            o.i("termIsZero", b(hu::term_is_zero(v, lb, ub, eps)));
        }
        _ => unreachable!(),
    }
    dump_ic(o, ic);
}

fn run_index(p: &Prog) -> Dump {
    let mut ic = hu::HighsIndexCollection::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_index(&mut ic, &mut r, &mut o);
    }
    o
}

/// Runs one generated operation on the generator's state.
fn advance<S>(state: &mut S, one: &Prog, step: impl Fn(&mut S, &mut Reader, &mut Dump)) {
    let mut r = Reader::new(one);
    let mut o = Dump::default();
    capture_printf(|| step(state, &mut r, &mut o));
}

fn append(p: &mut Prog, one: &Prog) {
    p.ia.extend_from_slice(&one.ia);
    p.da.extend_from_slice(&one.da);
    p.sa.extend_from_slice(&one.sa);
}

fn small_vec_f64(g: &mut Gen, max: u64) -> Vec<f64> {
    (0..g.below(max + 1)).map(|_| g.f64_mix()).collect()
}

#[test]
fn index_collections_and_helpers_match() {
    let mut g = Gen::new(501);
    let mut t = Tally::default();
    for case in 0..n(400) {
        let mut p = Prog::default();
        let mut ic = hu::HighsIndexCollection::default();
        for _ in 0..5 + g.below(25) {
            let mut one = Prog::default();
            let defined = ic_defined(&ic);
            let ok = defined && ic_ok_quiet(&ic);
            let op = loop {
                let op = g.below(12) as i64;
                if (op == 4 && !defined) || (op == 6 && !ok) {
                    continue;
                }
                break op;
            };
            one.i(op);
            let dim = g.range_i64(-1, 12);
            match op {
                0 => {
                    one.i(g.range_i64(-2, 13)).i(g.range_i64(-2, 13)).i(dim.max(0));
                }
                1 => {
                    let k = g.below(9) as usize;
                    let mut set: Vec<i64> = (0..k).map(|_| g.range_i64(-2, dim + 1)).collect();
                    if g.coin(70) {
                        set.sort();
                        set.dedup();
                    }
                    one.vi(&set).i(dim);
                }
                2 => {
                    let mask: Vec<i64> = (0..dim.max(0)).map(|_| [0, 1, 1, 0, 2, -1][g.below(6) as usize]).collect();
                    one.i(dim).vi(&mask);
                }
                8 => {
                    one.vd(&small_vec_f64(&mut g, 6));
                }
                9 => {
                    one.d(g.f64_mix()).d(g.f64_mix());
                }
                10 => {
                    one.d(g.f64_mix());
                }
                11 => {
                    let v = if g.coin(50) { g.f64_mix() } else { g.f64_wide() * 1e-12 };
                    one.d(v).d(g.f64_mix()).d(g.f64_mix()).d(if g.coin(50) { 1e-9 } else { g.f64_mix() });
                }
                _ => {}
            }
            advance(&mut ic, &one, |s, r, o| step_index(s, r, o));
            append(&mut p, &one);
        }
        check("index", case, 1, &p, 0, |p, _| run_index(p));
        t.cases += 1;
    }
    report(&t, "index collections and helpers");
}

// ------------------------------------------------------------ 2: analysis --

fn dump_vd(o: &mut Dump, v: &hu::HighsValueDistribution) {
    o.str("vd.distribution_name_", &v.distribution_name_);
    o.str("vd.value_name_", &v.value_name_);
    o.i("vd.num_count_", v.num_count_ as i64);
    o.i("vd.num_zero_", v.num_zero_ as i64);
    o.i("vd.num_one_", v.num_one_ as i64);
    o.d("vd.min_value_", v.min_value_);
    o.d("vd.max_value_", v.max_value_);
    o.vd("vd.limit_", &v.limit_);
    o.vi("vd.count_", &v.count_);
    o.i("vd.sum_count_", v.sum_count_ as i64);
}

fn dump_sd(o: &mut Dump, s: &hu::HighsScatterData) {
    o.i("sd.max_num_point_", s.max_num_point_ as i64);
    o.i("sd.num_point_", s.num_point_ as i64);
    o.i("sd.last_point_", s.last_point_ as i64);
    o.vd("sd.value0_", &s.value0_);
    o.vd("sd.value1_", &s.value1_);
    o.i("sd.have_regression_coeff_", b(s.have_regression_coeff_));
    o.d("sd.linear_coeff0_", s.linear_coeff0_);
    o.d("sd.linear_coeff1_", s.linear_coeff1_);
    o.d("sd.linear_regression_error_", s.linear_regression_error_);
    o.d("sd.log_coeff0_", s.log_coeff0_);
    o.d("sd.log_coeff1_", s.log_coeff1_);
    o.d("sd.log_regression_error_", s.log_regression_error_);
    o.i("sd.num_error_comparison_", s.num_error_comparison_ as i64);
    o.i("sd.num_awful_linear_", s.num_awful_linear_ as i64);
    o.i("sd.num_awful_log_", s.num_awful_log_ as i64);
    o.i("sd.num_bad_linear_", s.num_bad_linear_ as i64);
    o.i("sd.num_bad_log_", s.num_bad_log_ as i64);
    o.i("sd.num_fair_linear_", s.num_fair_linear_ as i64);
    o.i("sd.num_fair_log_", s.num_fair_log_ as i64);
    o.i("sd.num_better_linear_", s.num_better_linear_ as i64);
    o.i("sd.num_better_log_", s.num_better_log_ as i64);
}

fn run_analysis(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    let lo = &opt.log_options;
    while r.more() {
        let op = r.i();
        o.i("op", op);
        match op {
            0 => {
                let null_log = r.i() != 0;
                let msg = r.s();
                let vec = r.vd();
                let list = r.i() != 0;
                let model = r.s();
                hu::analyse_vector_values(
                    if null_log { None } else { Some(lo) },
                    &msg,
                    vec.len() as HighsInt,
                    &vec,
                    list,
                    &model,
                );
            }
            1 => {
                let null_log = r.i() != 0;
                let msg = r.s();
                let vec: Vec<HighsInt> = r.vi();
                let model = r.s();
                hu::analyse_vector_values_int(if null_log { None } else { Some(lo) }, &msg, vec.len() as HighsInt, &vec, &model);
            }
            2 => {
                let msg = r.s();
                let (num_col, num_row) = (hint(&mut r), hint(&mut r));
                let start: Vec<HighsInt> = r.vi();
                let index: Vec<HighsInt> = r.vi();
                hu::analyse_matrix_sparsity(lo, &msg, num_col, num_row, &start, &index);
            }
            3 => {
                let mut vd = hu::HighsValueDistribution::default();
                let name = r.s();
                let value_name = r.s();
                let (mn, mx, base) = (r.d(), r.d(), r.d());
                let rc = hu::initialise_value_distribution(&name, &value_name, mn, mx, base, &mut vd);
                o.i("init", b(rc));
                let cnt = r.i();
                let m = hint(&mut r);
                let values: Vec<f64> = (0..cnt).map(|_| r.d()).collect();
                if rc {
                    for v in values {
                        o.i("update", b(hu::update_value_distribution(v, &mut vd)));
                    }
                    o.i("log", b(hu::log_value_distribution(lo, &vd, m)));
                }
                dump_vd(&mut o, &vd);
            }
            4 => {
                let mut sd = hu::HighsScatterData::default();
                let name = r.s();
                let rc = hu::initialise_scatter_data(hint(&mut r), &mut sd);
                o.i("init", b(rc));
                let cnt = r.i();
                for _ in 0..cnt {
                    let sub = r.i();
                    o.i("sub", sub);
                    let (mut a, mut c, mut flag) = (0.0, 0.0, 0);
                    match sub {
                        0 => {
                            a = r.d();
                            c = r.d();
                        }
                        2 => {
                            a = r.d();
                            flag = r.i();
                        }
                        3 => flag = r.i(),
                        _ => {}
                    }
                    if !rc {
                        continue;
                    }
                    match sub {
                        0 => {
                            o.i("update", b(hu::update_scatter_data(a, c, &mut sd)));
                        }
                        1 => o.i("regress", b(hu::regress_scatter_data(&mut sd))),
                        2 => {
                            let x = a;
                            let log_regression = flag != 0;
                            let mut y = -1.0;
                            o.i("predict", b(hu::predict_from_scatter_data(&sd, x, &mut y, log_regression)));
                            o.d("predicted", y);
                        }
                        3 => {
                            let print = flag != 0;
                            o.i("error", b(hu::compute_scatter_data_regression_error(&mut sd, print)));
                        }
                        4 => o.i("print", b(hu::print_scatter_data(&name, &sd))),
                        5 => hu::print_scatter_data_regression_comparison(&name, &sd),
                        _ => unreachable!(),
                    }
                    dump_sd(&mut o, &sd);
                }
            }
            5 => {
                let (of, of_in) = (hint(&mut r), hint(&mut r));
                o.d("doublePercentage", hu::double_percentage(of, of_in));
                o.i("integerPercentage", hu::integer_percentage(of, of_in) as i64);
            }
            _ => unreachable!(),
        }
    }
    o
}

fn name_bytes(g: &mut Gen) -> Vec<u8> {
    let pool: [&[u8]; 6] = [b"", b"Matrix", b"cost ", b"x", b"Row bounds of a long model name", b"nul\0inside"];
    pool[g.below(pool.len() as u64) as usize].to_vec()
}

/// Values with repeats, so that value lists fill up.
fn value_pool(g: &mut Gen, len: usize) -> Vec<f64> {
    let pool: Vec<f64> = (0..1 + g.below(14)).map(|_| match g.below(5) {
        0 => [1.0, -1.0, 0.0, 10.0, 100.0, 1000.0, -0.0, 0.5][g.below(8) as usize],
        1 => g.f64_special(),
        _ => g.f64_mix(),
    }).collect();
    (0..len).map(|_| if g.coin(60) { pool[g.below(pool.len() as u64) as usize] } else { g.f64_mix() }).collect()
}

#[test]
fn analysis_reports_match() {
    let mut g = Gen::new(502);
    let mut t = Tally::default();
    // Percentages whose rounding sits exactly on a half (x.5), and zero
    // denominators (the casts of inf and NaN).
    let mut p = Prog::default();
    for (of, of_in) in [(1, 8), (3, 8), (1, 200), (1, 2), (5, 1000), (7, 16), (0, 0), (1, 0), (-1, 0), (-1, 8), (1, 3), (2, 3)] {
        p.i(5).i(of).i(of_in);
    }
    check("analysis edges", 0, 2, &p, 1, run_analysis);
    for case in 0..n(300) {
        let mut p = Prog::default();
        for _ in 0..1 + g.below(4) {
            let op = g.below(6) as i64;
            p.i(op);
            match op {
                0 => {
                    let len = g.below(45) as usize;
                    let vec = value_pool(&mut g, len);
                    p.i(b(g.coin(25))).s(&name_bytes(&mut g)).vd(&vec).i(b(g.coin(60))).s(&name_bytes(&mut g));
                }
                1 => {
                    let len = g.below(45) as usize;
                    let pool: Vec<i64> = (0..1 + g.below(14)).map(|_| g.range_i64(-3, 40)).collect();
                    // In 64-bit builds, values beyond 32 bits too: `%d` prints their
                    // low 32 bits there (H28).
                    let wide = std::mem::size_of::<HighsInt>() == 8;
                    let vec: Vec<i64> = (0..len)
                        .map(|_| match g.below(10) {
                            0 => g.range_i64(-1 << 31, (1 << 31) - 1),
                            1 if wide => g.range_i64(-1 << 40, 1 << 40),
                            _ => pool[g.below(pool.len() as u64) as usize],
                        })
                        .collect();
                    p.i(b(g.coin(25))).s(&name_bytes(&mut g)).vi(&vec).s(&name_bytes(&mut g));
                }
                2 => {
                    let num_col = g.below(25) as i64;
                    let num_row = if g.coin(10) { 300 + g.below(800) as i64 } else { 1 + g.below(30) as i64 };
                    let mut start = vec![0i64];
                    let mut index = Vec::new();
                    for _ in 0..num_col {
                        let len = if g.coin(10) { g.below(num_row as u64 * 2 + 1) } else { g.below(9) };
                        for _ in 0..len {
                            index.push(g.below(num_row as u64) as i64);
                        }
                        start.push(index.len() as i64);
                    }
                    p.s(&name_bytes(&mut g)).i(num_col).i(num_row).vi(&start).vi(&index);
                }
                3 => {
                    let mn = if g.coin(20) { g.f64_wide().abs() } else { [1e-12, 1e-6, 0.1, 1.0, 2.0][g.below(5) as usize] };
                    let mx = match g.below(5) {
                        0 => mn,
                        1 => mn * 0.5,
                        _ => mn * [10.0, 1e6, 1e12, 3.7, 1e20][g.below(5) as usize],
                    };
                    let base = [1.5, 2.0, 10.0, 3.3, 7.0][g.below(5) as usize];
                    let cnt = g.below(60) as usize;
                    let vals = value_pool(&mut g, cnt);
                    p.s(&name_bytes(&mut g)).s(&name_bytes(&mut g)).d(mn).d(mx).d(base).i(cnt as i64);
                    p.i([0, -1, 1, 7, 1000, 1 << 20][g.below(6) as usize]);
                    for v in vals {
                        p.d(v);
                    }
                }
                4 => {
                    p.s(&name_bytes(&mut g)).i(g.range_i64(0, 12));
                    let cnt = g.below(40) as i64;
                    p.i(cnt);
                    for _ in 0..cnt {
                        let sub = [0, 0, 0, 0, 1, 1, 2, 3, 4, 5][g.below(10) as usize];
                        p.i(sub);
                        match sub {
                            0 => {
                                let x = if g.coin(85) { g.f64_wide().abs() } else { g.f64_mix() };
                                let y = if g.coin(85) { x * (1.0 + g.f64_wide().abs() * 1e-3) + g.below(3) as f64 } else { g.f64_mix() };
                                p.d(x).d(y);
                            }
                            2 => {
                                p.d(g.f64_mix()).i(b(g.coin(50)));
                            }
                            3 => {
                                p.i(b(g.coin(50)));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {
                    p.i(g.range_i64(-5, 1000)).i(g.range_i64(-2, 1000));
                }
            }
        }
        let dev = [1, 2, 3][g.below(3) as usize];
        check("analysis", case, 2, &p, dev, run_analysis);
        t.cases += 1;
    }
    report(&t, "analysis reports, value distributions and scatter data");
}

// ------------------------------------------------------------- 3: HVector --

fn dump_hvector<R: Real>(o: &mut Dump, p: &str, v: &HVectorBase<R>, values: impl Fn(&mut Dump, &str, &[R])) {
    o.i(&format!("{p}size"), v.size as i64);
    o.i(&format!("{p}count"), v.count as i64);
    o.vi(&format!("{p}index"), &v.index);
    values(o, &format!("{p}array"), &v.array);
    o.d(&format!("{p}synthetic_tick"), v.synthetic_tick);
    // cwork is a work buffer of size + 6400 flags: its size and sum.
    o.i(&format!("{p}cwork.size"), v.cwork.len() as i64);
    o.i(&format!("{p}cwork.sum"), v.cwork.iter().map(|&c| c as i64).sum());
    o.vi(&format!("{p}iwork"), &v.iwork);
    o.i(&format!("{p}next_set"), b(v.next_set));
    o.i(&format!("{p}packFlag"), b(v.pack_flag));
    o.i(&format!("{p}packCount"), v.pack_count as i64);
    o.vi(&format!("{p}packIndex"), &v.pack_index);
    values(o, &format!("{p}packValue"), &v.pack_value);
}

fn dump_hv(o: &mut Dump, p: &str, v: &HVector) {
    dump_hvector(o, p, v, |o, k, a| o.vd(k, a));
}

fn dump_hq(o: &mut Dump, p: &str, v: &HVectorQuad) {
    dump_hvector(o, p, v, |o, k, a| vcd(o, k, a));
}

/// Test scaffolding, as `fill_hvector` in the shim.
fn fill_hv(r: &mut Reader, v: &mut HVector) {
    for _ in 0..r.i() {
        let idx = hint(r) as usize;
        let x = r.d();
        if v.array[idx] == 0.0 {
            let c = v.count as usize;
            v.index[c] = idx as HighsInt;
            v.count += 1;
        }
        v.array[idx] = x;
    }
}

fn fill_hq(r: &mut Reader, v: &mut HVectorQuad) {
    for _ in 0..r.i() {
        let idx = hint(r) as usize;
        let x = cd_of(r);
        if v.array[idx].to_f64() == 0.0 {
            let c = v.count as usize;
            v.index[c] = idx as HighsInt;
            v.count += 1;
        }
        v.array[idx] = x;
    }
}

#[derive(Default, Clone)]
struct HvState {
    v: [HVector; 2],
    q: [HVectorQuad; 2],
}

fn step_hvector(st: &mut HvState, r: &mut Reader, o: &mut Dump) {
    let op = r.i();
    o.i("op", op);
    let which = r.i() != 0;
    let k = r.i() as usize;
    macro_rules! on {
        ($e:ident => $body:expr) => {
            if which {
                let $e = &mut st.q[k];
                $body
            } else {
                let $e = &mut st.v[k];
                $body
            }
        };
    }
    match op {
        0 => {
            let size = hint(r);
            on!(x => x.setup(size));
        }
        1 => on!(x => x.clear()),
        2 => on!(x => x.clear_scalars()),
        3 => on!(x => x.tight()),
        4 => {
            let flag = r.i() != 0;
            on!(x => { x.pack_flag = flag; x.pack(); });
        }
        5 => on!(x => x.re_index()),
        6 => {
            let (from_which, from_k) = (r.i() != 0, r.i() as usize);
            let src = st.clone();
            match (which, from_which) {
                (true, true) => st.q[k].copy_from(&src.q[from_k]),
                (true, false) => st.q[k].copy_from(&src.v[from_k]),
                (false, true) => st.v[k].copy_from(&src.q[from_k]),
                (false, false) => st.v[k].copy_from(&src.v[from_k]),
            }
        }
        7 => {
            if which {
                dcd(o, "norm2", &st.q[k].norm2());
            } else {
                o.d("norm2", st.v[k].norm2());
            }
        }
        8 => {
            let x_cd = r.i() != 0;
            let (xd, xc) = if x_cd { (0.0, cd_of(r)) } else { (r.d(), HighsCDouble::new(0.0)) };
            let (from_which, from_k) = (r.i() != 0, r.i() as usize);
            let src = st.clone();
            macro_rules! sx {
                ($dst:expr) => {
                    match (x_cd, from_which) {
                        (true, true) => $dst.saxpy(xc, &src.q[from_k]),
                        (true, false) => $dst.saxpy(xc, &src.v[from_k]),
                        (false, true) => $dst.saxpy(xd, &src.q[from_k]),
                        (false, false) => $dst.saxpy(xd, &src.v[from_k]),
                    }
                };
            }
            if which {
                sx!(st.q[k]);
            } else {
                sx!(st.v[k]);
            }
        }
        9 => {
            let k2 = r.i() as usize;
            let e = if which { st.q[k].is_equal(&st.q[k2]) } else { st.v[k].is_equal(&st.v[k2]) };
            o.i("isEqual", b(e));
        }
        10 => {
            if which {
                fill_hq(r, &mut st.q[k]);
            } else {
                fill_hv(r, &mut st.v[k]);
            }
        }
        11 => on!(x => x.count = -1),
        12 => {
            let tick = r.d();
            on!(x => x.synthetic_tick = tick);
        }
        _ => unreachable!(),
    }
    dump_hv(o, "v0.", &st.v[0]);
    dump_hv(o, "v1.", &st.v[1]);
    dump_hq(o, "q0.", &st.q[0]);
    dump_hq(o, "q1.", &st.q[1]);
}

fn run_hvector(p: &Prog) -> Dump {
    let mut st = HvState::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_hvector(&mut st, &mut r, &mut o);
    }
    o
}

/// The indexed entries can be read: the count is known and within the
/// size, and the indices are in range.
fn hv_indexable<R: Real>(v: &HVectorBase<R>) -> bool {
    v.count >= 0
        && v.count <= v.size
        && v.index.len() >= v.count as usize
        && v.index[..v.count as usize].iter().all(|&i| i >= 0 && i < v.size)
}

/// The index lists exactly the nonzero entries (NaN counts as nonzero).
fn hv_valid<R: Real>(v: &HVectorBase<R>) -> bool {
    if !hv_indexable(v) || v.array.len() != v.size as usize {
        return false;
    }
    let mut seen = vec![false; v.size as usize];
    for &i in &v.index[..v.count as usize] {
        if seen[i as usize] {
            return false;
        }
        seen[i as usize] = true;
    }
    v.array.iter().enumerate().all(|(i, x)| (x.to_f64() != 0.0) == seen[i])
}

fn gen_cd(g: &mut Gen) -> (f64, f64) {
    match g.below(4) {
        0 => g.cdouble_parts(),
        1 => (g.f64_wide() * 1e-15, 0.0),
        _ => {
            let hi = g.f64_wide();
            (hi, hi * f64::EPSILON * 0.25 * (g.below(5) as f64 - 2.0))
        }
    }
}

/// A nonzero value for a fill (as `double`).
fn gen_hv_value(g: &mut Gen) -> f64 {
    loop {
        let v = match g.below(4) {
            0 => g.f64_wide() * 1e-15,
            1 => g.f64_special(),
            _ => g.f64_wide(),
        };
        if v != 0.0 {
            return v;
        }
    }
}

fn gen_fill<R: Real>(g: &mut Gen, p: &mut Prog, v: &HVectorBase<R>, quad: bool) {
    let mut idx: Vec<i64> = (0..v.size as i64).collect();
    let k = g.below(v.size as u64 + 1) as usize;
    for i in 0..k {
        let j = i + g.below((idx.len() - i) as u64) as usize;
        idx.swap(i, j);
    }
    p.i(k as i64);
    for &i in &idx[..k] {
        p.i(i);
        if quad {
            loop {
                let c = gen_cd(g);
                if c.0 + c.1 != 0.0 {
                    put_cd(p, c);
                    break;
                }
            }
        } else {
            p.d(gen_hv_value(g));
        }
    }
}

/// Deterministic HVector programs: `saxpy` with infinite, NaN and signed
/// zero multipliers over pivots with infinite and extreme entries, in all
/// four combinations of real types (the products' rounding and special
/// values depend on which operand is the `HighsCDouble`).
fn hvector_edge_programs() -> Vec<Prog> {
    let specials = [f64::INFINITY, -f64::INFINITY, f64::NAN, -0.0, 0.0, 1e308, -3.0, 5e-324];
    let mut progs = Vec::new();
    for (wi, which) in [0i64, 1].iter().enumerate() {
        for from_which in [0i64, 1] {
            for x_cd in [0i64, 1] {
                let mut p = Prog::default();
                for (w, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    p.i(0).i(w).i(k).i(6);
                }
                // pivot: vector 1 of the source type
                p.i(10).i(from_which).i(1).i(5);
                let piv: [(i64, f64, f64); 5] =
                    [(0, f64::INFINITY, 0.0), (1, 1e300, 1e284), (2, f64::NAN, 0.0), (3, 2.5, -1e-17), (5, -1e-300, 0.0)];
                for (idx, hi, lo) in piv {
                    p.i(idx);
                    if from_which == 1 {
                        p.d(hi).d(lo);
                    } else {
                        p.d(hi);
                    }
                }
                // destination: vector 0, partly filled
                p.i(10).i(*which).i(0).i(2);
                for (idx, v) in [(1i64, 1.0f64), (3, -2.5)] {
                    p.i(idx);
                    if *which == 1 {
                        p.d(v).d(0.0);
                    } else {
                        p.d(v);
                    }
                }
                for x in specials {
                    p.i(8).i(*which).i(0).i(x_cd);
                    if x_cd == 1 {
                        p.d(x).d(0.0);
                    } else {
                        p.d(x);
                    }
                    p.i(from_which).i(1);
                    // restore a known destination
                    p.i(1).i(*which).i(0);
                    p.i(10).i(*which).i(0).i(1).i(3);
                    if *which == 1 {
                        p.d(-2.5).d(0.0);
                    } else {
                        p.d(-2.5);
                    }
                }
                let _ = wi;
                progs.push(p);
            }
        }
    }
    progs
}

#[test]
fn hvector_reindex_across_block_boundaries() {
    let values = [0.0, -0.0, f64::NAN, f64::INFINITY, -3.0, 5e-324, 1.0];
    let mut case = 0;
    for which in [0, 1] {
        for size in [0, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            for sparse in [false, true] {
                let entries: Vec<_> = (0..size)
                    .rev()
                    .filter(|&i| !sparse || i % 16 == 15)
                    .collect();
                let mut p = Prog::default();
                p.i(0).i(which).i(0).i(size);
                p.i(10).i(which).i(0).i(entries.len() as i64);
                for i in entries {
                    // Exercise the highest bit of a full 64-entry mask.
                    let value = if i == 63 { -3.0 } else { values[i as usize % values.len()] };
                    p.i(i).d(value);
                    if which == 1 {
                        p.d(0.0);
                    }
                }
                // Compare the known-count call, then force a scan.
                p.i(5).i(which).i(0);
                p.i(11).i(which).i(0);
                p.i(5).i(which).i(0);
                check("hvector re-index block boundaries", case, 3, &p, 0, |p, _| run_hvector(p));
                case += 1;
            }
        }
    }
}

#[test]
fn hvector_operations_match() {
    let mut g = Gen::new(503);
    let mut t = Tally::default();
    for (case, p) in hvector_edge_programs().iter().enumerate() {
        check("hvector edges", case as u64, 3, p, 0, |p, _| run_hvector(p));
        t.cases += 1;
    }
    for case in 0..n(300) {
        let mut p = Prog::default();
        let mut st = HvState::default();
        // Every vector is set up first.
        for (which, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut one = Prog::default();
            one.i(0).i(which).i(k).i(g.below(13) as i64);
            advance(&mut st, &one, step_hvector);
            append(&mut p, &one);
        }
        for _ in 0..10 + g.below(40) {
            let mut one = Prog::default();
            let which = g.below(2) as i64;
            let k = g.below(2) as usize;
            let (indexable, valid, size) = if which == 1 {
                (hv_indexable(&st.q[k]), hv_valid(&st.q[k]), st.q[k].size)
            } else {
                (hv_indexable(&st.v[k]), hv_valid(&st.v[k]), st.v[k].size)
            };
            let count = if which == 1 { st.q[k].count } else { st.v[k].count };
            let op = [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8, 9, 10, 10, 10, 11, 12][g.below(22) as usize];
            one.i(op).i(which).i(k as i64);
            let ok = match op {
                0 => {
                    one.i(g.below(13) as i64);
                    true
                }
                1 | 3 => count < 0 || indexable,
                2 | 5 | 11 => true,
                4 => {
                    one.i(b(g.coin(70)));
                    indexable
                }
                6 => {
                    let (fw, fk) = (g.below(2) as i64, g.below(2) as usize);
                    let (f_ok, f_size, f_count) = if fw == 1 {
                        (hv_indexable(&st.q[fk]), st.q[fk].size, st.q[fk].count)
                    } else {
                        (hv_indexable(&st.v[fk]), st.v[fk].size, st.v[fk].count)
                    };
                    one.i(fw).i(fk as i64);
                    // The source is read after the destination is cleared.
                    f_ok && f_size <= size && f_count <= size && (count < 0 || indexable) && !(fw == which && fk == k)
                }
                7 => indexable,
                8 => {
                    let x_cd = g.coin(50);
                    one.i(b(x_cd));
                    if x_cd {
                        put_cd(&mut one, gen_cd(&mut g));
                    } else {
                        one.d(if g.coin(20) { g.f64_special() } else { g.f64_wide() });
                    }
                    let (fw, fk) = (g.below(2) as i64, g.below(2) as usize);
                    let (f_valid, f_size) =
                        if fw == 1 { (hv_valid(&st.q[fk]), st.q[fk].size) } else { (hv_valid(&st.v[fk]), st.v[fk].size) };
                    one.i(fw).i(fk as i64);
                    valid && f_valid && f_size <= size && !(fw == which && fk == k)
                }
                9 => {
                    one.i(g.below(2) as i64);
                    true
                }
                10 => {
                    if which == 1 {
                        gen_fill(&mut g, &mut one, &st.q[k], true);
                    } else {
                        gen_fill(&mut g, &mut one, &st.v[k], false);
                    }
                    valid
                }
                12 => {
                    one.d(g.f64_mix());
                    true
                }
                _ => unreachable!(),
            };
            if !ok {
                continue;
            }
            advance(&mut st, &one, step_hvector);
            append(&mut p, &one);
        }
        check("hvector", case, 3, &p, 0, |p, _| run_hvector(p));
        t.cases += 1;
    }
    report(&t, "HVector and HVectorQuad");
}

// ------------------------------------------------- 4: HighsSparseMatrix --

fn format_of(v: i64) -> MatrixFormat {
    match v {
        1 => MatrixFormat::Colwise,
        2 => MatrixFormat::Rowwise,
        3 => MatrixFormat::RowwisePartitioned,
        _ => unreachable!(),
    }
}

fn read_matrix(r: &mut Reader) -> HighsSparseMatrix {
    let mut m = HighsSparseMatrix::new();
    m.format_ = format_of(r.i());
    m.num_col_ = hint(r);
    m.num_row_ = hint(r);
    m.name_ = r.s();
    m.start_ = r.vi();
    m.p_end_ = r.vi();
    m.index_ = r.vi();
    m.value_ = r.vd();
    m
}

fn write_matrix(p: &mut Prog, m: &HighsSparseMatrix) {
    p.i(m.format_ as i64).i(m.num_col_ as i64).i(m.num_row_ as i64).s(&m.name_);
    p.vi(&m.start_).vi(&m.p_end_).vi(&m.index_).vd(&m.value_);
}

fn read_ic(r: &mut Reader, ic: &mut hu::HighsIndexCollection) -> HighsInt {
    *ic = hu::HighsIndexCollection::default();
    match r.i() {
        0 => {
            let (from, to, dim) = (hint(r), hint(r), hint(r));
            hu::create_interval(ic, from, to, dim)
        }
        1 => {
            let set: Vec<HighsInt> = r.vi();
            let dim = hint(r);
            hu::create_set(ic, &set, dim)
        }
        _ => {
            let dim = hint(r);
            let mask: Vec<HighsInt> = r.vi();
            hu::create_mask(ic, &mask, dim)
        }
    }
}

fn read_partition(r: &mut Reader) -> Vec<i8> {
    let v: Vec<i64> = r.vi();
    v.into_iter().map(|x| x as i8).collect()
}

/// The partition a partitioned matrix was built with, for `update`.
#[derive(Clone)]
struct PartTrack {
    k: usize,
    src: usize,
    in_part: Vec<bool>,
    versions: (u64, u64),
}

#[derive(Default, Clone)]
struct MState {
    m: [HighsSparseMatrix; 3],
    col: HVector,
    res: HVector,
    ic: hu::HighsIndexCollection,
    scale: HighsScale,
    // generator bookkeeping (not part of the dump)
    version: [u64; 3],
    track: Option<PartTrack>,
}

fn step_matrix(st: &mut MState, r: &mut Reader, o: &mut Dump, opt: &HighsOptions) {
    let lo = &opt.log_options;
    let op = r.i();
    o.i("op", op);
    let k = r.i() as usize;
    match op {
        0 => st.m[k] = read_matrix(r),
        1 => {
            let k2 = r.i() as usize;
            o.i("eq", b(st.m[k] == st.m[k2]));
            o.i("equivalent", b(st.m[k].equivalent(&st.m[k2])));
        }
        2 => {
            let index: Vec<HighsInt> = r.vi();
            let value = r.vd();
            let multiple = r.d();
            st.m[k].add_vec(index.len() as HighsInt, &index, &value, multiple);
        }
        3 => {
            let src = st.m[r.i() as usize].clone();
            st.m[k].add_cols(&src, None);
        }
        4 => {
            let src = st.m[r.i() as usize].clone();
            st.m[k].add_rows(&src, None);
        }
        5 | 6 => {
            let ix = hint(r);
            let a = &st.m[k];
            let len = (a.num_col_ + a.num_row_ + 1) as usize;
            let mut index: Vec<HighsInt> = vec![-5; len];
            let mut value = vec![-5.0; len];
            let mut nz: HighsInt = -1;
            if op == 5 {
                a.get_col(ix, &mut nz, &mut index, &mut value);
            } else {
                a.get_row(ix, &mut nz, &mut index, &mut value);
            }
            o.i("num_nz", nz as i64);
            o.vi("index", &index);
            o.vd("value", &value);
        }
        7 => {
            let rc = read_ic(r, &mut st.ic);
            o.i("create", rc as i64);
        }
        8 => st.m[k].delete_cols(&st.ic),
        9 => st.m[k].delete_rows(&st.ic),
        10 => o.i("status", st.m[k].assess_start(lo) as i64),
        11 => o.i("status", st.m[k].assess_index_bounds(lo) as i64),
        12 => {
            let (small, large) = (r.d(), r.d());
            let sum_duplicates = r.i() != 0;
            let names: Vec<Vec<u8>> = (0..r.i()).map(|_| r.s()).collect();
            let rnames: Vec<Vec<u8>> = (0..r.i()).map(|_| r.s()).collect();
            let status = st.m[k].assess(
                lo,
                small,
                large,
                sum_duplicates,
                if names.is_empty() { None } else { Some(&names) },
                if rnames.is_empty() { None } else { Some(&rnames) },
            );
            o.i("status", status as i64);
        }
        13 => {
            let name = r.s();
            let mut opt2 = opt.clone();
            opt2.small_matrix_value = r.d();
            opt2.large_matrix_value = r.d();
            o.i("status", st.m[k].assess_extreme_values(&name, &opt2) as i64);
        }
        14 => {
            let (small, large) = (r.d(), r.d());
            let (mut mn, mut mx) = (-1.0, -1.0);
            o.i("has", b(st.m[k].has_extreme_values(small, large, &mut mn, &mut mx)));
            o.d("min", mn);
            o.d("max", mx);
        }
        15 | 16 => {
            let e = hint(r);
            let a = &mut st.m[k];
            let mut s = vec![-3.0; if op == 15 { a.num_col_ } else { a.num_row_ } as usize];
            if op == 15 {
                a.consider_col_scaling(e, &mut s);
            } else {
                a.consider_row_scaling(e, &mut s);
            }
            o.vd("scale", &s);
        }
        17 => {
            let c = hint(r);
            let v = r.d();
            st.m[k].scale_col(c, v);
        }
        18 => {
            let rr = hint(r);
            let v = r.d();
            st.m[k].scale_row(rr, v);
        }
        19 => {
            st.scale.col = r.vd();
            st.scale.row = r.vd();
        }
        20 => st.m[k].apply_scale(&st.scale),
        21 => st.m[k].apply_col_scale(&st.scale),
        22 => st.m[k].apply_row_scale(&st.scale),
        23 => st.m[k].unapply_scale(&st.scale),
        24 => {
            let src = st.m[r.i() as usize].clone();
            let (from, to) = (hint(r), hint(r));
            st.m[k].create_slice(&src, from, to);
        }
        25 => {
            let alpha = r.d();
            let x = r.vd();
            let mut y = r.vd();
            let transpose = r.i() != 0;
            st.m[k].alpha_product_plus_y(alpha, &x, &mut y, transpose);
            o.vd("y", &y);
        }
        26..=29 => {
            let x = r.vd();
            let mut res = r.vd();
            let a = &st.m[k];
            match op {
                26 => a.product(&mut res, &x),
                27 => a.product_transpose(&mut res, &x),
                28 => a.product_quad(&mut res, &x, -2),
                _ => a.product_transpose_quad(&mut res, &x, -2),
            }
            o.vd("result", &res);
        }
        30 => {
            let mut rv = r.vd();
            let mut ri: Vec<HighsInt> = r.vi();
            let dr = hint(r);
            st.m[k].product_transpose_quad_sparse(&mut rv, &mut ri, &st.col, dr);
            o.vd("result_value", &rv);
            o.vi("result_index", &ri);
        }
        31 => {
            let src = st.m[r.i() as usize].clone();
            let all = r.i() != 0;
            let part = read_partition(r);
            st.m[k].create_rowwise_partitioned(&src, if all { None } else { Some(&part) });
        }
        32 => {
            let part = read_partition(r);
            o.i("partitionOk", b(st.m[k].debug_partition_ok(&part)));
        }
        33 | 34 => {
            let quad = r.i() != 0;
            let dr = hint(r);
            if op == 33 {
                st.m[k].price_by_column(quad, &mut st.res, &st.col, dr);
            } else {
                st.m[k].price_by_row(quad, &mut st.res, &st.col, dr);
            }
        }
        35 => {
            let quad = r.i() != 0;
            let expected = r.d();
            let from_index = hint(r);
            let sw = r.d();
            let dr = hint(r);
            st.m[k].price_by_row_with_switch(quad, &mut st.res, &st.col, expected, from_index, sw, dr);
        }
        36 => {
            let (var_in, var_out) = (hint(r), hint(r));
            let src = st.m[r.i() as usize].clone();
            st.m[k].update(var_in, var_out, &src);
        }
        37 => {
            let x = r.vd();
            let use_col = hint(r);
            o.d("dot", st.m[k].compute_dot(&x, use_col));
            o.d("dotv", st.m[k].compute_dot_hvector(&st.col, use_col));
        }
        38 => {
            let use_col = hint(r);
            let mult = r.d();
            st.m[k].collect_aj(&mut st.res, use_col, mult);
        }
        39 => {
            let mut res = r.vd();
            let (from_index, dr) = (hint(r), hint(r));
            st.m[k].price_by_row_dense_result(&mut res, &st.col, from_index, dr);
            o.vd("result", &res);
        }
        40 => {
            let mut res: Vec<HighsCDouble> = (0..r.i()).map(|_| cd_of(r)).collect();
            let (from_index, dr) = (hint(r), hint(r));
            st.m[k].price_by_row_dense_result_quad(&mut res, &st.col, from_index, dr);
            vcd(o, "result", &res);
        }
        41 => {
            let variant = r.i();
            let row = hint(r);
            let multiplier = r.d();
            let to_el = hint(r);
            let a = &st.m[k];
            match variant {
                0 => {
                    let res = r.vd();
                    a.debug_report_row_price(row, multiplier, to_el, &res);
                }
                1 => {
                    let res: Vec<HighsCDouble> = (0..r.i()).map(|_| cd_of(r)).collect();
                    a.debug_report_row_price_quad(row, multiplier, to_el, &res);
                }
                _ => {
                    let mut sum = HighsSparseVectorSum::new(hint(r));
                    a.debug_report_row_price_sum(row, multiplier, to_el, &mut sum);
                    vcd(o, "sum.values", &sum.values);
                    o.vi("sum.nonzeroinds", &sum.nonzeroinds);
                }
            }
        }
        42 => o.i("legal", b(st.m[k].legal_dimensions(lo))),
        43 => o.i("status", st.m[k].trim_dimensions(lo) as i64),
        44 => {
            o.i("numVec", st.m[k].num_vec() as i64);
            o.i("vecDim", st.m[k].vec_dim() as i64);
        }
        45 | 46 => {
            let v = if op == 45 { &mut st.col } else { &mut st.res };
            v.setup(hint(r));
            fill_hv(r, v);
            if r.i() != 0 {
                v.count = -1;
            }
        }
        47 => {
            if r.i() != 0 {
                st.m[k].ensure_rowwise();
            } else {
                st.m[k].ensure_colwise();
            }
        }
        _ => unreachable!(),
    }
    dump_matrix(o, "m0.", &st.m[0]);
    dump_matrix(o, "m1.", &st.m[1]);
    dump_matrix(o, "m2.", &st.m[2]);
    dump_hv(o, "col.", &st.col);
    dump_hv(o, "res.", &st.res);
}

fn run_matrix(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut st = MState::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_matrix(&mut st, &mut r, &mut o, opt);
    }
    o
}

fn num_vec_of(m: &HighsSparseMatrix) -> HighsInt {
    if m.format_ == MatrixFormat::Colwise {
        m.num_col_
    } else {
        m.num_row_
    }
}

fn vec_dim_of(m: &HighsSparseMatrix) -> HighsInt {
    if m.format_ == MatrixFormat::Colwise {
        m.num_row_
    } else {
        m.num_col_
    }
}

/// A well-formed matrix: sizes, starts, indices and (if partitioned)
/// partition ends consistent.
fn m_valid(m: &HighsSparseMatrix) -> bool {
    if m.num_col_ < 0 || m.num_row_ < 0 {
        return false;
    }
    let nv = num_vec_of(m) as usize;
    let vd = vec_dim_of(m);
    if m.start_.len() != nv + 1 || m.start_[0] != 0 {
        return false;
    }
    if m.start_.windows(2).any(|w| w[1] < w[0]) {
        return false;
    }
    let nnz = m.start_[nv];
    if nnz as usize != m.index_.len() || m.index_.len() != m.value_.len() {
        return false;
    }
    if m.index_.iter().any(|&i| i < 0 || i >= vd) {
        return false;
    }
    if m.format_ == MatrixFormat::RowwisePartitioned {
        if m.p_end_.len() != nv {
            return false;
        }
        for i in 0..nv {
            if m.p_end_[i] < m.start_[i] || m.p_end_[i] > m.start_[i + 1] {
                return false;
            }
        }
    }
    true
}

fn m_value(g: &mut Gen) -> f64 {
    match g.below(10) {
        0 => g.f64_special(),
        1 => 2f64.powi(g.range_i64(-30, 30) as i32) * if g.coin(50) { -1.0 } else { 1.0 },
        2 | 3 => g.range_i64(-9, 9) as f64,
        4 => g.f64_wide() * 1e-15,
        _ => g.f64_wide(),
    }
}

/// A well-formed matrix in `format` (1 or 2); duplicates are rare.
fn gen_matrix(g: &mut Gen, format: i64, num_col: i64, num_row: i64) -> HighsSparseMatrix {
    let mut m = HighsSparseMatrix::new();
    m.format_ = format_of(format);
    m.num_col_ = num_col as HighsInt;
    m.num_row_ = num_row as HighsInt;
    m.name_ = if g.coin(30) { b"A".to_vec() } else { Vec::new() };
    let (nv, vd) = if format == 1 { (num_col, num_row) } else { (num_row, num_col) };
    let density = [10, 30, 60, 100][g.below(4) as usize];
    m.start_ = vec![0];
    for _ in 0..nv {
        for i in 0..vd {
            if g.coin(density) {
                m.index_.push(i as HighsInt);
                m.value_.push(m_value(g));
            }
        }
        if vd > 0 && g.coin(3) {
            m.index_.push(g.below(vd as u64) as HighsInt);
            m.value_.push(m_value(g));
        }
        if g.coin(30) {
            // Unsorted vectors.
            let s = *m.start_.last().unwrap() as usize;
            let e = m.index_.len();
            for i in s..e {
                let j = i + g.below((e - i) as u64) as usize;
                m.index_.swap(i, j);
                m.value_.swap(i, j);
            }
        }
        m.start_.push(m.index_.len() as HighsInt);
    }
    m
}

/// A matrix with defects for the assessment functions: bad starts, bad
/// indices, duplicates, extreme values and excess entries.
fn gen_messy_matrix(g: &mut Gen) -> HighsSparseMatrix {
    let format = 1 + g.below(2) as i64;
    let (c, r) = (g.below(6) as i64, g.below(6) as i64);
    let mut m = gen_matrix(g, format, c, r);
    let nv = num_vec_of(&m) as usize;
    let vd = vec_dim_of(&m);
    match g.below(9) {
        0 if !m.start_.is_empty() => m.start_[0] = 1,
        1 if nv >= 2 => {
            let i = 1 + g.below(nv as u64 - 1) as usize;
            m.start_[i] = m.start_[i - 1] - 1;
        }
        2 if nv >= 1 => {
            let i = g.below(nv as u64) as usize;
            m.start_[i] = m.start_[nv] + 1;
        }
        3 if !m.index_.is_empty() => {
            let i = g.below(m.index_.len() as u64) as usize;
            m.index_[i] = if g.coin(50) { -1 } else { vd + g.below(3) as HighsInt };
        }
        4 => {
            for _ in 0..1 + g.below(3) {
                m.index_.push(0);
                m.value_.push(1.0);
            }
            if g.coin(50) {
                m.start_.push(m.start_[nv]);
            }
        }
        5 if !m.value_.is_empty() => {
            let i = g.below(m.value_.len() as u64) as usize;
            m.value_[i] = [0.0, 1e-12, 1e-9, 1e15, 1e20, f64::INFINITY, -0.0, f64::NAN][g.below(8) as usize];
        }
        6 if nv >= 1 && vd >= 1 => {
            // A duplicate index in one vector.
            let i = g.below(nv as u64) as usize;
            let (s, e) = (m.start_[i] as usize, m.start_[i + 1] as usize);
            if e > s {
                let dup = m.index_[s];
                m.index_.insert(e, dup);
                m.value_.insert(e, m_value(g));
                for j in i + 1..=nv {
                    m.start_[j] += 1;
                }
            }
        }
        7 => {
            m.start_.truncate(g.below(m.start_.len() as u64 + 1) as usize);
        }
        _ => {
            if !m.index_.is_empty() && g.coin(50) {
                m.index_.pop();
            } else {
                m.value_.push(2.0);
            }
        }
    }
    m
}

/// A collection that passes `ok` for a dimension.
fn gen_ok_ic(g: &mut Gen, p: &mut Prog, dim: i64) {
    match if dim == 0 { 0 } else { g.below(3) } {
        0 => {
            let from = g.range_i64(0, dim);
            let to = g.range_i64(from - 1, dim - 1);
            p.i(0).i(from).i(to).i(dim);
        }
        1 => {
            let mut set: Vec<i64> = (0..dim).filter(|_| g.coin(40)).collect();
            if set.is_empty() {
                set.push(g.below(dim as u64) as i64);
            }
            p.i(1).vi(&set).i(dim);
        }
        _ => {
            let mask: Vec<i64> = (0..dim).map(|_| [0, 1, 1, 2][g.below(4) as usize]).collect();
            p.i(2).i(dim).vi(&mask);
        }
    }
}

fn hv_rows_ok(v: &HVector, num_row: HighsInt) -> bool {
    hv_indexable(v) && v.size <= num_row
}

fn gen_cd_vec(g: &mut Gen, p: &mut Prog, len: usize) {
    p.i(len as i64);
    for _ in 0..len {
        let c = if g.coin(40) { (0.0, 0.0) } else { gen_cd(g) };
        put_cd(p, c);
    }
}

fn vals(g: &mut Gen, len: usize) -> Vec<f64> {
    (0..len).map(|_| if g.coin(20) { 0.0 } else { m_value(g) }).collect()
}

/// Generates one operation (or none, when the drawn one is out of domain).
fn gen_matrix_op(g: &mut Gen, st: &MState) -> Option<Prog> {
    let mut p = Prog::default();
    let (op, k) = match &st.track {
        Some(t) if g.coin(8) => (36, t.k),
        _ => (g.below(48) as i64, g.below(3) as usize),
    };
    let a = &st.m[k];
    let valid = m_valid(a);
    let colwise = a.format_ == MatrixFormat::Colwise;
    let rowwise_any = a.format_ != MatrixFormat::Colwise;
    let partitioned = a.format_ == MatrixFormat::RowwisePartitioned;
    let (nc, nr) = (a.num_col_ as i64, a.num_row_ as i64);
    let other = |g: &mut Gen| -> usize { (k + 1 + g.below(2) as usize) % 3 };
    p.i(op).i(k as i64);
    let ok = match op {
        0 => {
            let m = if g.coin(85) {
                let (c, r) = (g.below(8) as i64, g.below(8) as i64);
                let f = 1 + g.below(2) as i64;
                gen_matrix(g, f, c, r)
            } else {
                gen_messy_matrix(g)
            };
            write_matrix(&mut p, &m);
            true
        }
        1 => {
            let k2 = g.below(3) as usize;
            p.i(k2 as i64);
            valid && m_valid(&st.m[k2])
        }
        2 => {
            let vd = vec_dim_of(a) as i64;
            let idx: Vec<i64> = (0..vd).filter(|_| g.coin(40)).collect();
            let v = vals(g, idx.len());
            p.vi(&idx).vd(&v).d(if g.coin(70) { 1.0 } else { m_value(g) });
            valid
        }
        3 | 4 => {
            let k2 = other(g);
            let b2 = &st.m[k2];
            p.i(k2 as i64);
            let shape = if op == 3 {
                b2.format_ == MatrixFormat::Colwise && b2.num_row_ == a.num_row_
            } else {
                b2.format_ == MatrixFormat::Rowwise && b2.num_col_ == a.num_col_
            };
            valid && !partitioned && m_valid(b2) && shape
        }
        5 | 6 => {
            let dim = if op == 5 { nc } else { nr };
            p.i(g.below(dim.max(1) as u64) as i64);
            valid && dim > 0
        }
        7 => {
            // An index collection, followed by a deletion that uses it.
            let del_rows = g.coin(50);
            gen_ok_ic(g, &mut p, if del_rows { nr } else { nc });
            p.i(if del_rows { 9 } else { 8 }).i(k as i64);
            valid && colwise
        }
        8 | 9 => false,
        10 => {
            let nv = num_vec_of(a);
            !a.start_.is_empty() && a.start_.len() >= (nv.max(0) + 1) as usize && nv >= 0
        }
        11 => {
            let nv = num_vec_of(a);
            nv >= 0 && a.start_.len() >= (nv + 1) as usize && a.start_[nv as usize] <= a.index_.len() as HighsInt
        }
        12 => {
            let nv = num_vec_of(a);
            let vd = vec_dim_of(a);
            if partitioned || g.coin(20) {
                p.d(0.0).d(f64::INFINITY).i(0);
            } else {
                p.d([0.0, 1e-9, 1e-12, 0.5][g.below(4) as usize]).d([1e15, f64::INFINITY, 10.0][g.below(3) as usize]).i(b(g.coin(50)));
            }
            if g.coin(30) && nv >= 0 {
                p.i(nv as i64);
                for j in 0..nv {
                    p.s(format!("c{j}").as_bytes());
                }
            } else {
                p.i(0);
            }
            if g.coin(30) && vd >= 0 {
                p.i(vd as i64);
                for j in 0..vd {
                    p.s(format!("r{j}").as_bytes());
                }
            } else {
                p.i(0);
            }
            nv >= 0 && vd >= 0
        }
        13 => {
            p.s(if g.coin(50) { b"" } else { b"A " });
            p.d([1e-9, 0.0, 1e-12, 0.5][g.below(4) as usize]).d([1e15, 10.0, f64::INFINITY][g.below(3) as usize]);
            true
        }
        14 => {
            p.d([1e-9, 0.0, 1e-12, 0.5][g.below(4) as usize]).d([1e15, 10.0, f64::INFINITY][g.below(3) as usize]);
            true
        }
        15 | 16 => {
            p.i(g.range_i64(0, 20));
            valid && if op == 15 { colwise } else { rowwise_any }
        }
        17 | 18 => {
            let dim = if op == 17 { nc } else { nr };
            p.i(g.below(dim.max(1) as u64) as i64).d(m_value(g));
            valid && dim > 0
        }
        19 => {
            let c = (0..10).map(|_| if g.coin(70) { 2f64.powi(g.range_i64(-8, 8) as i32) } else { m_value(g) }).collect::<Vec<_>>();
            let r = (0..10).map(|_| if g.coin(70) { 2f64.powi(g.range_i64(-8, 8) as i32) } else { m_value(g) }).collect::<Vec<_>>();
            p.vd(&c).vd(&r);
            true
        }
        20..=23 => valid && st.scale.col.len() as i64 >= nc && st.scale.row.len() as i64 >= nr,
        24 => {
            let k2 = other(g);
            let b2 = &st.m[k2];
            let bc = b2.num_col_ as i64;
            let from = g.range_i64(0, bc.max(0));
            let to = g.range_i64(from - 1, bc - 1);
            p.i(k2 as i64).i(from).i(to);
            m_valid(b2) && b2.format_ == MatrixFormat::Colwise && to + 1 >= from
        }
        25 => {
            let transpose = g.coin(50);
            let (lx, ly) = if transpose { (nr, nc) } else { (nc, nr) };
            p.d(m_value(g)).vd(&vals(g, lx.max(0) as usize)).vd(&vals(g, ly.max(0) as usize)).i(b(transpose));
            valid
        }
        26..=29 => {
            let lx = if op == 26 || op == 28 { nc } else { nr };
            let ly = g.below(4) as usize;
            p.vd(&vals(g, lx.max(0) as usize)).vd(&vals(g, ly));
            valid
        }
        30 => {
            let (l1, l2) = (g.below(3) as usize, g.below(3));
            p.vd(&vals(g, l1)).vi(&(0..l2).map(|i| i as i64).collect::<Vec<_>>());
            p.i([-2, -2, -1, 0, 1][g.below(5) as usize]);
            valid && st.col.size as i64 >= nr
        }
        31 => {
            let k2 = other(g);
            let b2 = &st.m[k2];
            p.i(k2 as i64).i(b(g.coin(20)));
            let part: Vec<i64> = (0..b2.num_col_.max(0)).map(|_| [0, 1, 1, 2][g.below(4) as usize]).collect();
            p.vi(&part);
            m_valid(b2) && b2.format_ == MatrixFormat::Colwise
        }
        32 => {
            let part: Vec<i64> = match &st.track {
                Some(t) if t.k == k && g.coin(70) => t.in_part.iter().map(|&x| x as i64).collect(),
                _ => (0..nc.max(0)).map(|_| g.below(2) as i64).collect(),
            };
            p.vi(&part);
            valid && partitioned
        }
        33 => {
            p.i(b(g.coin(50))).i([-2, -2, -1][g.below(3) as usize]);
            valid && colwise && st.col.size as i64 >= nr && st.res.size as i64 >= nc
        }
        34 | 35 => {
            p.i(b(g.coin(50)));
            let count = st.col.count.max(0) as i64;
            if op == 35 {
                p.d([-f64::INFINITY, 0.05, 0.1, 0.5][g.below(4) as usize]);
                p.i(g.range_i64(0, count));
                p.d([f64::INFINITY, 0.1, 0.5, 0.0][g.below(4) as usize]);
                p.i([-2, -2, -1, 0, 1][g.below(5) as usize]);
            } else {
                p.i([-2, -2, -1][g.below(3) as usize]);
            }
            valid && rowwise_any && hv_valid(&st.res) && st.res.size as i64 == nc && hv_rows_ok(&st.col, a.num_row_)
        }
        36 => {
            let t = match &st.track {
                Some(t) if t.k == k && st.version[t.k] == t.versions.0 && st.version[t.src] == t.versions.1 => t,
                _ => return None,
            };
            let ins: Vec<i64> = (0..nc).filter(|&c| t.in_part[c as usize]).collect();
            let outs: Vec<i64> = (0..nc).filter(|&c| !t.in_part[c as usize]).collect();
            let pick = |g: &mut Gen, v: &[i64]| -> i64 {
                if v.is_empty() || g.coin(15) {
                    nc + g.below(3) as i64
                } else {
                    v[g.below(v.len() as u64) as usize]
                }
            };
            let var_in = pick(g, &ins);
            let var_out = pick(g, &outs);
            p.i(var_in).i(var_out).i(t.src as i64);
            valid && partitioned && var_in != var_out
        }
        37 => {
            let use_col = g.below((nc + nr).max(1) as u64) as i64;
            p.vd(&vals(g, nr.max(0) as usize)).i(use_col);
            valid && colwise && nc + nr > 0 && st.col.size as i64 >= nr
        }
        38 => {
            p.i(g.below((nc + nr).max(1) as u64) as i64).d(m_value(g));
            valid && colwise && nc + nr > 0 && hv_valid(&st.res) && st.res.size as i64 >= nr
        }
        39 | 40 => {
            let len = (nc.max(0) + g.below(2) as i64) as usize;
            if op == 39 {
                p.vd(&vals(g, len));
            } else {
                gen_cd_vec(g, &mut p, len);
            }
            let count = st.col.count.max(0) as i64;
            p.i(g.range_i64(0, count)).i([-2, -1, 0, 1][g.below(4) as usize]);
            valid && rowwise_any && hv_rows_ok(&st.col, a.num_row_)
        }
        41 => {
            let variant = g.below(3) as i64;
            let row = g.below(nr.max(1) as u64) as i64;
            p.i(variant).i(row).d(if g.coin(20) { 0.0 } else { m_value(g) });
            let ok = valid && rowwise_any && nr > 0;
            let (s, e) = if ok { (a.start_[row as usize] as i64, a.start_[row as usize + 1] as i64) } else { (0, 0) };
            p.i(g.range_i64(s, e));
            match variant {
                0 => {
                    p.vd(&vals(g, nc.max(0) as usize));
                }
                1 => gen_cd_vec(g, &mut p, nc.max(0) as usize),
                _ => {
                    p.i(nc.max(0));
                }
            }
            ok
        }
        42 => num_vec_of(a) >= 0,
        43 => {
            let nv = num_vec_of(a);
            nv >= 0 && a.start_.len() >= (nv + 1) as usize && a.start_[nv as usize] >= 0
        }
        44 => true,
        45 | 46 => {
            // Sized for the matrix to be priced or collected into.
            let size = match g.below(3) {
                0 => g.below(9) as i64,
                1 => nr.max(0),
                _ => nc.max(0),
            };
            p.i(size);
            let mut v = HVector::default();
            v.setup(size as HighsInt);
            gen_fill(g, &mut p, &v, false);
            p.i(b(g.coin(8)));
            true
        }
        47 => {
            p.i(b(g.coin(50)));
            valid && !partitioned
        }
        _ => unreachable!(),
    };
    ok.then_some(p)
}

/// Bookkeeping after an operation: versions and the tracked partition.
fn after_matrix_op(st: &mut MState, one: &Prog) {
    let op = one.ia[0];
    let k = one.ia[1] as usize;
    let read_only = matches!(op, 1 | 5 | 6 | 10 | 11 | 13 | 14 | 19 | 25..=30 | 32..=35 | 37..=42 | 44..=46);
    if op == 7 {
        // the deletion that follows the collection
        let pos = one.ia.iter().rposition(|&x| x == 8 || x == 9).unwrap();
        let k2 = one.ia[pos + 1] as usize;
        st.version[k2] += 1;
    } else if !read_only {
        st.version[k] += 1;
    }
    if op == 31 {
        let src = one.ia[2] as usize;
        let all = one.ia[3] != 0;
        let n = one.ia[4] as usize;
        let in_part = (0..n).map(|j| all || one.ia[5 + j] != 0).collect();
        st.track = Some(PartTrack { k, src, in_part, versions: (st.version[k], st.version[src]) });
    }
    if op == 36 {
        let (var_in, var_out) = (one.ia[2], one.ia[3]);
        if let Some(t) = st.track.as_mut() {
            let nc = t.in_part.len() as i64;
            if var_in < nc {
                t.in_part[var_in as usize] = false;
            }
            if var_out < nc {
                t.in_part[var_out as usize] = true;
            }
            t.versions.0 = st.version[k];
        }
    }
}

/// Deterministic matrix programs: row pricing that switches to the dense
/// result at once (switch density 0), on rows with unsorted columns, so
/// that the order of the result's index shows which path was taken.
fn matrix_edge_programs() -> Vec<Prog> {
    let mut progs = Vec::new();
    for quad in [0i64, 1] {
        for sw in [0.0, 0.1, f64::INFINITY] {
            for expected in [-f64::INFINITY, 0.1, 0.2] {
                let mut p = Prog::default();
                let mut m = HighsSparseMatrix::new();
                m.format_ = MatrixFormat::Rowwise;
                m.num_col_ = 6;
                m.num_row_ = 3;
                m.start_ = vec![0, 3, 5, 7];
                m.index_ = vec![4, 0, 2, 5, 1, 3, 0];
                m.value_ = vec![1.5, -2.0, 0.25, 3.0, 1e-15, -1.0, 2.0];
                p.i(0).i(0);
                write_matrix(&mut p, &m);
                // column: rows 2, 0, 1; result: empty of size 6
                p.i(45).i(0).i(3).i(3).i(2).d(1.0).i(0).d(-1.0).i(1).d(4.0).i(0);
                p.i(46).i(0).i(6).i(0).i(0);
                p.i(35).i(0).i(quad).d(expected).i(0).d(sw).i(-2);
                p.i(46).i(0).i(6).i(0).i(0);
                p.i(35).i(0).i(quad).d(expected).i(1).d(sw).i(-1);
                progs.push(p);
            }
        }
    }
    progs
}

#[test]
fn sparse_matrix_operations_match() {
    let mut g = Gen::new(504);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 1);
    for (case, p) in matrix_edge_programs().iter().enumerate() {
        check("matrix edges", case as u64, 4, p, 1, run_matrix);
        t.cases += 1;
    }
    let mut hist = [0u64; 48];
    for case in 0..n(300) {
        let mut p = Prog::default();
        let mut st = MState::default();
        // Start from three matrices (often of one shape) and two vectors.
        let shape = (1 + g.below(7) as i64, 1 + g.below(7) as i64);
        for k in 0..5i64 {
            let mut one = Prog::default();
            if k < 3 {
                let (c, r) = if g.coin(50) { shape } else { (g.below(8) as i64, g.below(8) as i64) };
                let f = 1 + g.below(2) as i64;
                one.i(0).i(k);
                write_matrix(&mut one, &gen_matrix(&mut g, f, c, r));
            } else {
                let size = if g.coin(50) { shape.0 } else { shape.1 };
                one.i(42 + k).i(0).i(size);
                let mut v = HVector::default();
                v.setup(size as HighsInt);
                gen_fill(&mut g, &mut one, &v, false);
                one.i(0);
            }
            let mut r = Reader::new(&one);
            let mut o = Dump::default();
            step_matrix(&mut st, &mut r, &mut o, &opt);
            append(&mut p, &one);
        }
        let mut ops = 0;
        let target = 10 + g.below(40);
        let mut attempts = 0;
        while ops < target && attempts < 2000 {
            attempts += 1;
            let Some(one) = gen_matrix_op(&mut g, &st) else { continue };
            let mut r = Reader::new(&one);
            let mut o = Dump::default();
            capture_printf(|| {
                while r.more() {
                    step_matrix(&mut st, &mut r, &mut o, &opt);
                }
            });
            after_matrix_op(&mut st, &one);
            hist[one.ia[0] as usize] += 1;
            if one.ia[0] == 7 {
                hist[*one.ia.iter().rfind(|&&x| x == 8 || x == 9).unwrap() as usize] += 1;
            }
            append(&mut p, &one);
            ops += 1;
        }
        check("matrix", case, 4, &p, 1, run_matrix);
        t.cases += 1;
    }
    report(&t, "HighsSparseMatrix");
    // Every operation must have been exercised.
    let missing: Vec<usize> = (0..48).filter(|&op| hist[op] == 0).collect();
    eprintln!("    operations per kind: {hist:?}");
    assert!(missing.is_empty(), "operations never generated: {missing:?}");
}

// -------------------------------------------------- 5: HighsMatrixUtils --

fn run_matrix_utils(p: &Prog, opt: &HighsOptions) -> Dump {
    let lo = &opt.log_options;
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        let op = r.i();
        o.i("op", op);
        let class_name = r.s();
        let matrix_name = r.s();
        let (vec_dim, num_vec) = (hint(&mut r), hint(&mut r));
        let partitioned = r.i() != 0;
        let mut start: Vec<HighsInt> = r.vi();
        let mut p_end: Vec<HighsInt> = r.vi();
        let mut index: Vec<HighsInt> = r.vi();
        let mut value = r.vd();
        match op {
            0 => {
                let (small, large) = (r.d(), r.d());
                let sum_duplicates = r.i() != 0;
                let s = if partitioned {
                    mu::assess_matrix_partitioned(
                        lo, &class_name, &matrix_name, vec_dim, num_vec, true, &mut start, &mut p_end, &mut index,
                        &mut value, small, large, sum_duplicates, None, None,
                    )
                } else {
                    mu::assess_matrix(
                        lo, &class_name, &matrix_name, vec_dim, num_vec, &mut start, &mut index, &mut value, small,
                        large, sum_duplicates, None, None,
                    )
                };
                o.i("status", s as i64);
            }
            1 => {
                let legal = mu::legal_matrix_dimensions(
                    lo, &class_name, &matrix_name, num_vec, partitioned, &start, &p_end, &index, &value,
                );
                o.i("legal", b(legal));
            }
            _ => {
                let s = mu::trim_matrix_dimensions(
                    lo, &class_name, &matrix_name, num_vec, partitioned, &mut start, &mut p_end, &mut index, &mut value,
                );
                o.i("status", s as i64);
            }
        }
        o.vi("start", &start);
        o.vi("p_end", &p_end);
        o.vi("index", &index);
        o.vd("value", &value);
    }
    o
}

#[test]
fn matrix_utils_match() {
    let mut g = Gen::new(505);
    let mut t = Tally::default();
    for case in 0..n(500) {
        let mut p = Prog::default();
        for _ in 0..1 + g.below(4) {
            let op = g.below(3) as i64;
            let partitioned = g.coin(25);
            let mut m = if g.coin(40) {
                let (c, r) = (g.below(7) as i64, g.below(7) as i64);
                gen_matrix(&mut g, 1, c, r)
            } else {
                gen_messy_matrix(&mut g)
            };
            if m.format_ == MatrixFormat::Rowwise {
                m.format_ = MatrixFormat::Colwise;
                std::mem::swap(&mut m.num_col_, &mut m.num_row_);
            }
            let num_vec = m.num_col_ as i64;
            let vec_dim = if g.coin(10) { g.range_i64(-1, 3) } else { m.num_row_ as i64 };
            // The partition ends: inside each vector, or (rarely) not.
            let mut p_end: Vec<i64> = Vec::new();
            if partitioned {
                for i in 0..num_vec as usize {
                    let (s, e) = (
                        m.start_.get(i).copied().unwrap_or(0) as i64,
                        m.start_.get(i + 1).copied().unwrap_or(0) as i64,
                    );
                    p_end.push(if g.coin(90) && s <= e { g.range_i64(s, e) } else { s - 1 + g.below(3) as i64 * (e - s + 2) });
                }
                if g.coin(10) {
                    p_end.pop();
                }
            }
            let nv_ok = num_vec >= 0;
            let trim_ok = nv_ok && m.start_.len() as i64 >= num_vec + 1 && m.start_[num_vec as usize] >= 0;
            if op == 2 && !trim_ok {
                continue;
            }
            if !nv_ok {
                continue;
            }
            p.i(op).s(if g.coin(50) { b"HighsLp" } else { b"HighsSparseMatrix" }).s(if g.coin(50) { b"" } else { b"LP" });
            p.i(vec_dim).i(num_vec).i(b(partitioned));
            p.vi(&m.start_).vi(&p_end).vi(&m.index_).vd(&m.value_);
            if op == 0 {
                if partitioned || g.coin(20) {
                    p.d(0.0).d(f64::INFINITY).i(0);
                } else {
                    p.d([0.0, 1e-9, 1e-12, 0.5][g.below(4) as usize]);
                    p.d([1e15, f64::INFINITY, 10.0][g.below(3) as usize]);
                    p.i(b(g.coin(50)));
                }
            }
        }
        check("matrix utils", case, 5, &p, 0, run_matrix_utils);
        t.cases += 1;
    }
    report(&t, "HighsMatrixUtils");
}

// ------------------------------------------------------------ 6: HighsLp --

use highs_oracle::dump::dump_model;
use highs_rust::io::filereader::Filereader;
use highs_rust::lp_data::hconst::{HessianFormat, HighsVarType, ObjSense};
use highs_rust::cxx::ub;
use highs_rust::io::highs_io::LogStream as LpLogStream;
use highs_rust::lp_data::hconst::{HighsBasisStatus, HighsPresolveStatus};
use highs_rust::lp_data::highs_lp_utils as hlu;
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::hstruct::{HessianOracleArgs, HighsNameHash, HighsUserScaleData};
use highs_rust::model::highs_hessian::HighsHessian;
use highs_rust::model::highs_hessian_utils as hhu;
use highs_rust::model::highs_model::HighsModel;

fn var_type(v: i64) -> HighsVarType {
    HighsVarType::from_u8(v as u8)
}

fn read_lp(r: &mut Reader, lp: &mut HighsLp) {
    lp.num_col_ = hint(r);
    lp.num_row_ = hint(r);
    lp.col_cost_ = r.vd();
    lp.col_lower_ = r.vd();
    lp.col_upper_ = r.vd();
    lp.row_lower_ = r.vd();
    lp.row_upper_ = r.vd();
    let name = lp.a_matrix_.name_.clone();
    lp.a_matrix_ = read_matrix(r);
    // `read_matrix` in the shim assigns every field, including the name.
    let _ = name;
    lp.sense_ = if r.i() == 1 { ObjSense::Minimize } else { ObjSense::Maximize };
    lp.offset_ = r.d();
    lp.model_name_ = r.s();
    lp.origin_name_ = r.s();
    lp.objective_name_ = r.s();
    lp.col_names_ = (0..r.i()).map(|_| r.s()).collect();
    lp.row_names_ = (0..r.i()).map(|_| r.s()).collect();
    lp.integrality_ = r.vi::<i64>().into_iter().map(var_type).collect();
    lp.scale_.strategy = hint(r);
    lp.scale_.has_scaling = r.i() != 0;
    lp.scale_.num_col = hint(r);
    lp.scale_.num_row = hint(r);
    lp.scale_.cost = r.d();
    lp.scale_.col = r.vd();
    lp.scale_.row = r.vd();
    lp.is_scaled_ = r.i() != 0;
    lp.has_infinite_cost_ = r.i() != 0;
    let m = &mut lp.mods_;
    m.save_non_semi_variable_index = r.vi();
    m.save_inconsistent_semi_variable_index = r.vi();
    m.save_inconsistent_semi_variable_lower_bound_value = r.vd();
    m.save_inconsistent_semi_variable_upper_bound_value = r.vd();
    m.save_inconsistent_semi_variable_type = r.vi::<i64>().into_iter().map(var_type).collect();
    m.save_relaxed_semi_variable_lower_bound_index = r.vi();
    m.save_relaxed_semi_variable_lower_bound_value = r.vd();
    m.save_tightened_semi_variable_upper_bound_index = r.vi();
    m.save_tightened_semi_variable_upper_bound_value = r.vd();
}

#[derive(Clone, Default)]
struct LpState {
    md: [HighsModel; 2],
    ic: hu::HighsIndexCollection,
    /// The program's options: ops change them for the rest of the run, as
    /// the shim's do.
    opt: Option<HighsOptions>,
}

fn log_type_of(v: i64) -> HighsLogType {
    match v {
        1 => HighsLogType::Info,
        2 => HighsLogType::Detailed,
        3 => HighsLogType::Verbose,
        4 => HighsLogType::Warning,
        _ => HighsLogType::Error,
    }
}

fn step_lp(st: &mut LpState, r: &mut Reader, o: &mut Dump, opt: &HighsOptions, dump_every: bool) {
    let lo = &opt.log_options;
    if st.opt.is_none() {
        st.opt = Some(opt.clone());
    }
    let op = r.i();
    o.i("op", op);
    let k = r.i() as usize;
    if op == 20 {
        let path = r.s();
        let quiet = HighsOptions::new();
        quiet.output_flag.set(false);
        let model = &mut st.md[k];
        model.clear();
        if let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) {
            o.i("read", reader.read_model_from_file(&quiet, &path, model) as i64);
        }
        model.lp_.set_matrix_dimensions();
        if dump_every || !r.more() {
            o.s.extend_from_slice(&dump_model(&st.md[0]));
            o.s.extend_from_slice(&dump_model(&st.md[1]));
        }
        return;
    }
    let (first, second) = st.md.split_at_mut(1);
    let (lp, other) = if k == 0 { (&mut first[0].lp_, &mut second[0].lp_) } else { (&mut second[0].lp_, &mut first[0].lp_) };
    match op {
        0 => read_lp(r, lp),
        1 => {
            o.i("eq", b(*lp == *other));
            o.i("equalButForNames", b(lp.equal_but_for_names(other)));
            o.i("equalButForScalingAndNames", b(lp.equal_but_for_scaling_and_names(other)));
            o.i("equalVectors", b(lp.equal_vectors(other)));
            o.i("equalNames", b(lp.equal_names(other)));
            o.i("equalScaling", b(lp.equal_scaling(other)));
        }
        2 => {
            let inf = r.d();
            o.i("hasInfiniteCost", b(lp.has_infinite_cost(inf)));
            o.i("hasSemiVariables", b(lp.has_semi_variables()));
            o.i("hasMods", b(lp.has_mods()));
            o.i("needsMods", b(lp.needs_mods(inf)));
            o.i("isMip", b(lp.is_mip()));
        }
        3 => {
            let x = r.vd();
            o.d("objectiveValue", lp.objective_value(&x));
            dcd(o, "objectiveCDoubleValue", &lp.objective_cdouble_value(&x));
        }
        4 => lp.reset_scale(),
        5 => lp.exact_resize(),
        6 => o.i("okNames", b(lp.ok_names())),
        7 => lp.flip_objective_and_sense(),
        8 => lp.clear_scaling(),
        9 => lp.apply_scale(),
        10 => lp.unapply_scale(),
        11 => lp.move_back_lp_and_unapply_scaling(other),
        12 | 13 => {
            let rc = read_ic(r, &mut st.ic);
            o.i("create", rc as i64);
            if op == 12 {
                lp.delete_cols(&st.ic);
            } else {
                lp.delete_rows(&st.ic);
            }
        }
        14 => {
            let m = r.s();
            o.i("legal", b(lp.legal_dimensions(&m, lo)));
        }
        15 => o.i("status", lp.trim_dimensions(lo) as i64),
        16 => lp.unapply_mods(),
        17 => lp.set_matrix_dimensions(),
        18 => lp.clear(),
        19 => lp.set_format(format_of(r.i())),
        21 => {
            lp.scale_.strategy = hint(r);
            lp.scale_.has_scaling = r.i() != 0;
            lp.scale_.num_col = hint(r);
            lp.scale_.num_row = hint(r);
            lp.scale_.cost = r.d();
            lp.scale_.col = r.vd();
            lp.scale_.row = r.vd();
        }
        22..=46 => step_lp_utils(op, lp, &mut st.ic, st.opt.as_mut().unwrap(), r, o),
        47..=59 => step_lp_files(op, lp, other, &mut st.ic, st.opt.as_mut().unwrap(), r, o),
        _ => unreachable!(),
    }
    if dump_every || !r.more() {
        o.s.extend_from_slice(&dump_model(&st.md[0]));
        o.s.extend_from_slice(&dump_model(&st.md[1]));
    }
}

/// Ops 22-46: the HighsLpUtils functions on one LP.
fn step_lp_utils(op: i64, lp: &mut HighsLp, ic: &mut hu::HighsIndexCollection, so: &mut HighsOptions, r: &mut Reader, o: &mut Dump) {
    match op {
        22 | 23 => {
            so.infinite_cost = r.d();
            so.infinite_bound = r.d();
            so.small_matrix_value = r.d();
            so.large_matrix_value = r.d();
            let status = if op == 22 { hlu::assess_lp(lp, so) } else { lp.assess(so) };
            o.i("status", status as i64);
        }
        24 => {
            let mut made = false;
            o.i("status", hlu::assess_semi_variables(lp, so, &mut made) as i64);
            o.i("made", b(made));
        }
        25 => {
            let mut made = false;
            hlu::relax_semi_variables(lp, &mut made);
            o.i("made", b(made));
        }
        26 => {
            let x = r.vd();
            so.primal_feasibility_tolerance = r.d();
            o.i("active", b(hlu::active_modified_upper_bounds(so, lp, &x)));
        }
        27 => {
            so.primal_feasibility_tolerance = r.d();
            o.i("status", hlu::clean_bounds(so, lp) as i64);
        }
        28 | 29 => {
            let mut data = HighsUserScaleData::default();
            let (os, bs) = (hint(r), hint(r));
            let (ic_, ib, sm, lg) = (r.d(), r.d(), r.d(), r.d());
            data.initialise(os, bs, ic_, ib, sm, lg);
            if op == 28 {
                o.i("status", hlu::user_scale_lp_checked(lp, &mut data, &so.log_options) as i64);
            } else {
                hlu::user_scale_lp(lp, &mut data, r.i() != 0);
                let mut m = Vec::new();
                o.i("warning", b(data.scale_warning(&mut m)));
                o.str("wmsg", &m);
                let mut m = Vec::new();
                o.i("error", b(data.scale_error(&mut m)));
                o.str("emsg", &m);
            }
            o.i("ninfc", data.num_infinite_costs as i64);
            o.i("ninfcb", data.num_infinite_col_bounds as i64);
            o.i("ninfrb", data.num_infinite_row_bounds as i64);
            o.i("nsmall", data.num_small_matrix_values as i64);
            o.i("nlarge", data.num_large_matrix_values as i64);
        }
        30 | 31 => {
            so.simplex_scale_strategy = hint(r);
            so.allowed_matrix_scale_factor = hint(r);
            so.highs_analysis_level = hint(r);
            if op == 30 {
                o.i("new", b(hlu::consider_scaling(so, lp)));
            } else {
                hlu::scale_lp(so, lp, r.i() != 0);
            }
        }
        32 => {
            let c = hint(r);
            o.i("status", hlu::apply_scaling_to_lp_col(lp, c, r.d()) as i64);
        }
        33 => {
            let rr = hint(r);
            o.i("status", hlu::apply_scaling_to_lp_row(lp, rr, r.d()) as i64);
        }
        34 => {
            let mut sol = HighsSolution::default();
            sol.col_value = r.vd();
            sol.col_dual = r.vd();
            sol.row_value = r.vd();
            sol.row_dual = r.vd();
            hlu::unscale_solution(&mut sol, &lp.scale_);
            o.vd("col_value", &sol.col_value);
            o.vd("col_dual", &sol.col_dual);
            o.vd("row_value", &sol.row_value);
            o.vd("row_dual", &sol.row_dual);
        }
        35 => {
            let n = hint(r);
            let (c, l, u) = (r.vd(), r.vd(), r.vd());
            hlu::append_cols_to_lp_vectors(lp, n, &c, &l, &u);
        }
        36 => {
            let n = hint(r);
            let (l, u) = (r.vd(), r.vd());
            hlu::append_rows_to_lp_vectors(lp, n, &l, &u);
        }
        37 => {
            let mut sc = r.vd();
            o.i("create", read_ic(r, ic) as i64);
            hlu::delete_scale(&mut sc, ic);
            o.vd("scale", &sc);
        }
        38 => {
            let (row, col) = (hint(r), hint(r));
            let (v, small) = (r.d(), r.d());
            o.i("status", hlu::change_lp_matrix_coeff(&so.log_options, lp, row, col, v, small) as i64);
        }
        39 => {
            o.i("create", read_ic(r, ic) as i64);
            let types: Vec<HighsVarType> = r.vi::<i64>().into_iter().map(var_type).collect();
            o.i("status", hlu::change_lp_integrality(lp, ic, &types, so) as i64);
        }
        40 => {
            o.i("create", read_ic(r, ic) as i64);
            let c = r.vd();
            hlu::change_lp_costs(lp, ic, &c, r.d());
        }
        41 | 42 => {
            o.i("create", read_ic(r, ic) as i64);
            let (l, u) = (r.vd(), r.vd());
            if op == 41 {
                hlu::change_lp_col_bounds(lp, ic, &l, &u);
            } else {
                hlu::change_lp_row_bounds(lp, ic, &l, &u);
            }
        }
        43 => {
            o.i("numInt", hlu::get_num_int(lp) as i64);
            let (f, t) = (hint(r), hint(r));
            let n = lp.num_col_ as usize + 1;
            let (mut a, mut bl, mut c) = (vec![-1.0; n], vec![-1.0; n], vec![-1.0; n]);
            hlu::get_lp_costs(lp, f, t, &mut a);
            let with_upper = r.i() != 0;
            hlu::get_lp_col_bounds(lp, f, t, Some(&mut bl), if with_upper { Some(&mut c) } else { None });
            o.vd("costs", &a);
            o.vd("lower", &bl);
            o.vd("upper", &c);
            let (fr, tr) = (hint(r), hint(r));
            let m = lp.num_row_ as usize + 1;
            let (mut d, mut e) = (vec![-1.0; m], vec![-1.0; m]);
            let with_lower = r.i() != 0;
            hlu::get_lp_row_bounds(lp, fr, tr, if with_lower { Some(&mut d) } else { None }, Some(&mut e));
            o.vd("rlower", &d);
            o.vd("rupper", &e);
            let (row, col) = (hint(r), hint(r));
            o.d("coeff", hlu::get_lp_matrix_coefficient(lp, row, col));
        }
        44 => hlu::report_lp(&so.log_options, lp, log_type_of(r.i())),
        45 => hlu::analyse_lp(&so.log_options, lp),
        46 => o.str("type", hlu::highs_var_type_int_to_string(hint(r)).as_bytes()),
        _ => unreachable!(),
    }
}

/// The column indices that the LP's mods record are columns of the LP.
fn mods_in_range(lp: &HighsLp) -> bool {
    let m = &lp.mods_;
    let nc = lp.num_col_;
    [
        &m.save_non_semi_variable_index,
        &m.save_inconsistent_semi_variable_index,
        &m.save_relaxed_semi_variable_lower_bound_index,
        &m.save_tightened_semi_variable_upper_bound_index,
    ]
    .iter()
    .all(|v| v.iter().all(|&c| c >= 0 && c < nc))
}

/// Domain and arguments of ops 22-46 (see `step_lp_utils`).
fn gen_lp_utils_op(g: &mut Gen, p: &mut Prog, op: i64, lp: &HighsLp, valid: bool) -> bool {
    let (nc, nr) = (lp.num_col_ as i64, lp.num_row_ as i64);
    let colwise = lp.a_matrix_.format_ == MatrixFormat::Colwise;
    let pick = |g: &mut Gen, v: &[f64]| v[g.below(v.len() as u64) as usize];
    match op {
        22 | 23 => {
            p.d(pick(g, &[1e20, 1e15, 10.0, f64::INFINITY]));
            p.d(pick(g, &[1e20, 1e10, 5.0, f64::INFINITY]));
            p.d(pick(g, &[1e-9, 0.1, 0.5]));
            p.d(pick(g, &[1e15, 1e3, 20.0]));
            valid
        }
        // assessSemiVariables reads the first entries of the mods' index
        // vectors, which earlier ops may have left out of range.
        24 => valid && mods_in_range(lp),
        25 => valid,
        26 => {
            let x: Vec<f64> = (0..nc.max(0) as usize)
                .map(|j| {
                    let u = lp.col_upper_.get(j).copied().unwrap_or(0.0);
                    if g.coin(40) && u.is_finite() {
                        u - pick(g, &[0.0, 1e-8, 0.3, 4.0, 0.5])
                    } else {
                        m_value(g)
                    }
                })
                .collect();
            p.vd(&x).d(pick(g, &[1e-7, 0.5, 10.0]));
            let ix = &lp.mods_.save_tightened_semi_variable_upper_bound_index;
            valid && ix.iter().all(|&c| c >= 0 && (c as i64) < nc)
        }
        27 => {
            p.d(pick(g, &[1e-7, 0.5, 10.0]));
            valid
        }
        28 | 29 => {
            p.i(g.range_i64(-3, 3)).i(if g.coin(40) { 0 } else { g.range_i64(-3, 3) });
            p.d(pick(g, &[1e20, 1e5, f64::INFINITY])).d(pick(g, &[1e20, 1e5]));
            p.d(pick(g, &[1e-9, 0.1])).d(pick(g, &[1e15, 1e3]));
            if op == 29 {
                p.i(b(g.coin(60)));
            }
            valid
        }
        30 | 31 => {
            let level = pick(g, &[0.0, 1.0, 2.0, 3.0, 1.0]) as i64;
            p.i(g.range_i64(0, 5)).i(g.range_i64(0, 20)).i(level);
            if op == 31 {
                p.i(b(g.coin(50)));
            }
            // analyseLp reads `rowCatK[-1]` for an LP without rows.
            valid && colwise && (op == 30 || nc > 0) && (op == 31 || level & 1 == 0 || nr > 0)
        }
        32 | 33 => {
            let n = if op == 32 { nc } else { nr };
            p.i(g.range_i64(-1, n)).d(pick(g, &[2.0, 0.5, -2.0, 0.0, 3.0, -0.25]));
            valid
        }
        34 => {
            let s = &lp.scale_;
            let (sc, sr) = (s.num_col as i64, s.num_row as i64);
            let ok = sc >= 0 && sr >= 0 && s.col.len() as i64 >= sc && s.row.len() as i64 >= sr;
            let (sc, sr) = (sc.max(0) as usize, sr.max(0) as usize);
            p.vd(&vals(g, sc)).vd(&vals(g, sc)).vd(&vals(g, sr)).vd(&vals(g, sr));
            ok
        }
        35 => {
            let n = g.below(4) as usize;
            p.i(n as i64).vd(&vals(g, n)).vd(&vals(g, n)).vd(&vals(g, n));
            nc >= 0
        }
        36 => {
            let n = g.below(4) as usize;
            p.i(n as i64).vd(&vals(g, n)).vd(&vals(g, n));
            nr >= 0
        }
        37 => {
            let len = g.below(8) as usize;
            p.vd(&vals(g, len));
            gen_ok_ic(g, p, len as i64);
            true
        }
        38 => {
            let (row, col) = (g.below(nr.max(1) as u64) as i64, g.below(nc.max(1) as u64) as i64);
            p.i(row).i(col).d(pick(g, &[0.0, 1e-12, 2.5, -1.0, 1e-3, 1e-2, -1e-2])).d(pick(g, &[1e-9, 1e-2]));
            valid && colwise && nr > 0 && nc > 0
        }
        39 => {
            gen_ok_ic(g, p, nc.max(0));
            let t: Vec<i64> = (0..nc.max(0)).map(|_| if g.coin(50) { 0 } else { g.below(4) as i64 }).collect();
            p.vi(&t);
            valid
        }
        40 => {
            gen_ok_ic(g, p, nc.max(0));
            let c: Vec<f64> = (0..nc.max(0)).map(|_| if g.coin(15) { pick(g, &[1e20, -1e25, f64::INFINITY]) } else { m_value(g) }).collect();
            p.vd(&c).d(pick(g, &[1e20, 10.0]));
            valid
        }
        41 | 42 => {
            let n = if op == 41 { nc } else { nr }.max(0);
            gen_ok_ic(g, p, n);
            p.vd(&vals(g, n as usize)).vd(&vals(g, n as usize));
            valid
        }
        43 => {
            let rc = |g: &mut Gen| g.below(nc.max(1) as u64) as i64;
            let rr = |g: &mut Gen| g.below(nr.max(1) as u64) as i64;
            let (f, t) = (rc(g), rc(g));
            p.i(f).i(t).i(b(g.coin(70)));
            let (fr, tr) = (rr(g), rr(g));
            p.i(fr).i(tr).i(b(g.coin(70)));
            let (row, col) = (rr(g), rc(g));
            p.i(row).i(col);
            valid && colwise && nc > 0 && nr > 0
        }
        44 => {
            p.i(g.range_i64(1, 5));
            valid && colwise
        }
        // analyseMatrixSparsity reads `rowCatK[-1]` for columns without rows.
        45 => valid && colwise && (nc == 0 || nr > 0),
        46 => {
            p.i(g.range_i64(-2, 7));
            true
        }
        _ => unreachable!(),
    }
}

fn dump_solution(o: &mut Dump, s: &HighsSolution) {
    o.i("sol.value_valid", b(s.value_valid));
    o.i("sol.dual_valid", b(s.dual_valid));
    o.vd("sol.col_value", &s.col_value);
    o.vd("sol.col_dual", &s.col_dual);
    o.vd("sol.row_value", &s.row_value);
    o.vd("sol.row_dual", &s.row_dual);
}

fn dump_basis(o: &mut Dump, x: &HighsBasis) {
    o.i("basis.valid", b(x.valid));
    o.i("basis.alien", b(x.alien));
    o.i("basis.useful", b(x.useful));
    o.i("basis.was_alien", b(x.was_alien));
    o.i("basis.debug_id", x.debug_id as i64);
    o.i("basis.debug_update_count", x.debug_update_count as i64);
    o.str("basis.debug_origin_name", &x.debug_origin_name);
    let c: Vec<i64> = x.col_status.iter().map(|&v| v as i64).collect();
    let r: Vec<i64> = x.row_status.iter().map(|&v| v as i64).collect();
    o.vi("basis.col_status", &c);
    o.vi("basis.row_status", &r);
}

fn read_basis_statuses(r: &mut Reader) -> Vec<HighsBasisStatus> {
    r.vi::<i64>()
        .into_iter()
        .map(|v| match v as u8 {
            0 => HighsBasisStatus::Lower,
            1 => HighsBasisStatus::Basic,
            2 => HighsBasisStatus::Upper,
            3 => HighsBasisStatus::Zero,
            _ => HighsBasisStatus::Nonbasic,
        })
        .collect()
}

fn presolve_status_of(v: i64) -> HighsPresolveStatus {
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

/// Ops 47-59: solution and basis files, quad values and the remaining
/// HighsLpUtils functions.
fn step_lp_files(
    op: i64,
    lp: &mut HighsLp,
    other: &mut HighsLp,
    ic: &mut hu::HighsIndexCollection,
    so: &mut HighsOptions,
    r: &mut Reader,
    o: &mut Dump,
) {
    match op {
        47 => {
            let path = r.s();
            let style = hint(r);
            let mut sol = HighsSolution::default();
            let mut basis = HighsBasis::default();
            sol.col_value = r.vd();
            basis.valid = r.i() != 0;
            o.i("status", hlu::read_solution_file(&path, so, lp, &mut basis, &mut sol, style) as i64);
            dump_solution(o, &sol);
            dump_basis(o, &basis);
        }
        48 => {
            let path = r.s();
            let mut basis = HighsBasis::default();
            basis.col_status = read_basis_statuses(r);
            basis.row_status = read_basis_statuses(r);
            o.i("status", hlu::read_basis_file(&so.log_options, lp, &mut basis, &path) as i64);
            dump_basis(o, &basis);
        }
        49 => {
            let where_ = r.i();
            let _path = r.s();
            let mut basis = HighsBasis::default();
            basis.valid = r.i() != 0;
            basis.col_status = read_basis_statuses(r);
            basis.row_status = read_basis_statuses(r);
            let buf = Rc::new(RefCell::new(Vec::<u8>::new()));
            let file = match where_ {
                0 => Some(LpLogStream::Writer(buf.clone())),
                1 => Some(LpLogStream::Stdout),
                _ => None,
            };
            hlu::write_basis_file(file.as_ref(), so, lp, &basis);
            if where_ == 0 {
                o.str("file", &buf.borrow());
            }
        }
        50 => {
            let mut sol = HighsSolution::default();
            sol.row_dual = r.vd();
            sol.col_dual = r.vd();
            o.i("status", hlu::calculate_col_duals_quad(lp, &mut sol) as i64);
            o.vd("col_dual", &sol.col_dual);
        }
        51 => {
            let (x, mut y) = (r.vd(), r.vd());
            let report_row = hint(r);
            o.i("status", hlu::calculate_row_values_quad(lp, &x, &mut y, report_row) as i64);
            o.vd("row_value", &y);
        }
        52 => hlu::report_presolve_reductions(&so.log_options, presolve_status_of(r.i()), lp, other),
        53 => o.i("LiDSE", b(hlu::is_less_infeasible_dse_candidate(&so.log_options, lp))),
        54 => {
            let mut sol = HighsSolution::default();
            sol.value_valid = r.i() != 0;
            sol.col_value = r.vd();
            sol.row_value = r.vd();
            *other = hlu::without_semi_variables(lp, &mut sol, r.d());
            dump_solution(o, &sol);
        }
        55 => hlu::remove_rows_of_count_one(&so.log_options, lp),
        56 | 57 => {
            o.i("create", read_ic(r, ic) as i64);
            let dim = ic.dimension_;
            let mut give = [false; 3];
            let mut d: [Vec<f64>; 3] = Default::default();
            for j in 0..3 {
                give[j] = r.i() != 0;
                d[j] = r.vd();
            }
            let mut want = [false; 6];
            for w in want.iter_mut() {
                *w = r.i() != 0;
            }
            let nnz = lp.a_matrix_.num_nz() as usize;
            let mut sv: [Vec<f64>; 3] = [vec![-1.0; dim as usize + 1], vec![-1.0; dim as usize + 1], vec![-1.0; dim as usize + 1]];
            let mut st: Vec<HighsInt> = vec![-1; dim as usize + 1];
            let mut ix: Vec<HighsInt> = vec![-1; nnz + 1];
            let mut va: Vec<f64> = vec![-1.0; nnz + 1];
            let (mut num_sub, mut num_nz): (HighsInt, HighsInt) = (-5, -5);
            {
                let [s0, s1, s2] = &mut sv;
                let mut out = hlu::SubVectorsOut {
                    data0: want[0].then_some(s0.as_mut_slice()),
                    data1: want[1].then_some(s1.as_mut_slice()),
                    data2: want[2].then_some(s2.as_mut_slice()),
                    matrix_start: want[3].then_some(st.as_mut_slice()),
                    matrix_index: want[4].then_some(ix.as_mut_slice()),
                    matrix_value: want[5].then_some(va.as_mut_slice()),
                };
                let data = |j: usize| give[j].then_some(d[j].as_slice());
                let f = if op == 56 { hlu::get_sub_vectors } else { hlu::get_sub_vectors_transpose };
                f(ic, dim, data(0), data(1), data(2), &lp.a_matrix_, &mut num_sub, &mut out, &mut num_nz);
            }
            o.i("num_sub", num_sub as i64);
            o.i("num_nz", num_nz as i64);
            for v in &sv {
                o.vd("sv", v);
            }
            o.vi("start", &st);
            o.vi("index", &ix);
            o.vd("value", &va);
        }
        58 => {
            let message = r.s();
            so.primal_feasibility_tolerance = r.d();
            so.mip_feasibility_tolerance = r.d();
            so.solve_relaxation = r.i() != 0;
            let mut sol = HighsSolution::default();
            sol.value_valid = r.i() != 0;
            sol.col_value = r.vd();
            sol.row_value = r.vd();
            let (mut valid, mut integral, mut feasible) = (true, true, true);
            let status = hlu::assess_lp_primal_solution(&message, so, lp, &sol, &mut valid, &mut integral, &mut feasible);
            o.i("status", status as i64);
            o.i("valid", b(valid));
            o.i("integral", b(integral));
            o.i("feasible", b(feasible));
        }
        59 => {
            let as_mip = r.i() != 0;
            so.primal_feasibility_tolerance = r.d();
            so.mip_feasibility_tolerance = r.d();
            let (primal, lower, upper) = (r.d(), r.d(), r.d());
            let t = var_type(r.i());
            let (mut ci, mut ii) = (-1.0, -1.0);
            hlu::assess_col_primal_solution(as_mip, so, primal, lower, upper, t, &mut ci, &mut ii);
            o.d("col_infeasibility", ci);
            o.d("integer_infeasibility", ii);
        }
        _ => unreachable!(),
    }
}

thread_local! {
    /// Files written for the programs of the current case.
    static CASE_FILES: RefCell<Vec<std::path::PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// A new temporary file path (the file is removed by `remove_case_files`).
fn case_file_path() -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let k = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("highs-oracle5-{}-{k}.txt", std::process::id()));
    CASE_FILES.with(|f| f.borrow_mut().push(path.clone()));
    path
}

fn write_case_file(text: &[u8]) -> Vec<u8> {
    let path = case_file_path();
    std::fs::write(&path, text).unwrap();
    path.to_str().unwrap().as_bytes().to_vec()
}

fn remove_case_files() {
    CASE_FILES.with(|f| {
        for p in f.borrow_mut().drain(..) {
            let _ = std::fs::remove_file(p);
        }
    });
}

fn names_or(names: &[Vec<u8>], n: i64, prefix: &str) -> Vec<Vec<u8>> {
    if names.len() == n.max(0) as usize {
        names.to_vec()
    } else {
        (0..n.max(0)).map(|j| format!("{prefix}{j}").into_bytes()).collect()
    }
}

fn num_text(g: &mut Gen) -> Vec<u8> {
    if g.coin(3) {
        return [b"inf".as_ref(), b"-inf", b"1e400", b"nan", b"x"][g.below(5) as usize].to_vec();
    }
    match g.below(6) {
        0 => b"0".to_vec(),
        1 => g.range_i64(-5, 5).to_string().into_bytes(),
        2 => format!("{:e}", m_value(g)).into_bytes(),
        3 => format!("{}", m_value(g)).into_bytes(),
        4 => format!("{:.17}", m_value(g)).into_bytes(),
        _ => format!("{}.5", g.range_i64(-3, 3)).into_bytes(),
    }
}

fn line(parts: &[&[u8]]) -> Vec<u8> {
    parts.join(&b' ')
}

/// The basis section of a solution file, or a basis file.
fn basis_lines(g: &mut Gen, cn: &[Vec<u8>], rn: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let v1 = g.coin(8);
    let mut l: Vec<Vec<u8>> = Vec::new();
    let version: &[u8] = if v1 { b"v1" } else if g.coin(4) { b"v3" } else { b"v2" };
    l.push(line(&[b"HiGHS_basis_file", version]));
    if g.coin(8) {
        l.push(b"None".to_vec());
        return l;
    }
    l.push(b"Valid".to_vec());
    let status = |g: &mut Gen| -> Vec<u8> {
        if g.coin(2) {
            [b"257".as_ref(), b"-255", b"7", b"x"][g.below(4) as usize].to_vec()
        } else {
            g.below(5).to_string().into_bytes()
        }
    };
    for (what, names) in [(b"Columns".as_ref(), cn), (b"Rows".as_ref(), rn)] {
        let n = names.len() as i64 + if g.coin(8) { g.range_i64(-1, 1) } else { 0 };
        l.push(line(&[b"#", what, n.to_string().as_bytes()]));
        for name in names {
            let s = status(g);
            l.push(if v1 { s } else { line(&[name, &s]) });
        }
    }
    l
}

/// A solution file for the LP (raw, sparse, partial or MIPLIB), possibly
/// damaged.
fn gen_solution_text(g: &mut Gen, lp: &HighsLp) -> Vec<u8> {
    let (nc, nr) = (lp.num_col_ as i64, lp.num_row_ as i64);
    let cn = names_or(&lp.col_names_, nc, "c");
    let rn = names_or(&lp.row_names_, nr, "r");
    let mut l: Vec<Vec<u8>> = Vec::new();
    let kind = g.below(100);
    if kind < 12 {
        l.push(line(&[b"=obj=", &num_text(g)]));
        for name in &cn {
            if g.coin(60) {
                let v = num_text(g);
                l.push(line(&[name, &v]));
            }
        }
    } else {
        for t in [b"Model status".as_ref(), b"Optimal", b"", b"# Primal solution values"] {
            l.push(t.to_vec());
        }
        if g.coin(8) {
            l.push(b"None".to_vec());
        } else {
            l.push(b"Feasible".to_vec());
            l.push(line(&[b"Objective", &num_text(g)]));
            if g.coin(15) {
                l.push(line(&[[b"Objective_bound".as_ref(), b"MIP_rel_gap"][g.below(2) as usize], &num_text(g)]));
            }
            if kind < 27 {
                let chosen: Vec<usize> = (0..cn.len()).filter(|_| g.coin(50)).collect();
                let qualifier: &[u8] = [b"".as_ref(), b" partial", b" PARTIAL", b" sparse", b" other"][g.below(5) as usize];
                let mut h = format!("# Columns -{}", chosen.len()).into_bytes();
                h.extend_from_slice(qualifier);
                l.push(h);
                for &j in &chosen {
                    let v = num_text(g);
                    if g.coin(60) {
                        l.push(line(&[&cn[j], &v, j.to_string().as_bytes()]));
                    } else {
                        l.push(line(&[&cn[j], &v]));
                    }
                }
            } else {
                l.push(format!("# Columns {nc}").into_bytes());
                for name in &cn {
                    let v = num_text(g);
                    l.push(line(&[name, &v]));
                }
                l.push(format!("# Rows {nr}").into_bytes());
                for name in &rn {
                    let v = num_text(g);
                    l.push(line(&[name, &v]));
                }
                l.push(Vec::new());
                l.push(b"# Dual solution values".to_vec());
                if g.coin(15) {
                    l.push(b"None".to_vec());
                } else {
                    l.push(b"Feasible".to_vec());
                    l.push(format!("# Columns {nc}").into_bytes());
                    for name in &cn {
                        let v = num_text(g);
                        l.push(line(&[name, &v]));
                    }
                    l.push(format!("# Rows {nr}").into_bytes());
                    for name in &rn {
                        let v = num_text(g);
                        l.push(line(&[name, &v]));
                    }
                }
                if g.coin(90) {
                    l.push(Vec::new());
                    l.push(b"# Basis".to_vec());
                    l.extend(basis_lines(g, &cn, &rn));
                }
            }
        }
    }
    damage(g, l)
}

/// Joins the lines and damages the text now and then.
fn damage(g: &mut Gen, mut l: Vec<Vec<u8>>) -> Vec<u8> {
    let damaged = g.coin(45);
    if damaged && !l.is_empty() {
        if g.coin(10) {
            let k = g.below(l.len() as u64) as usize;
            l.remove(k);
        }
        if g.coin(5) && !l.is_empty() {
            let k = g.below(l.len() as u64) as usize;
            let d = l[k].clone();
            l.insert(k, d);
        }
        if g.coin(6) && !l.is_empty() {
            let k = g.below(l.len() as u64) as usize;
            l[k].extend((0..85).map(|i| b'a' + (i % 26) as u8));
        }
        if g.coin(6) && !l.is_empty() {
            let k = g.below(l.len() as u64) as usize;
            l[k].push(b' ');
        }
        if g.coin(15) && !l.is_empty() {
            // Replace one token.
            let k = g.below(l.len() as u64) as usize;
            let mut parts: Vec<Vec<u8>> = l[k].split(|&c| c == b' ').map(|p| p.to_vec()).collect();
            let j = g.below(parts.len() as u64) as usize;
            parts[j] = STREAM_TOKENS[g.below(STREAM_TOKENS.len() as u64) as usize].to_vec();
            l[k] = parts.join(&b' ');
        }
    }
    let sep: &[u8] = if g.coin(3) { b"\r\n" } else { b"\n" };
    let mut t = l.join(sep);
    if g.coin(80) {
        t.extend_from_slice(sep);
    }
    if damaged && g.coin(25) && !t.is_empty() {
        let cut = g.below(t.len() as u64) as usize;
        t.truncate(cut);
    }
    t
}

fn statuses(g: &mut Gen, n: i64) -> Vec<i64> {
    (0..n.max(0)).map(|_| g.below(5) as i64).collect()
}

/// Domain and arguments of ops 47-59.
fn gen_lp_files_op(g: &mut Gen, p: &mut Prog, op: i64, lp: &HighsLp, other: &HighsLp, valid: bool) -> bool {
    let (nc, nr) = (lp.num_col_ as i64, lp.num_row_ as i64);
    let colwise = lp.a_matrix_.format_ == MatrixFormat::Colwise;
    let pick = |g: &mut Gen, v: &[f64]| v[g.below(v.len() as u64) as usize];
    let near = |g: &mut Gen, v: f64| -> f64 {
        if v.is_finite() && g.coin(50) {
            v + pick(g, &[0.0, 1e-8, -1e-8, 0.5, -0.5, 1e-3])
        } else {
            m_value(g)
        }
    };
    match op {
        47 => {
            let text = gen_solution_text(g, lp);
            p.s(&write_case_file(&text));
            p.i(if g.coin(85) { 0 } else { [4, 5, 1, -1, 7][g.below(5) as usize] });
            let n = if g.coin(70) { 0 } else { g.below(4) as usize };
            p.vd(&vals(g, n)).i(b(g.coin(50)));
            valid
        }
        48 => {
            let cn = names_or(&lp.col_names_, nc, "c");
            let rn = names_or(&lp.row_names_, nr, "r");
            let l = basis_lines(g, &cn, &rn);
            let text = damage(g, l);
            p.s(&write_case_file(&text));
            let d = |g: &mut Gen| if g.coin(85) { 0 } else { g.range_i64(-1, 1) };
            let (a, c) = (d(g), d(g));
            p.vi(&statuses(g, nc + a)).vi(&statuses(g, nr + c));
            valid
        }
        49 => {
            let where_ = [0, 0, 1, 2][g.below(4) as usize];
            p.i(where_);
            p.s(case_file_path().to_str().unwrap().as_bytes());
            let basis_valid = g.coin(75);
            p.i(b(basis_valid));
            p.vi(&statuses(g, nc)).vi(&statuses(g, nr));
            valid
                && (!basis_valid
                    || (lp.col_names_.len() as i64 >= nc && lp.row_names_.len() as i64 >= nr))
        }
        50 => {
            let n = if g.coin(85) { nr } else { nr + 1 };
            let k = g.below(3) as usize;
            p.vd(&vals(g, n.max(0) as usize)).vd(&vals(g, k));
            valid
        }
        51 => {
            let n = if g.coin(85) { nc } else { nc + 1 };
            let k = g.below(4) as usize;
            p.vd(&vals(g, n.max(0) as usize)).vd(&vals(g, k));
            p.i(if g.coin(70) { -1 } else { g.range_i64(0, nr) });
            valid
        }
        52 => {
            p.i(g.range_i64(-1, 11));
            valid && lp_valid(other)
        }
        53 => valid && colwise,
        54 => {
            let value_valid = g.coin(70);
            p.i(b(value_valid));
            let x: Vec<f64> = (0..nc.max(0) as usize)
                .map(|j| if g.coin(30) { pick(g, &[0.0, 1e-9, -1e-9, 2.0]) } else { near(g, lp.col_lower_.get(j).copied().unwrap_or(0.0)) })
                .collect();
            p.vd(&x).vd(&vals(g, nr.max(0) as usize)).d(pick(g, &[1e-6, 1e-9, 0.5]));
            valid && colwise && lp.integrality_.len() as i64 == nc
        }
        55 => valid && colwise,
        56 | 57 => {
            let m = &lp.a_matrix_;
            let dim = if op == 56 { num_vec_of(m) } else { vec_dim_of(m) } as i64;
            let dim = if dim > 0 { g.below(dim as u64 + 1) as i64 } else { 0 };
            let dim = if op == 57 { vec_dim_of(m) as i64 } else { dim };
            gen_ok_ic(g, p, dim.max(0));
            let mut give = [false; 3];
            for gv in give.iter_mut() {
                *gv = g.coin(70);
                p.i(b(*gv)).vd(&vals(g, dim.max(0) as usize));
            }
            for j in 0..6 {
                let w = g.coin(70) && (j >= 3 || give[j]);
                p.i(b(w));
            }
            valid
        }
        58 => {
            p.s([b"".as_ref(), b"Test: ", b"x"][g.below(3) as usize]);
            p.d(pick(g, &[1e-7, 1e-6, 0.5])).d(pick(g, &[1e-6, 1e-9, 0.5])).i(b(g.coin(30)));
            p.i(b(g.coin(90)));
            let n = if g.coin(90) { nc } else { nc + 1 };
            let x: Vec<f64> = (0..n.max(0) as usize)
                .map(|j| {
                    if g.coin(30) {
                        let base = g.range_i64(-3, 3) as f64;
                        base + pick(g, &[0.0, 1e-7, 0.3, 0.5])
                    } else {
                        let l = lp.col_lower_.get(j).copied().unwrap_or(0.0);
                        let u = lp.col_upper_.get(j).copied().unwrap_or(0.0);
                        let base = if g.coin(50) { l } else { u };
                        near(g, base)
                    }
                })
                .collect();
            p.vd(&x);
            let mut y = vec![0.0; nr.max(0) as usize];
            if lp_valid(lp) && colwise && x.len() as i64 == nc {
                let _ = hlu::calculate_row_values_quad(lp, &x, &mut y, -1);
            }
            for v in y.iter_mut() {
                if g.coin(30) {
                    *v = near(g, *v);
                }
            }
            p.vd(&y);
            valid
        }
        59 => {
            p.i(b(g.coin(60)));
            p.d(pick(g, &[1e-7, 0.5])).d(pick(g, &[1e-6, 0.5]));
            let l = pick(g, &[0.0, -1.0, 2.0, -f64::INFINITY, 5.5]);
            let u = pick(g, &[0.0, 1.0, 3.0, f64::INFINITY, 4.5]);
            let x = pick(g, &[0.0, 1e-7, -1e-7, 0.5, 2.5, 3.0000001, -2.0, 10.0, 1e-3]);
            p.d(x).d(l).d(u).i(g.below(4) as i64);
            true
        }
        _ => unreachable!(),
    }
}

/// Runs one generated op on the generator's state. False, with the state
/// unchanged, when the op leaves the comparable domain: the port noted
/// undefined behaviour of the original, or the original would throw.
fn shadow_step_lp(st: &mut LpState, one: &Prog, opt: &HighsOptions, dump_every: bool) -> bool {
    quiet_cxx_exceptions();
    let saved = st.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ub::capture(|| {
            capture_printf(|| {
                let mut rd = Reader::new(one);
                step_lp(st, &mut rd, &mut Dump::default(), opt, dump_every)
            })
        })
    }));
    match result {
        Ok((_, notes)) if notes.is_empty() => true,
        Ok(_) => {
            *st = saved;
            false
        }
        Err(e) if e.downcast_ref::<CxxException>().is_some() => {
            *st = saved;
            false
        }
        Err(e) => std::panic::resume_unwind(e),
    }
}

fn run_lp(p: &Prog, opt: &HighsOptions) -> Dump {
    run_lp_dumping(p, opt, true)
}

fn run_lp_dumping(p: &Prog, opt: &HighsOptions, dump_every: bool) -> Dump {
    let mut st = LpState::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_lp(&mut st, &mut r, &mut o, opt, dump_every);
    }
    o
}

/// A consistent LP: vectors of the dimensions, a well-formed matrix of the
/// same shape, names, integrality and scaling all consistent.
fn lp_valid(lp: &HighsLp) -> bool {
    let (nc, nr) = (lp.num_col_, lp.num_row_);
    nc >= 0
        && nr >= 0
        && lp.col_cost_.len() == nc as usize
        && lp.col_lower_.len() == nc as usize
        && lp.col_upper_.len() == nc as usize
        && lp.row_lower_.len() == nr as usize
        && lp.row_upper_.len() == nr as usize
        && m_valid(&lp.a_matrix_)
        && lp.a_matrix_.format_ != MatrixFormat::RowwisePartitioned
        && lp.a_matrix_.num_col_ == nc
        && lp.a_matrix_.num_row_ == nr
        && (lp.col_names_.is_empty() || lp.col_names_.len() == nc as usize)
        && (lp.row_names_.is_empty() || lp.row_names_.len() == nr as usize)
        && (lp.integrality_.is_empty() || lp.integrality_.len() == nc as usize)
        && (!(lp.scale_.has_scaling || lp.is_scaled_)
            || (lp.scale_.col.len() >= nc as usize && lp.scale_.row.len() >= nr as usize))
}

fn lp_names(g: &mut Gen, n: i64, p: &mut Prog) {
    if g.coin(40) {
        p.i(0);
        return;
    }
    p.i(n);
    let pool: [&[u8]; 5] = [b"x", b"y", b"", b"a b", b"c1"];
    for j in 0..n {
        if g.coin(80) {
            p.s(format!("n{j}").as_bytes());
        } else {
            p.s(pool[g.below(5) as usize]);
        }
    }
}

/// Writes an LP for `read_lp`: consistent (mostly) or with wrong sizes.
fn gen_lp(g: &mut Gen, p: &mut Prog, nc: i64, nr: i64, consistent: bool) {
    let d = |g: &mut Gen, n: i64| -> Vec<f64> {
        let n = if consistent || g.coin(70) { n } else { (n + g.range_i64(-1, 2)).max(0) };
        (0..n).map(|_| if g.coin(15) { [f64::INFINITY, -f64::INFINITY, 0.0][g.below(3) as usize] } else { m_value(g) }).collect()
    };
    p.i(nc).i(nr);
    let v = d(g, nc);
    p.vd(&v);
    let v = d(g, nc);
    p.vd(&v);
    let v = d(g, nc);
    p.vd(&v);
    let v = d(g, nr);
    p.vd(&v);
    let v = d(g, nr);
    p.vd(&v);
    let f = 1 + g.below(2) as i64;
    let (mc, mr) = if consistent || g.coin(70) { (nc, nr) } else { (nc + g.range_i64(-1, 1), nr) };
    let mut m = gen_matrix(g, f, mc.max(0), mr.max(0));
    m.name_ = b"HighsLp::a_matrix_".to_vec();
    write_matrix(p, &m);
    p.i(if g.coin(50) { 1 } else { -1 }).d(if g.coin(50) { 0.0 } else { m_value(g) });
    let names: [&[u8]; 3] = [b"", b"model", b"lp"];
    p.s(names[g.below(3) as usize]).s(names[g.below(3) as usize]).s(names[g.below(3) as usize]);
    lp_names(g, nc, p);
    lp_names(g, nr, p);
    if g.coin(50) {
        p.vi::<i64>(&[]);
    } else {
        let t: Vec<i64> = (0..nc).map(|_| g.below(4) as i64).collect();
        p.vi(&t);
    }
    let has_scaling = g.coin(40);
    p.i(g.range_i64(0, 5)).i(b(has_scaling));
    if has_scaling {
        p.i(nc).i(nr).d([1.0, 1.0, 2.0, 0.5][g.below(4) as usize]);
        let c: Vec<f64> = (0..nc).map(|_| 2f64.powi(g.range_i64(-4, 4) as i32)).collect();
        let r: Vec<f64> = (0..nr).map(|_| 2f64.powi(g.range_i64(-4, 4) as i32)).collect();
        p.vd(&c).vd(&r);
    } else {
        p.i(0).i(0).d(0.0).vd(&[]).vd(&[]);
    }
    p.i(b(has_scaling && g.coin(30))).i(b(g.coin(10)));
    // mods: indices of columns, with consistent value vectors
    let cols = |g: &mut Gen| -> Vec<i64> { (0..nc).filter(|_| g.coin(15)).collect() };
    let a = cols(g);
    p.vi(&a);
    let b2 = cols(g);
    let lv: Vec<f64> = b2.iter().map(|_| m_value(g)).collect();
    let uv: Vec<f64> = b2.iter().map(|_| m_value(g)).collect();
    let tv: Vec<i64> = b2.iter().map(|_| g.below(4) as i64).collect();
    p.vi(&b2).vd(&lv).vd(&uv).vi(&tv);
    let c = cols(g);
    let cv: Vec<f64> = c.iter().map(|_| m_value(g)).collect();
    p.vi(&c).vd(&cv);
    let e = cols(g);
    let ev: Vec<f64> = e.iter().map(|_| m_value(g)).collect();
    p.vi(&e).vd(&ev);
}

fn gen_lp_op(g: &mut Gen, st: &LpState) -> Option<Prog> {
    let mut p = Prog::default();
    let op = if g.coin(40) {
        g.below(20) as i64
    } else if g.coin(55) {
        22 + g.below(25) as i64
    } else {
        47 + g.below(13) as i64
    };
    let k = g.below(2) as usize;
    let lp = &st.md[k].lp_;
    let other = &st.md[1 - k].lp_;
    let valid = lp_valid(lp);
    let (nc, nr) = (lp.num_col_ as i64, lp.num_row_ as i64);
    p.i(op).i(k as i64);
    let ok = match op {
        0 => {
            let (c, r) = (g.below(7) as i64, g.below(7) as i64);
            let consistent = g.coin(85);
            gen_lp(g, &mut p, c, r, consistent);
            true
        }
        1 => valid && lp_valid(other),
        2 => {
            p.d([1e20, f64::INFINITY, 10.0][g.below(3) as usize]);
            valid
        }
        3 => {
            p.vd(&vals(g, nc.max(0) as usize));
            valid
        }
        4 | 6 | 7 | 17 | 18 => valid || op == 18 || op == 4,
        5 | 19 => {
            if op == 19 {
                p.i(1 + g.below(2) as i64);
            }
            valid
        }
        8 | 9 | 10 => valid,
        11 => valid && lp_valid(other),
        12 | 13 => {
            gen_ok_ic(g, &mut p, if op == 12 { nc } else { nr });
            valid && lp.a_matrix_.format_ == MatrixFormat::Colwise
        }
        14 => {
            p.s(if g.coin(50) { b"test" } else { b"" });
            lp.a_matrix_.num_col_ >= 0 && lp.a_matrix_.num_row_ >= 0
        }
        15 => {
            let m = &lp.a_matrix_;
            let nv = num_vec_of(m);
            nc >= 0 && nr >= 0 && nv >= 0 && m.start_.len() > nv as usize && m.start_[nv as usize] >= 0
        }
        16 => {
            let m = &lp.mods_;
            let in_range = |v: &[HighsInt]| v.iter().all(|&c| (c as i64) < nc);
            valid
                && !lp.integrality_.is_empty()
                && in_range(&m.save_non_semi_variable_index)
                && in_range(&m.save_inconsistent_semi_variable_index)
                && in_range(&m.save_relaxed_semi_variable_lower_bound_index)
                && in_range(&m.save_tightened_semi_variable_upper_bound_index)
                && m.save_non_semi_variable_index.iter().all(|&c| {
                    matches!(lp.integrality_[c as usize], HighsVarType::Continuous | HighsVarType::Integer)
                })
        }
        47.. => gen_lp_files_op(g, &mut p, op, lp, other, valid),
        _ => gen_lp_utils_op(g, &mut p, op, lp, valid),
    };
    ok.then_some(p)
}

#[test]
fn lp_operations_match() {
    let mut g = Gen::new(506);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 1);
    let mut hist = [0u64; 60];
    let mut rejected = [0u64; 60];
    for case in 0..n(300) {
        let mut p = Prog::default();
        let mut st = LpState::default();
        for k in 0..2i64 {
            let mut one = Prog::default();
            one.i(0).i(k);
            let (c, r) = (g.below(7) as i64, g.below(7) as i64);
            gen_lp(&mut g, &mut one, c, r, true);
            let mut rd = Reader::new(&one);
            step_lp(&mut st, &mut rd, &mut Dump::default(), &opt, true);
            append(&mut p, &one);
        }
        let mut ops = 0;
        let mut attempts = 0;
        while ops < 5 + g.below(25) && attempts < 1000 {
            attempts += 1;
            let Some(one) = gen_lp_op(&mut g, &st) else { continue };
            if !shadow_step_lp(&mut st, &one, &opt, true) {
                rejected[one.ia[0] as usize] += 1;
                continue;
            }
            hist[one.ia[0] as usize] += 1;
            append(&mut p, &one);
            ops += 1;
        }
        check("lp", case, 6, &p, 1, run_lp);
        remove_case_files();
        t.cases += 1;
    }
    report(&t, "HighsLp");
    eprintln!("    operations per kind: {hist:?}");
    eprintln!("    left out (undefined in the original, or it throws): {rejected:?}");
    assert!(hist.iter().enumerate().all(|(i, &h)| h > 0 || i == 20 || i == 21), "operations never generated");
}

// ----------------------------------------------------- 7: HighsNameHash --

fn dump_hash(o: &mut Dump, h: &HighsNameHash) {
    let mut e: Vec<(&Vec<u8>, &i32)> = h.name2index.iter().collect();
    e.sort();
    o.i("hash.size", e.len() as i64);
    for (name, index) in e {
        o.str("name", name);
        o.i("index", *index as i64);
    }
}

fn run_name_hash(p: &Prog) -> Dump {
    let mut h = HighsNameHash::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        let op = r.i();
        o.i("op", op);
        let names: Vec<Vec<u8>> = if matches!(op, 0 | 1 | 5) { (0..r.i()).map(|_| r.s()).collect() } else { Vec::new() };
        match op {
            0 => h.form(&names),
            1 => o.i("hasDuplicate", b(h.has_duplicate(&names))),
            2 => {
                let index = hint(&mut r);
                let name = r.s();
                h.add_name(index, &name);
            }
            3 => {
                let index = hint(&mut r);
                let name = r.s();
                o.i("dup", b(h.add_name_finds_duplicate(index, &name)));
            }
            4 => {
                let index = hint(&mut r);
                let old_name = r.s();
                let new_name = r.s();
                o.i("dup", b(h.update_finds_duplicate(index, &old_name, &new_name)));
            }
            5 => o.i("ok", b(h.ok(&names))),
            6 => h.clear(),
            _ => unreachable!(),
        }
        dump_hash(&mut o, &h);
    }
    o
}

#[test]
fn name_hash_operations_match() {
    let mut g = Gen::new(507);
    let mut t = Tally::default();
    let pool: [&[u8]; 8] = [b"a", b"b", b"c", b"x1", b"", b"a ", b"\0", b"long_name_with_digits_123"];
    for case in 0..n(500) {
        let mut p = Prog::default();
        for _ in 0..1 + g.below(25) {
            let op = [0, 0, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6][g.below(13) as usize];
            p.i(op);
            let name = |g: &mut Gen| pool[g.below(pool.len() as u64) as usize];
            match op {
                0 | 1 | 5 => {
                    let n = g.below(8);
                    p.i(n as i64);
                    for _ in 0..n {
                        p.s(name(&mut g));
                    }
                }
                2 | 3 => {
                    p.i(g.range_i64(0, 9)).s(name(&mut g));
                }
                4 => {
                    p.i(g.range_i64(0, 9)).s(name(&mut g)).s(name(&mut g));
                }
                _ => {}
            }
        }
        check("name hash", case, 7, &p, 0, |p, _| run_name_hash(p));
        t.cases += 1;
    }
    report(&t, "HighsNameHash");
}

// ------------------------------------------------------- 8: HighsHessian --

#[derive(Clone, Default)]
struct OracleQ {
    dim: HighsInt,
    q: Vec<f64>,
    entry_ok: bool,
    column_ok: bool,
    product_ok: bool,
}

/// The Rust twin of `oracle_call` in the shim.
fn oracle_call(oq: &OracleQ, call_type: HighsInt, a: HessianOracleArgs<'_>) -> HighsInt {
    let d = oq.dim as usize;
    match call_type {
        0 => {
            if !oq.entry_ok {
                return 1;
            }
            let col = a.x_index.unwrap()[0] as usize;
            let row = a.hessian_x_index.unwrap()[0] as usize;
            a.hessian_x_value.unwrap()[0] = oq.q[row * d + col];
            0
        }
        1 => {
            if !oq.column_ok {
                return 1;
            }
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
                    for r in 0..d {
                        y[r] = 0.0;
                    }
                    let index = a.x_index.unwrap();
                    for k in 0..n as usize {
                        let c = index[k] as usize;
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

fn dump_hessian(o: &mut Dump, p: &str, h: &HighsHessian) {
    o.str(&format!("{p}name_"), &h.name_);
    o.i(&format!("{p}dim_"), h.dim_ as i64);
    o.i(&format!("{p}format_"), h.format_ as i32 as i64);
    o.vi(&format!("{p}start_"), &h.start_);
    o.vi(&format!("{p}index_"), &h.index_);
    o.vd(&format!("{p}value_"), &h.value_);
    o.i(&format!("{p}oracle.dim_"), h.oracle_.dim_ as i64);
    o.d(&format!("{p}oracle.multiplier_"), h.oracle_.multiplier_);
    o.d(&format!("{p}oracle.shift_"), h.oracle_.shift_);
    o.i(&format!("{p}oracle.call_"), b(h.oracle_.call_.is_some()));
}

fn read_hessian(r: &mut Reader, h: &mut HighsHessian) {
    h.dim_ = hint(r);
    h.format_ = if r.i() == 1 { HessianFormat::Triangular } else { HessianFormat::Square };
    h.start_ = r.vi();
    h.index_ = r.vi();
    h.value_ = r.vd();
}

#[derive(Default)]
struct HState {
    h: [HighsHessian; 2],
    ic: hu::HighsIndexCollection,
}

fn step_hessian(st: &mut HState, r: &mut Reader, o: &mut Dump, opt: &HighsOptions) {
    let lo = &opt.log_options;
    let op = r.i();
    o.i("op", op);
    let k = r.i() as usize;
    match op {
        0 => read_hessian(r, &mut st.h[k]),
        1 => st.h[k].exact_resize(),
        2 => {
            let rc = read_ic(r, &mut st.ic);
            o.i("create", rc as i64);
            st.h[k].delete_cols(&st.ic);
        }
        3 => {
            let scale = hint(r);
            let (small, large) = (r.d(), r.d());
            o.i("scaleOk", b(st.h[k].scale_ok(scale, small, large)));
        }
        4 => {
            o.i("dim", st.h[k].dim() as i64);
            o.i("numNz", st.h[k].num_nz() as i64);
            o.i("isOracle", b(st.h[k].is_oracle()));
        }
        5 => {
            let m = r.s();
            st.h[k].print(&m);
        }
        6 => o.i("eq", b(st.h[k] == st.h[1 - k])),
        7 => {
            let x = r.vd();
            let mut res = r.vd();
            st.h[k].product(&x, &mut res);
            o.vd("product", &res);
        }
        8 => {
            let alpha = r.d();
            let x = r.vd();
            let mut y = r.vd();
            st.h[k].alpha_product_plus_y(alpha, &x, &mut y);
            o.vd("y", &y);
        }
        9 => {
            let x = r.vd();
            o.d("objectiveValue", st.h[k].objective_value(&x));
        }
        10 => {
            let x = r.vd();
            dcd(o, "objectiveCDoubleValue", &st.h[k].objective_cdouble_value(&x));
        }
        11 => o.i("isDiagonal", b(st.h[k].is_diagonal())),
        12 => {
            let i = hint(r);
            o.d("diagonal", st.h[k].diagonal(i));
            o.d("diag", st.h[k].diag(i));
        }
        13 => st.h[1 - k] = st.h[k].to_square(),
        14 => o.i("legal", b(st.h[k].legal_dimensions(lo))),
        15 => o.i("status", st.h[k].trim_dimensions(lo) as i64),
        16 => {
            let mut opt2 = opt.clone();
            opt2.small_matrix_value = r.d();
            opt2.large_matrix_value = r.d();
            let names: Vec<Vec<u8>> = (0..r.i()).map(|_| r.s()).collect();
            let s = st.h[k].assess(&opt2, if names.is_empty() { None } else { Some(&names) });
            o.i("status", s as i64);
        }
        17 => st.h[k].negate(),
        18 => hhu::complete_hessian_diagonal(opt, &mut st.h[k]),
        19 => {
            let sense = if r.i() == 1 { ObjSense::Minimize } else { ObjSense::Maximize };
            o.i("ok", b(hhu::ok_hessian_diagonal(opt, &st.h[k], sense)));
        }
        20 => o.i("status", hhu::extract_triangular_hessian(opt, &mut st.h[k]) as i64),
        21 => {
            let mut start: Vec<HighsInt> = r.vi();
            let mut index: Vec<HighsInt> = r.vi();
            let mut value = r.vd();
            hhu::triangular_to_square_hessian(&st.h[k], &mut start, &mut index, &mut value);
            o.vi("start", &start);
            o.vi("index", &index);
            o.vd("value", &value);
        }
        22 => o.i("status", hhu::normalise_hessian(opt, &mut st.h[k]) as i64),
        23 => {
            let full = hint(r);
            hhu::complete_hessian(full, &mut st.h[k]);
        }
        24 => {
            let (dim, num_nz) = (hint(r), hint(r));
            let h = &st.h[k];
            hhu::report_hessian(lo, dim, num_nz, &h.start_, &h.index_, &h.value_);
        }
        25 => {
            let mut data = HighsUserScaleData::default();
            data.user_objective_scale = hint(r);
            data.user_bound_scale = hint(r);
            data.infinite_cost = r.d();
            let apply = r.i() != 0;
            hhu::user_scale_hessian(&mut st.h[k], &mut data, apply);
            o.i("num_infinite_hessian_values", data.num_infinite_hessian_values as i64);
        }
        26 => {
            let mut q = OracleQ { dim: hint(r), ..Default::default() };
            q.q = r.vd();
            q.entry_ok = r.i() != 0;
            q.column_ok = r.i() != 0;
            q.product_ok = r.i() != 0;
            let h = &mut st.h[k];
            h.oracle_.dim_ = q.dim;
            h.oracle_.multiplier_ = r.d();
            h.oracle_.shift_ = r.d();
            h.oracle_.call_ = Some(Rc::new(move |t, a| oracle_call(&q, t, a)));
        }
        27 => st.h[k].form_from_oracle(),
        28 => {
            let exit = r.i() != 0;
            o.i("status", st.h[k].check_oracle(lo, exit) as i64);
        }
        29 => {
            let (i, j) = (hint(r), hint(r));
            let oc = &st.h[k].oracle_;
            o.d("entry", oc.entry(i, j));
            o.d("odiag", oc.diagonal(i));
            o.i("hasProductCall", b(oc.has_product_call()));
        }
        30 => {
            let col = hint(r);
            let scattered = r.i() != 0;
            let oc = &st.h[k].oracle_;
            let d = oc.dim_ as usize;
            let mut nn: HighsInt = -1;
            let mut index: Vec<HighsInt> = vec![-4; d + 1];
            let mut value = vec![0.0; d + 1];
            if scattered {
                oc.get_scattered_column(col, &mut nn, &mut index, &mut value);
            } else {
                oc.get_packed_column(col, &mut nn, &mut index, &mut value);
            }
            o.i("n", nn as i64);
            o.vi("index", &index);
            o.vd("value", &value);
        }
        31 => {
            let x = r.vd();
            let index: Vec<HighsInt> = r.vi();
            let oc = &st.h[k].oracle_;
            let mut y = vec![0.0; oc.dim_ as usize];
            if r.i() != 0 {
                let idx = if index.is_empty() { None } else { Some(index.as_slice()) };
                oc.product_sparse(index.len() as HighsInt, idx, &x, &mut y);
            } else {
                oc.product_dense(&x, &mut y);
            }
            o.vd("y", &y);
        }
        32 => st.h[k].clear(),
        _ => unreachable!(),
    }
    dump_hessian(o, "h0.", &st.h[0]);
    dump_hessian(o, "h1.", &st.h[1]);
}

fn run_hessian(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut st = HState::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_hessian(&mut st, &mut r, &mut o, opt);
    }
    o
}

/// Structure in range: starts nondecreasing from 0 over `dim + 1` entries,
/// indices in `[0, dim)`.
fn h_structured(h: &HighsHessian) -> bool {
    let d = h.dim_;
    d >= 0
        && h.start_.len() == d as usize + 1
        && h.start_[0] == 0
        && h.start_.windows(2).all(|w| w[0] <= w[1])
        && h.start_[d as usize] as usize == h.index_.len()
        && h.index_.len() == h.value_.len()
        && h.index_.iter().all(|&i| i >= 0 && i < d)
}

/// Normalised: triangular, each column starting with its diagonal, the
/// rest below it.
fn h_normalised(h: &HighsHessian) -> bool {
    h_structured(h)
        && h.format_ == HessianFormat::Triangular
        && (0..h.dim_ as usize).all(|c| {
            let (s, e) = (h.start_[c] as usize, h.start_[c + 1] as usize);
            e > s && h.index_[s] == c as HighsInt && h.index_[s + 1..e].iter().all(|&r| r > c as HighsInt)
        })
}

fn h_value(g: &mut Gen) -> f64 {
    match g.below(8) {
        0 => g.f64_special(),
        1 | 2 | 3 => g.range_i64(-4, 4) as f64,
        4 => 2f64.powi(g.range_i64(-20, 20) as i32),
        _ => g.f64_wide(),
    }
}

/// Writes a Hessian: normalised, lower or upper triangular, square
/// (symmetric or not), or with structural defects.
fn gen_hessian(g: &mut Gen, p: &mut Prog) {
    let dim = g.below(7) as i64;
    let kind = g.below(6);
    let mut start = vec![0i64];
    let mut index = Vec::new();
    let mut value = Vec::new();
    let sym: Vec<f64> = (0..dim * dim).map(|_| if g.coin(45) { h_value(g) } else { 0.0 }).collect();
    let q = |r: i64, c: i64| sym[(r.max(c) * dim + r.min(c)) as usize];
    for c in 0..dim {
        let rows: Vec<i64> = match kind {
            0 => {
                // normalised: diagonal first
                let mut v = vec![c];
                v.extend((c + 1..dim).filter(|&r| q(r, c) != 0.0));
                v
            }
            1 => (c..dim).filter(|&r| q(r, c) != 0.0).collect(),
            2 => (0..dim).filter(|&r| q(r, c) != 0.0).collect(),
            3 => (0..=c).filter(|&r| q(r, c) != 0.0).collect(),
            _ => (0..dim).filter(|_| g.coin(30)).collect(),
        };
        for r in rows {
            index.push(r);
            value.push(if kind == 2 && g.coin(10) { q(r, c) * (1.0 + 1e-12 * g.below(3) as f64) } else if kind >= 4 { h_value(g) } else { q(r, c) });
        }
        start.push(index.len() as i64);
    }
    let format = if kind == 2 || (kind >= 4 && g.coin(50)) { 2 } else { 1 };
    if kind == 5 {
        match g.below(4) {
            0 if !start.is_empty() => start[0] = 1,
            1 => {
                index.push(0);
                value.push(1.0);
            }
            2 if !index.is_empty() => {
                // a duplicate entry
                let i = index[0];
                index.insert(1, i);
                value.insert(1, h_value(g));
                for s in start.iter_mut().skip(1) {
                    *s += 1;
                }
            }
            _ => start.push(*start.last().unwrap()),
        }
    }
    p.i(dim).i(format).vi(&start).vi(&index).vd(&value);
}

fn gen_hessian_op(g: &mut Gen, st: &HState) -> Option<Prog> {
    let mut p = Prog::default();
    let (op, k) = match (0..2).find(|&k| st.h[k].is_oracle()) {
        Some(k) if g.coin(25) => ([27, 28, 29, 30, 31, 7, 9, 12, 19][g.below(9) as usize], k),
        _ => (g.below(33) as i64, g.below(2) as usize),
    };
    let h = &st.h[k];
    let oracle = h.is_oracle();
    let structured = !oracle && h_structured(h);
    let normalised = !oracle && h_normalised(h);
    let dim = h.dim_ as i64;
    let odim = h.oracle_.dim_ as i64;
    p.i(op).i(k as i64);
    let ok = match op {
        0 => {
            gen_hessian(g, &mut p);
            !oracle
        }
        1 => structured,
        2 => {
            gen_ok_ic(g, &mut p, dim);
            structured && h.format_ == HessianFormat::Triangular
        }
        3 => {
            p.i(g.range_i64(-3, 3)).d([0.0, 1e-9, 0.5][g.below(3) as usize]).d([1e9, f64::INFINITY, 4.0][g.below(3) as usize]);
            structured || dim == 0
        }
        4 => oracle || structured,
        5 => {
            p.s(if g.coin(50) { b"msg" } else { b"" });
            oracle || structured
        }
        6 => true,
        7 => {
            let n = if oracle { odim } else { dim };
            let l2 = g.below(3) as usize;
            p.vd(&vals(g, n.max(0) as usize)).vd(&vals(g, l2));
            if oracle {
                h.oracle_.has_product_call()
            } else {
                structured
            }
        }
        8 => {
            p.d(m_value(g)).vd(&vals(g, dim.max(0) as usize)).vd(&vals(g, dim.max(0) as usize));
            structured
        }
        9 => {
            let n = if oracle { odim } else { dim };
            p.vd(&vals(g, n.max(0) as usize));
            if oracle {
                h.oracle_.has_product_call()
            } else {
                structured
            }
        }
        10 => {
            p.vd(&vals(g, if oracle { odim } else { dim }.max(0) as usize));
            if oracle {
                h.oracle_.has_product_call()
            } else {
                normalised
            }
        }
        11 => oracle || structured,
        12 => {
            let n = if oracle { odim } else { dim };
            p.i(g.below(n.max(1) as u64) as i64);
            n > 0 && (oracle || normalised)
        }
        13 => !oracle && (normalised || (structured && h.format_ == HessianFormat::Square)),
        14 | 15 => {
            if op == 15 {
                !oracle && dim >= 0 && h.start_.len() > dim as usize && h.start_[dim as usize] >= 0
            } else {
                !oracle && dim >= 0
            }
        }
        16 => {
            p.d([0.0, 1e-9, 0.5][g.below(3) as usize]).d([1e9, f64::INFINITY, 4.0][g.below(3) as usize]);
            if g.coin(30) && dim >= 0 {
                p.i(dim);
                for j in 0..dim {
                    p.s(format!("x{j}").as_bytes());
                }
            } else {
                p.i(0);
            }
            oracle || dim >= 0
        }
        17 => oracle || structured,
        18 => structured && h.format_ == HessianFormat::Triangular && {
            // columns lower triangular, entries after the first below it
            (0..dim as usize).all(|c| h.index_[h.start_[c] as usize..h.start_[c + 1] as usize].iter().all(|&r| r >= c as HighsInt))
        },
        19 => {
            p.i(if g.coin(50) { 1 } else { -1 });
            (oracle && h.oracle_.dim_ >= 0) || normalised
        }
        20 => structured,
        21 => {
            let (l1, l2) = (g.below(3), g.below(2) as usize);
            p.vi(&(0..l1).map(|i| i as i64).collect::<Vec<_>>()).vi::<i64>(&[]).vd(&vals(g, l2));
            normalised
        }
        22 => structured,
        23 => {
            p.i(dim + g.below(3) as i64);
            structured
        }
        24 => {
            let nnz = if structured { h.start_[dim as usize] as i64 } else { 0 };
            p.i(dim).i(nnz);
            structured
        }
        25 => {
            p.i(g.range_i64(-3, 3)).i(g.range_i64(-3, 3)).d([1e20, 100.0, f64::INFINITY][g.below(3) as usize]).i(b(g.coin(50)));
            structured
        }
        26 => {
            let d = g.below(6) as i64;
            let sym = g.coin(80);
            let mut q = vec![0.0; (d * d) as usize];
            for r in 0..d {
                for c in 0..=r {
                    if g.coin(50) {
                        let v = h_value(g);
                        q[(r * d + c) as usize] = v;
                        q[(c * d + r) as usize] = if sym || r == c { v } else { v * (1.0 + 1e-6 * g.below(3) as f64) };
                    }
                }
            }
            p.i(d).vd(&q).i(b(g.coin(70))).i(b(g.coin(70))).i(b(g.coin(90)));
            p.d([1.0, 1.0, -1.0, 2.0][g.below(4) as usize]).d([0.0, 0.0, 1.0, 0.5][g.below(4) as usize]);
            true
        }
        27 => oracle && h.oracle_.has_product_call(),
        28 => {
            p.i(b(g.coin(30)));
            !oracle || true
        }
        29 => {
            p.i(g.below(odim.max(1) as u64) as i64).i(g.below(odim.max(1) as u64) as i64);
            oracle && odim > 0
        }
        30 => {
            p.i(g.below(odim.max(1) as u64) as i64).i(b(g.coin(50)));
            oracle && odim > 0
        }
        31 => {
            let idx: Vec<i64> = (0..odim).filter(|_| g.coin(40)).collect();
            p.vd(&vals(g, odim.max(0) as usize)).vi(&idx).i(b(g.coin(50)));
            oracle && odim > 0
        }
        32 => true,
        _ => unreachable!(),
    };
    ok.then_some(p)
}

#[test]
fn hessian_operations_match() {
    let mut g = Gen::new(508);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 1);
    let mut hist = [0u64; 33];
    for case in 0..n(300) {
        let mut p = Prog::default();
        let mut st = HState::default();
        for k in 0..2i64 {
            let mut one = Prog::default();
            one.i(0).i(k);
            gen_hessian(&mut g, &mut one);
            let mut rd = Reader::new(&one);
            step_hessian(&mut st, &mut rd, &mut Dump::default(), &opt);
            append(&mut p, &one);
        }
        // Often an oracle on the second Hessian from the start.
        if g.coin(40) {
            loop {
                let Some(one) = gen_hessian_op(&mut g, &st) else { continue };
                if one.ia[0] != 26 {
                    continue;
                }
                let mut one = one;
                one.ia[1] = 1;
                let mut rd = Reader::new(&one);
                step_hessian(&mut st, &mut rd, &mut Dump::default(), &opt);
                append(&mut p, &one);
                break;
            }
        }
        let mut ops = 0;
        let mut attempts = 0;
        while ops < 5 + g.below(25) && attempts < 2000 {
            attempts += 1;
            let Some(one) = gen_hessian_op(&mut g, &st) else { continue };
            let mut rd = Reader::new(&one);
            capture_printf(|| step_hessian(&mut st, &mut rd, &mut Dump::default(), &opt));
            hist[one.ia[0] as usize] += 1;
            append(&mut p, &one);
            ops += 1;
        }
        check("hessian", case, 8, &p, 1, run_hessian);
        t.cases += 1;
    }
    report(&t, "HighsHessian, HessianOracle and HighsHessianUtils");
    eprintln!("    operations per kind: {hist:?}");
    assert!(hist.iter().all(|&h| h > 0), "operations never generated");
}

/// The instance models (read with the Phase 4 readers), through a sequence
/// of LP operations on realistic sizes: equality, queries, objective value,
/// scaling, trimming, deletion and dimension checks. Only the final state
/// is dumped.
#[test]
fn lp_operations_on_instances_match() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(509);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 1);
    for round in 0..scale() {
        for (case, f) in files.iter().enumerate() {
            let path = f.to_str().unwrap().as_bytes().to_vec();
            let mut p = Prog::default();
            let mut st = LpState::default();
            for k in 0..2i64 {
                let mut one = Prog::default();
                one.i(20).i(k).s(&path);
                let mut rd = Reader::new(&one);
                step_lp(&mut st, &mut rd, &mut Dump::default(), &opt, false);
                append(&mut p, &one);
            }
            for _ in 0..6 + g.below(6) {
                let lp = &st.md[0].lp_;
                let (nc, nr) = (lp.num_col_ as i64, lp.num_row_ as i64);
                let mut one = Prog::default();
                const OPS: [i64; 40] = [
                    1, 2, 3, 5, 7, 9, 10, 12, 13, 14, 15, 19, 21, 21, 22, 23, 24, 25, 27, 28, 29, 30, 30, 31, 32, 33, 38, 43, 44, 45,
                    47, 47, 50, 51, 53, 54, 55, 56, 57, 58,
                ];
                // An op such as removeRowsOfCountOne leaves the matrix
                // dimensions behind; setMatrixDimensions brings them back.
                let op = if lp_valid(lp) { OPS[g.below(OPS.len() as u64) as usize] } else { 17 };
                one.i(op).i(0);
                let ok = match op {
                    47.. => {
                        let valid = lp_valid(lp);
                        gen_lp_files_op(&mut g, &mut one, op, lp, &st.md[1].lp_, valid)
                    }
                    22.. => {
                        let valid = lp_valid(lp);
                        gen_lp_utils_op(&mut g, &mut one, op, lp, valid)
                    }
                    2 => {
                        one.d([1e20, f64::INFINITY][g.below(2) as usize]);
                        true
                    }
                    3 => {
                        one.vd(&vals(&mut g, nc as usize));
                        true
                    }
                    12 | 13 => {
                        gen_ok_ic(&mut g, &mut one, if op == 12 { nc } else { nr });
                        lp.a_matrix_.format_ == MatrixFormat::Colwise
                    }
                    14 => {
                        one.s(b"instance");
                        true
                    }
                    19 => {
                        one.i(1 + g.below(2) as i64);
                        true
                    }
                    21 => {
                        let c: Vec<f64> = (0..nc).map(|_| 2f64.powi(g.range_i64(-6, 6) as i32)).collect();
                        let r: Vec<f64> = (0..nr).map(|_| 2f64.powi(g.range_i64(-6, 6) as i32)).collect();
                        one.i(g.range_i64(0, 5)).i(1).i(nc).i(nr).d(1.0).vd(&c).vd(&r);
                        true
                    }
                    _ => true,
                };
                if !ok {
                    continue;
                }
                if std::env::var("DEBUG5").is_ok() {
                    let l = &st.md[0].lp_;
                    eprintln!("{f:?} op {op}: nc {} integrality {}", l.num_col_, l.integrality_.len());
                }
                if !shadow_step_lp(&mut st, &one, &opt, false) {
                    continue;
                }
                append(&mut p, &one);
            }
            check("lp instance", round * 1000 + case as u64, 9, &p, 1, |p, opt| run_lp_dumping(p, opt, false));
            remove_case_files();
            t.cases += 1;
        }
    }
    report(&t, "HighsLp on the instance models");
}

// ------------------------------------------ 10: HighsInfo, HighsRunData --

use highs_rust::io::highs_io::{HighsFileType, LogStream};
use highs_rust::lp_data::hconst::{HighsInfoType, HighsModelStatus, HighsRunDataType};
use highs_rust::lp_data::highs_info as hinfo;
use highs_rust::lp_data::highs_info_debug as hid;
use highs_rust::lp_data::highs_records::{RecordSpec, RecordValue};
use highs_rust::lp_data::highs_run_data as hrd;
use highs_rust::lp_data::hstruct::{HighsBasis, HighsSolution};

fn dump_records_of(o: &mut Dump, p: &str, valid: bool, specs: &[RecordSpec], value: impl Fn(usize) -> RecordValue) {
    o.i(&format!("{p}valid"), b(valid));
    for (i, s) in specs.iter().enumerate() {
        let k = format!("{p}{}", s.name);
        match value(i) {
            RecordValue::Int64(v) => o.i(&k, v),
            RecordValue::Int(v) => o.i(&k, v as i64),
            RecordValue::Double(v) => o.d(&k, v),
        }
    }
}

fn set_record_from(r: &mut Reader, specs: &[RecordSpec]) -> (usize, RecordValue) {
    let index = r.i() as usize;
    let v = match specs[index].type_code {
        -1 => RecordValue::Int64(r.i()),
        1 => RecordValue::Int(r.i() as HighsInt),
        _ => RecordValue::Double(r.d()),
    };
    (index, v)
}

fn file_type_of(v: i64) -> HighsFileType {
    match v {
        0 => HighsFileType::Minimal,
        1 => HighsFileType::Full,
        2 => HighsFileType::Mps,
        3 => HighsFileType::Lp,
        _ => HighsFileType::Md,
    }
}

fn model_status_of(v: i64) -> HighsModelStatus {
    use HighsModelStatus as S;
    [
        S::Notset,
        S::LoadError,
        S::ModelError,
        S::PresolveError,
        S::SolveError,
        S::PostsolveError,
        S::ModelEmpty,
        S::Optimal,
        S::Infeasible,
        S::UnboundedOrInfeasible,
        S::Unbounded,
        S::ObjectiveBound,
        S::ObjectiveTarget,
        S::TimeLimit,
        S::IterationLimit,
        S::Unknown,
        S::SolutionLimit,
        S::Interrupt,
        S::MemoryLimit,
        S::HighsInterrupt,
    ][v as usize]
}

fn mem_stream() -> (LogStream, Rc<RefCell<Vec<u8>>>) {
    let buf = Rc::new(RefCell::new(Vec::new()));
    (LogStream::Writer(buf.clone()), buf)
}

fn run_info(p: &Prog, opt: &HighsOptions) -> Dump {
    let lo = &opt.log_options;
    let mut info = [hinfo::HighsInfo::new(), hinfo::HighsInfo::new()];
    let mut rd = [hrd::HighsRunData::new(), hrd::HighsRunData::new()];
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        let op = r.i();
        o.i("op", op);
        let k = r.i() as usize;
        match op {
            0 => {
                let (i, v) = set_record_from(&mut r, &hinfo::INFO_RECORDS);
                info[k].record_set(i, v);
            }
            1 => info[k].valid = r.i() != 0,
            2 => info[k].invalidate(),
            3 => info[k].invalidate_kkt(),
            4 => info[k].invalidate_primal_kkt(),
            5 => info[k].invalidate_dual_kkt(),
            6 => o.i("equal", b(info[k].equal(&info[1 - k]))),
            7 => {
                let mut index: HighsInt = -9;
                let name = r.s();
                o.i("status", hinfo::get_info_index(lo, &name, &mut index) as i64);
                o.i("index", index as i64);
            }
            8 => o.i("status", hinfo::check_info(lo, &info[k]) as i64),
            9 => {
                let kind = r.i();
                let name = r.s();
                let valid = r.i() != 0;
                let st = match kind {
                    0 => {
                        #[cfg(not(feature = "highsint64"))]
                        {
                            let mut v: i64 = -7;
                            let st = hinfo::get_local_info_value_int64(lo, &name, valid, &info[k], &mut v);
                            o.i("value", v);
                            st
                        }
                        #[cfg(feature = "highsint64")]
                        {
                            hinfo::InfoStatus::Ok
                        }
                    }
                    1 => {
                        let mut v: HighsInt = -7;
                        let st = hinfo::get_local_info_value_int(lo, &name, valid, &info[k], &mut v);
                        o.i("value", v as i64);
                        st
                    }
                    _ => {
                        let mut v = -7.0;
                        let st = hinfo::get_local_info_value_double(lo, &name, valid, &info[k], &mut v);
                        o.d("value", v);
                        st
                    }
                };
                o.i("status", st as i64);
            }
            10 => {
                let mut t = HighsInfoType::Int;
                let name = r.s();
                o.i("status", hinfo::get_local_info_type(lo, &name, &mut t) as i64);
                o.i("type", t as i64);
            }
            11 => {
                let valid = r.i() != 0;
                let ft = file_type_of(r.i());
                let (stream, buf) = mem_stream();
                let st = hinfo::write_info_to_file(&stream, valid, &info[k], ft);
                o.i("status", st as i64);
                o.str("file", &buf.borrow());
            }
            12 => {
                let (i, v) = set_record_from(&mut r, &hrd::RUN_DATA_RECORDS);
                rd[k].record_set(i, v);
            }
            13 => rd[k].valid = r.i() != 0,
            14 => rd[k].invalidate(),
            15 => o.i("equal", b(rd[k].equal(&rd[1 - k]))),
            16 => {
                let mut index: HighsInt = -9;
                let name = r.s();
                o.i("status", hrd::get_run_data_index(lo, &name, &mut index) as i64);
                o.i("index", index as i64);
            }
            17 => {
                let kind = r.i();
                let name = r.s();
                let valid = r.i() != 0;
                let st = match kind {
                    0 => {
                        #[cfg(not(feature = "highsint64"))]
                        {
                            let mut v: i64 = -7;
                            let st = hrd::get_local_run_data_value_int64(lo, &name, valid, &rd[k], &mut v);
                            o.i("value", v);
                            st
                        }
                        #[cfg(feature = "highsint64")]
                        {
                            hrd::RunDataStatus::Ok
                        }
                    }
                    1 => {
                        let mut v: HighsInt = -7;
                        let st = hrd::get_local_run_data_value_int(lo, &name, valid, &rd[k], &mut v);
                        o.i("value", v as i64);
                        st
                    }
                    _ => {
                        let mut v = -7.0;
                        let st = hrd::get_local_run_data_value_double(lo, &name, valid, &rd[k], &mut v);
                        o.d("value", v);
                        st
                    }
                };
                o.i("status", st as i64);
            }
            18 => {
                let mut t = HighsRunDataType::Int;
                let name = r.s();
                o.i("status", hrd::get_local_run_data_type(lo, &name, &mut t) as i64);
                o.i("type", t as i64);
            }
            19 => {
                let valid = r.i() != 0;
                let ft = file_type_of(r.i());
                let (stream, buf) = mem_stream();
                let st = hrd::write_run_data_to_file(&stream, valid, &rd[k], ft);
                o.i("status", st as i64);
                o.str("file", &buf.borrow());
            }
            20 => {
                let mut opt2 = opt.clone();
                opt2.highs_debug_level = hint(&mut r);
                let ms = model_status_of(r.i());
                let solution = HighsSolution { value_valid: r.i() != 0, dual_valid: r.i() != 0, ..Default::default() };
                let basis = HighsBasis { valid: r.i() != 0, ..Default::default() };
                let lp = HighsLp::new();
                o.i("debug", hid::debug_info(&opt2, &lp, &basis, &solution, &info[k], ms) as i64);
            }
            21 => o.i("debugNoInfo", hid::debug_no_info(&info[k]) as i64),
            22 => {
                info[1 - k] = info[k].clone();
                rd[1 - k] = rd[k].clone();
            }
            _ => unreachable!(),
        }
        for (p, x) in [("i0.", &info[0]), ("i1.", &info[1])] {
            dump_records_of(&mut o, p, x.valid, &hinfo::INFO_RECORDS, |i| x.record_value(i));
        }
        for (p, x) in [("r0.", &rd[0]), ("r1.", &rd[1])] {
            dump_records_of(&mut o, p, x.valid, &hrd::RUN_DATA_RECORDS, |i| x.record_value(i));
        }
    }
    o
}

fn record_name(g: &mut Gen, specs: &[RecordSpec]) -> Vec<u8> {
    match g.below(10) {
        0 => b"no_such_info".to_vec(),
        1 => b"".to_vec(),
        2 => b"Simplex_iteration_count".to_vec(),
        _ => specs[g.below(specs.len() as u64) as usize].name.as_bytes().to_vec(),
    }
}

#[test]
fn info_and_run_data_match() {
    let mut g = Gen::new(510);
    let mut t = Tally::default();
    let ispecs = &hinfo::INFO_RECORDS;
    let rspecs = &hrd::RUN_DATA_RECORDS;
    // NaN in each double record, then debugNoInfo (its only output).
    let mut p = Prog::default();
    for (i, s) in ispecs.iter().enumerate() {
        if s.type_code == 2 {
            p.i(0).i(0).i(i as i64).d(f64::NAN);
            p.i(21).i(0);
            p.i(2).i(0);
        }
    }
    check("info edges", 0, 10, &p, 1, run_info);
    // Every record looked up with every value type, valid and not.
    let mut p = Prog::default();
    let kinds: &[i64] = if cfg!(feature = "highsint64") { &[1, 2] } else { &[0, 1, 2] };
    for valid in [1, 0] {
        for &kind in kinds {
            for s in ispecs.iter() {
                p.i(9).i(0).i(kind).s(s.name.as_bytes()).i(valid);
            }
            for s in rspecs.iter() {
                p.i(17).i(0).i(kind).s(s.name.as_bytes()).i(valid);
            }
        }
    }
    check("info edges", 1, 10, &p, 1, run_info);
    // Equality after changing one record at a time (primal_dual_integral is
    // the one the original does not compare).
    let mut p = Prog::default();
    for (i, s) in ispecs.iter().enumerate() {
        p.i(22).i(0);
        p.i(0).i(1).i(i as i64);
        match s.type_code {
            2 => {
                p.d(12.5);
            }
            _ => {
                p.i(17);
            }
        }
        p.i(6).i(0);
    }
    check("info edges", 2, 10, &p, 1, run_info);
    for case in 0..n(500) {
        let mut p = Prog::default();
        for _ in 0..1 + g.below(30) {
            let op = g.below(23) as i64;
            let k = g.below(2) as i64;
            p.i(op).i(k);
            let value = |g: &mut Gen, p: &mut Prog, s: &RecordSpec| match s.type_code {
                2 => {
                    p.d(if g.coin(20) { [f64::NAN, f64::INFINITY, -f64::INFINITY, 0.0][g.below(4) as usize] } else { g.f64_mix() });
                }
                -1 => {
                    p.i(if g.coin(30) { g.range_i64(-2, 5) } else { (g.u64() >> 1) as i64 * if g.coin(50) { -1 } else { 1 } });
                }
                _ => {
                    let wide = std::mem::size_of::<HighsInt>() == 8;
                    p.i(if g.coin(50) { g.range_i64(-2, 5) } else if wide { (g.u64() >> 2) as i64 } else { g.u32() as i32 as i64 });
                }
            };
            match op {
                0 => {
                    let i = g.below(ispecs.len() as u64) as usize;
                    p.i(i as i64);
                    value(&mut g, &mut p, &ispecs[i]);
                }
                12 => {
                    let i = g.below(rspecs.len() as u64) as usize;
                    p.i(i as i64);
                    value(&mut g, &mut p, &rspecs[i]);
                }
                1 | 13 => {
                    p.i(b(g.coin(50)));
                }
                7 | 10 => {
                    p.s(&record_name(&mut g, ispecs));
                }
                16 | 18 => {
                    p.s(&record_name(&mut g, rspecs));
                }
                9 | 17 => {
                    let kind = if cfg!(feature = "highsint64") { 1 + g.below(2) as i64 } else { g.below(3) as i64 };
                    let specs: &[RecordSpec] = if op == 9 { ispecs } else { rspecs };
                    p.i(kind).s(&record_name(&mut g, specs)).i(b(g.coin(70)));
                }
                11 | 19 => {
                    p.i(b(g.coin(60))).i(g.below(5) as i64);
                }
                20 => {
                    p.i(g.range_i64(0, 3)).i(g.below(20) as i64).i(b(g.coin(50))).i(b(g.coin(50))).i(b(g.coin(30)));
                }
                _ => {}
            }
        }
        check("info", case, 10, &p, 1, run_info);
        t.cases += 1;
    }
    report(&t, "HighsInfo, HighsRunData and HighsInfoDebug");
}

/// The generated record tables equal the reference's, and the callback
/// structs have the reference's layout.
#[test]
fn record_tables_and_callback_layout_match() {
    for (kind, specs) in [(0, &hinfo::INFO_RECORDS[..]), (1, &hrd::RUN_DATA_RECORDS[..])] {
        let live = highs_oracle::ffi5::records(kind);
        let lines: Vec<&str> = live.lines().collect();
        assert_eq!(lines.len(), specs.len(), "record count of table {kind}");
        for (line, s) in lines.iter().zip(specs) {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f[0].parse::<i32>().unwrap(), s.type_code, "{}", s.name);
            assert_eq!(f[1], s.name);
            let desc = f[2].replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\");
            assert_eq!(desc, s.description, "{}", s.name);
            assert_eq!(f[3] == "1", s.advanced, "{}", s.name);
            let d = match s.default {
                highs_rust::lp_data::highs_records::RecordDefault::Double(v) => format!("{:016x}", v.to_bits()),
                highs_rust::lp_data::highs_records::RecordDefault::Int(v) => v.to_string(),
                highs_rust::lp_data::highs_records::RecordDefault::Int64(v) => v.to_string(),
            };
            assert_eq!(f[4], d, "{}", s.name);
        }
    }
    assert_eq!(highs_oracle::ffi5::records(2), highs_rust::lp_data::highs_callback_struct::layout());
    eprintln!("[{}] record tables (41 info, 7 run data) and callback struct layout identical", highs_oracle::VARIANT);
}

// -------------------------------------------- 11: std::istream extraction --

use highs_rust::cxx::istream::{self as cis, CxxException, IStream};

/// Panics carrying `CxxException` stand for an uncaught C++ exception: the
/// generators expect them, so they are not printed.
fn quiet_cxx_exceptions() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if info.payload().downcast_ref::<CxxException>().is_none() {
                default(info);
            }
        }));
    });
}

fn run_stream(p: &Prog, _opt: &HighsOptions) -> Dump {
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    let mut ss = IStream::new(r.s());
    while r.more() {
        let op = r.i();
        o.i("op", op);
        match op {
            0 => {
                let mut v = b"keep".to_vec();
                ss.read_string(&mut v);
                o.str("s", &v);
            }
            1 => {
                let mut v = -7.25;
                ss.read_double(&mut v);
                o.d("v", v);
            }
            2 => {
                let mut v: HighsInt = -77;
                ss.read_highs_int(&mut v);
                o.i("h", v as i64);
            }
            3 => {
                let mut v: i32 = -78;
                ss.read_int(&mut v);
                o.i("int", v as i64);
            }
            4 => {
                let mut v: i64 = -79;
                ss.read_long(&mut v);
                o.i("long", v);
            }
            5 => {
                let n = r.i();
                ss.ignore(n, b'\n');
            }
            6 => {
                let mut v = b"keep".to_vec();
                ss.getline(&mut v);
                o.str("s", &v);
            }
            7 => {
                let v = r.s();
                quiet_cxx_exceptions();
                match std::panic::catch_unwind(|| cis::stoi(&v)) {
                    Ok(x) => o.i("stoi", x as i64),
                    Err(e) => {
                        let what = e.downcast_ref::<CxxException>().expect("a C++ exception").0;
                        o.i("throw", if what.contains("invalid_argument") { 1 } else { 2 });
                    }
                }
                o.i("strspn", cis::strspn(&v, b"+-0123456789eE") as i64);
            }
            _ => unreachable!(),
        }
        o.i("good", b(ss.good()));
        o.i("eof", b(ss.eof()));
        o.i("fail", b(ss.fail()));
        o.i("bad", b(ss.bad()));
        o.i("avail", ss.remaining() as i64);
    }
    o
}

const STREAM_TOKENS: [&[u8]; 44] = [
    b"1.5", b"-0", b"+", b"-", b".", b"1e", b"1e+", b"1e-3", b"1E5", b"00012", b"0x1A", b"007.5", b"-.5", b"+.e1",
    b"9223372036854775807", b"9223372036854775808", b"-9223372036854775808", b"-9223372036854775809",
    b"2147483647", b"2147483648", b"-2147483649", b"99999999999999999999", b"inf", b"-inf", b"nan", b"1.2.3",
    b"e5", b"1e400", b"-1e400", b"1e-400", b"4.9e-324", b"0.1e", b"x0", b"abc", b"#", b"Columns", b"=obj=",
    b"12ab", b"3.25e+02", b"-0.0", b"1e5e5", b"\x00", b"\xc3\xa9", b"0000000000000000000000001",
];
const STREAM_SPACE: [&[u8]; 8] = [b" ", b"  ", b"\t", b"\n", b"\r\n", b"\x0b", b"\x0c", b"\n\n"];

fn gen_stream_text(g: &mut Gen) -> Vec<u8> {
    let mut t = Vec::new();
    for _ in 0..g.below(14) {
        if g.coin(8) {
            // A long line, to cross ignore()'s limit of 80.
            let n = 70 + g.below(25) as usize;
            t.extend((0..n).map(|k| b'a' + (k % 26) as u8));
        } else {
            t.extend_from_slice(STREAM_TOKENS[g.below(STREAM_TOKENS.len() as u64) as usize]);
        }
        if g.coin(85) {
            t.extend_from_slice(STREAM_SPACE[g.below(STREAM_SPACE.len() as u64) as usize]);
        }
    }
    t
}

fn gen_stream_prog(g: &mut Gen) -> Prog {
    let mut p = Prog::default();
    p.s(&gen_stream_text(g));
    for _ in 0..1 + g.below(14) {
        let op = g.below(8) as i64;
        p.i(op);
        match op {
            5 => {
                p.i([0, 1, 2, 5, 80, 1000, -1][g.below(7) as usize]);
            }
            7 => {
                let mut v = STREAM_TOKENS[g.below(STREAM_TOKENS.len() as u64) as usize].to_vec();
                if g.coin(20) {
                    v.insert(0, b' ');
                }
                if g.coin(10) {
                    v.clear();
                }
                p.s(&v);
            }
            _ => {}
        }
    }
    p
}

#[test]
fn stream_extraction_matches() {
    let mut g = Gen::new(511);
    let mut t = Tally::default();
    for case in 0..n(2000) {
        let p = gen_stream_prog(&mut g);
        check("stream", case, 11, &p, 1, run_stream);
        t.cases += 1;
    }
    report(&t, "std::istream extraction and std::stoi");
}

// ------------------------------------------ 6: solution and basis files --

/// A fixed 2x2 LP for op 0: x0 in [0, 4], x1 in [-1, 3]; rows
/// r0 = x0 + 2 x1 in [1, 8], r1 = 3 x0 in [-inf, 6].
fn write_fixed_lp(p: &mut Prog, k: i64, names: &[&[u8]], integrality: &[i64]) {
    p.i(0).i(k);
    p.i(2).i(2);
    p.vd(&[1.0, -1.0]).vd(&[0.0, -1.0]).vd(&[4.0, 3.0]).vd(&[1.0, -f64::INFINITY]).vd(&[8.0, 6.0]);
    let mut m = HighsSparseMatrix::default();
    m.format_ = MatrixFormat::Colwise;
    m.num_col_ = 2;
    m.num_row_ = 2;
    m.start_ = vec![0, 2, 3];
    m.index_ = vec![0, 1, 0];
    m.value_ = vec![1.0, 3.0, 2.0];
    m.name_ = b"HighsLp::a_matrix_".to_vec();
    write_matrix(p, &m);
    p.i(1).d(0.0).s(b"fixed").s(b"").s(b"");
    if names.is_empty() {
        p.i(0).i(0);
    } else {
        p.i(2).s(names[0]).s(names[1]).i(2).s(names[2]).s(names[3]);
    }
    p.vi(integrality);
    p.i(0).i(0).i(0).i(0).d(0.0).vd(&[]).vd(&[]);
    p.i(0).i(0);
    for _ in 0..9 {
        // mods: all empty (the value vectors are read as doubles where
        // the shim reads doubles; empty either way)
        p.vi::<i64>(&[]);
    }
}

const FIXED_NAMES: [&[u8]; 4] = [b"x0", b"x1", b"r0", b"r1"];

fn raw_solution(basis: &str, dual: &str) -> String {
    let mut t = String::from(
        "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns 2\nx0 1.5\nx1 -0.25\n# Rows 2\nr0 1\nr1 4.5\n\n# Dual solution values\n",
    );
    t.push_str(dual);
    t.push_str("\n# Basis\n");
    t.push_str(basis);
    t
}

#[test]
fn lp_operations_solution_file_edges_match() {
    let duals = "Feasible\n# Columns 2\nx0 0.5\nx1 -2\n# Rows 2\nr0 1.25\nr1 0\n";
    let basis_v2 = "HiGHS_basis_file v2\nValid\n# Columns 2\nx0 1\nx1 0\n# Rows 2\nr0 2\nr1 1\n";
    let cases: Vec<(&str, String, Vec<&[u8]>)> = vec![
        ("raw, duals, basis v2", raw_solution(basis_v2, duals), FIXED_NAMES.to_vec()),
        ("raw, basis v1", raw_solution("HiGHS_basis_file v1\nValid\n# Columns 2\n1 0\n# Rows 2\n2 1\n", duals), FIXED_NAMES.to_vec()),
        ("raw, basis in another order", raw_solution("HiGHS_basis_file v2\nValid\n# Columns 2\nx1 1\nx0 2\n# Rows 2\nr1 0\nr0 1\n", duals), FIXED_NAMES.to_vec()),
        ("raw, basis None", raw_solution("HiGHS_basis_file v2\nNone\n", duals), FIXED_NAMES.to_vec()),
        ("raw, basis v3", raw_solution("HiGHS_basis_file v3\nValid\n", duals), FIXED_NAMES.to_vec()),
        ("raw, basis for 3 columns", raw_solution("HiGHS_basis_file v2\nValid\n# Columns 3\n", duals), FIXED_NAMES.to_vec()),
        ("raw, basis for 1 row", raw_solution("HiGHS_basis_file v2\nValid\n# Columns 2\nx0 1\nx1 0\n# Rows 1\n", duals), FIXED_NAMES.to_vec()),
        ("raw, basis name unknown", raw_solution("HiGHS_basis_file v2\nValid\n# Columns 2\nx9 1\nx1 0\n", duals), FIXED_NAMES.to_vec()),
        ("raw, status 257 and -255", raw_solution("HiGHS_basis_file v2\nValid\n# Columns 2\nx0 257\nx1 -255\n# Rows 2\nr0 4\nr1 3\n", duals), FIXED_NAMES.to_vec()),
        ("raw, duals None", raw_solution(basis_v2, "None\n"), FIXED_NAMES.to_vec()),
        ("raw, no names", raw_solution("HiGHS_basis_file v2\nValid\n# Columns 2\na 1\nb 0\n# Rows 2\nc 2\nd 1\n", duals), vec![]),
        ("raw, duplicate names", raw_solution(basis_v2, duals), vec![b"x0", b"x0", b"r0", b"r1"]),
        ("raw, 3 rows in the file", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns 2\nx0 1.5\nx1 -0.25\n# Rows 3\nr0 1\nr1 4.5\nr2 0\n".to_string(), FIXED_NAMES.to_vec()),
        ("raw, no rows section", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns 2\nx0 1.5\nx1 -0.25\n".to_string(), FIXED_NAMES.to_vec()),
        ("raw, 3 columns in the file", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns 3\n".to_string(), FIXED_NAMES.to_vec()),
        ("raw, primal None", "Model status\nInfeasible\n\n# Primal solution values\nNone\n".to_string(), FIXED_NAMES.to_vec()),
        ("raw, bound and gap lines", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\nObjective_bound 0.25\nMIP_rel_gap 0\n# Columns 2\nx0 1.5\nx1 -0.25\n# Rows 2\nr0 1\nr1 4.5\n".to_string(), FIXED_NAMES.to_vec()),
        ("raw, junk header", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\nJunk 1\n".to_string(), FIXED_NAMES.to_vec()),
        ("raw, value missing (second line)", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns 2\nx0 1.5\nx1".to_string(), FIXED_NAMES.to_vec()),
        ("raw, long status line", format!("Model status\nOptimal{}\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns 2\nx0 1.5\nx1 -0.25\n", "y".repeat(90)), FIXED_NAMES.to_vec()),
        ("raw, CR LF", raw_solution(basis_v2, duals).replace('\n', "\r\n"), FIXED_NAMES.to_vec()),
        ("sparse", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns -1\nx1 2.5\n".to_string(), FIXED_NAMES.to_vec()),
        ("partial", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns -1 Partial\nx1 2.5\n".to_string(), FIXED_NAMES.to_vec()),
        ("sparse with indices, no names", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns -2 sparse\nq 2.5 1\nq 0.5 0\n".to_string(), vec![]),
        ("sparse without index, no names", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns -1\nq 2.5\n".to_string(), vec![]),
        ("sparse, blank line", "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns -1\n\n".to_string(), FIXED_NAMES.to_vec()),
        ("MIPLIB", "=obj= 3\nx0 1\nx1 2\n".to_string(), FIXED_NAMES.to_vec()),
        ("MIPLIB, no final newline", "=obj= 3\nx1 2".to_string(), FIXED_NAMES.to_vec()),
        ("MIPLIB, no names", "=obj= 3\nx1 2\n".to_string(), vec![]),
        ("MIPLIB, unknown name", "=obj= 3\nz 2\n".to_string(), FIXED_NAMES.to_vec()),
        ("empty file", String::new(), FIXED_NAMES.to_vec()),
    ];
    let mut t = Tally::default();
    for (case, (what, text, names)) in cases.iter().enumerate() {
        for style in [0i64, 4, 5, 2] {
            if style != 0 && !what.starts_with("sparse") && !what.starts_with("partial") && style != 2 {
                continue;
            }
            let mut p = Prog::default();
            let integrality: &[i64] = if case % 3 == 0 { &[1, 0] } else { &[] };
            write_fixed_lp(&mut p, 0, names, integrality);
            write_fixed_lp(&mut p, 1, names, integrality);
            let path = write_case_file(text.as_bytes());
            p.i(47).i(0).s(&path).i(style).vd(&[9.0]).i(1);
            // The basis alone, from the same file read as a basis file.
            if let Some(at) = text.find("HiGHS_basis_file") {
                let path = write_case_file(&text.as_bytes()[at..]);
                p.i(48).i(0).s(&path).vi(&[0i64, 0]).vi(&[0i64, 0]);
            }
            check(&format!("solution file ({what})"), case as u64, 6, &p, 1, run_lp);
            remove_case_files();
            t.cases += 1;
        }
    }
    // The original loops for ever on a file that ends with an
    // Objective_bound line without a newline (H35): the port notes it.
    {
        let path = write_case_file(b"Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\nObjective_bound 0.5");
        let mut p = Prog::default();
        FixedLp::default().write(&mut p, 0);
        let mut st = LpState::default();
        let opt = HighsOptions::new();
        opt.output_flag.set(false);
        let mut rd = Reader::new(&p);
        step_lp(&mut st, &mut rd, &mut Dump::default(), &opt, false);
        let (status, notes) = ub::capture(|| {
            let (mut basis, mut sol) = (HighsBasis::default(), HighsSolution::default());
            hlu::read_solution_file(&path, &opt, &mut st.md[0].lp_, &mut basis, &mut sol, 0)
        });
        assert_eq!(status, highs_rust::lp_data::highs_status::HighsStatus::Error);
        assert!(notes.iter().any(|n| n.contains("for ever")), "the endless loop is not noted: {notes:?}");
        remove_case_files();
    }
    // A file that cannot be opened, and writing a basis three ways.
    let mut p = Prog::default();
    write_fixed_lp(&mut p, 0, &FIXED_NAMES, &[]);
    p.i(47).i(0).s(b"/nonexistent/highs/solution.sol").i(0).vd(&[]).i(0);
    p.i(48).i(0).s(b"/nonexistent/highs/basis.bas").vi(&[0i64, 0]).vi(&[0i64, 0]);
    for where_ in 0..3 {
        for valid in [0, 1] {
            p.i(49).i(0).i(where_).s(case_file_path().to_str().unwrap().as_bytes()).i(valid).vi(&[1i64, 2]).vi(&[0i64, 4]);
        }
    }
    check("basis files", 0, 6, &p, 1, run_lp);
    remove_case_files();
    t.cases += 1;
    report(&t, "solution and basis file edges");
}

/// A fixed 2x2 LP (the matrix of `write_fixed_lp`) with chosen bounds,
/// names, integrality, scaling and mods.
#[derive(Clone)]
struct FixedLp {
    col_lower: [f64; 2],
    col_upper: [f64; 2],
    row_lower: [f64; 2],
    row_upper: [f64; 2],
    names: Vec<&'static [u8]>,
    integrality: Vec<i64>,
    scale: Option<(f64, [f64; 2], [f64; 2])>,
    is_scaled: bool,
    tightened: Vec<(i64, f64)>,
}

impl Default for FixedLp {
    fn default() -> Self {
        FixedLp {
            col_lower: [0.0, -1.0],
            col_upper: [4.0, 3.0],
            row_lower: [1.0, -f64::INFINITY],
            row_upper: [8.0, 6.0],
            names: FIXED_NAMES.to_vec(),
            integrality: vec![],
            scale: None,
            is_scaled: false,
            tightened: vec![],
        }
    }
}

impl FixedLp {
    fn write(&self, p: &mut Prog, k: i64) {
        p.i(0).i(k);
        self.body(p);
    }

    /// The LP for `read_lp`, without the op and slot.
    fn body(&self, p: &mut Prog) {
        p.i(2).i(2);
        p.vd(&[1.0, -1.0]).vd(&self.col_lower).vd(&self.col_upper).vd(&self.row_lower).vd(&self.row_upper);
        let mut m = HighsSparseMatrix::default();
        m.format_ = MatrixFormat::Colwise;
        m.num_col_ = 2;
        m.num_row_ = 2;
        m.start_ = vec![0, 2, 3];
        m.index_ = vec![0, 1, 0];
        m.value_ = vec![1.0, 3.0, 2.0];
        m.name_ = b"HighsLp::a_matrix_".to_vec();
        write_matrix(p, &m);
        p.i(1).d(0.0).s(b"fixed").s(b"").s(b"");
        if self.names.is_empty() {
            p.i(0).i(0);
        } else {
            p.i(2).s(self.names[0]).s(self.names[1]).i(2).s(self.names[2]).s(self.names[3]);
        }
        p.vi(&self.integrality);
        match self.scale {
            Some((cost, c, r)) => {
                p.i(4).i(1).i(2).i(2).d(cost).vd(&c).vd(&r);
            }
            None => {
                p.i(0).i(0).i(0).i(0).d(0.0).vd(&[]).vd(&[]);
            }
        }
        p.i(b(self.is_scaled)).i(0);
        for _ in 0..7 {
            p.vi::<i64>(&[]);
        }
        let ix: Vec<i64> = self.tightened.iter().map(|t| t.0).collect();
        let v: Vec<f64> = self.tightened.iter().map(|t| t.1).collect();
        p.vi(&ix).vd(&v);
    }
}

#[test]
fn lp_operations_utils_edges_match() {
    let base = FixedLp::default();
    let mut programs: Vec<(&str, Prog)> = Vec::new();
    let mut add = |what: &'static str, lp: &FixedLp, ops: &dyn Fn(&mut Prog)| {
        let mut p = Prog::default();
        lp.write(&mut p, 0);
        lp.write(&mut p, 1);
        ops(&mut p);
        programs.push((what, p));
    };
    // cleanBounds: a crossing of exactly the tolerance is cleaned, not an error.
    add("cleanBounds at the tolerance", &FixedLp { col_lower: [1.5, -1.0], col_upper: [1.0, 3.0], row_lower: [9.0, 0.0], row_upper: [8.5, 6.0], ..base.clone() }, &|p| {
        p.i(27).i(0).d(0.5);
    });
    // unscaleSolution with a cost scale other than 1.
    add("unscale with a cost scale", &FixedLp { scale: Some((2.0, [2.0, 0.5], [4.0, 0.25])), ..base.clone() }, &|p| {
        p.i(34).i(0).vd(&[1.0, 3.0]).vd(&[0.5, -2.0]).vd(&[7.0, 1.0]).vd(&[0.25, 8.0]);
    });
    // Names appended to a hash formed by reading a basis file.
    add("append to a formed hash", &base, &|p| {
        let path = write_case_file(b"HiGHS_basis_file v2\nNone\n");
        p.i(48).i(0).s(&path).vi(&[0i64, 0]).vi(&[0i64, 0]);
        p.i(35).i(0).i(1).vd(&[1.0]).vd(&[0.0]).vd(&[2.0]);
        p.i(36).i(0).i(2).vd(&[0.0, 1.0]).vd(&[5.0, 6.0]);
    });
    // changeCoeff with |value| equal to the small value.
    add("changeCoeff at the small value", &base, &|p| {
        p.i(38).i(0).i(0).i(0).d(1e-2).d(1e-2);
        p.i(38).i(0).i(1).i(1).d(-1e-2).d(1e-2);
    });
    // changeIntegrality making every column continuous clears it.
    add("integrality cleared", &FixedLp { integrality: vec![1, 0], ..base.clone() }, &|p| {
        p.i(39).i(0).i(0).i(0).i(0).i(2).vi(&[0i64]);
        p.i(39).i(0).i(0).i(1).i(1).i(2).vi(&[1i64]);
    });
    // Integer columns in [-1, 1] and [0, 1]: only the second is binary.
    add("binary columns reported", &FixedLp { integrality: vec![1, 1], col_lower: [-1.0, 0.0], col_upper: [1.0, 1.0], ..base.clone() }, &|p| {
        p.i(44).i(0).i(2);
    });
    // A stale hash: the LP is reloaded with other names after the hash was
    // formed, then a solution file uses the new names.
    add("stale name hash", &base, &|p| {
        let path = write_case_file(b"HiGHS_basis_file v2\nNone\n");
        p.i(48).i(0).s(&path).vi(&[0i64, 0]).vi(&[0i64, 0]);
        FixedLp { names: vec![b"y0", b"y1", b"s0", b"s1"], ..FixedLp::default() }.write(p, 0);
        let path = write_case_file(b"=obj= 1\ny1 2\n");
        p.i(47).i(0).s(&path).i(0).vd(&[]).i(0);
    });
    // Semi-variables with values exactly at the tolerances.
    add("semi-variable at the tolerance", &base, &|p| {
        for (primal, t) in [(0.5, 2), (-0.5, 3), (0.5, 0)] {
            p.i(59).i(0).i(1).d(0.5).d(0.5).d(primal).d(2.0).d(3.0).i(t);
        }
    });
    add("withoutSemiVariables at the tolerance", &FixedLp { integrality: vec![2, 3], col_lower: [1.0, 2.0], col_upper: [4.0, 5.0], ..base.clone() }, &|p| {
        p.i(54).i(0).i(1).vd(&[0.5, 3.0]).vd(&[6.5, 1.5]).d(0.5);
        p.i(54).i(0).i(1).vd(&[0.25, 0.75]).vd(&[0.0, 0.0]).d(0.5);
    });
    add("active upper bound at the tolerance", &FixedLp { tightened: vec![(0, 4.0)], ..base.clone() }, &|p| {
        p.i(26).i(0).vd(&[3.5, 0.0]).d(0.5);
        p.i(26).i(0).vd(&[3.75, 0.0]).d(0.5);
        p.i(26).i(0).vd(&[3.0, 0.0]).d(0.5);
    });
    let mut t = Tally::default();
    for (case, (what, p)) in programs.iter().enumerate() {
        check(&format!("LP utilities ({what})"), case as u64, 6, p, 1, run_lp);
        t.cases += 1;
    }
    remove_case_files();
    report(&t, "LP utility edges");
}

// ----------------------- 12: HighsSolution, its debug, HighsModelUtils --

use highs_rust::lp_data::hconst::HighsDebugStatus;
use highs_rust::lp_data::highs_debug as hdbg;
use highs_rust::lp_data::highs_ranging::HighsRanging;
use highs_rust::lp_data::highs_model_utils as hmu;
use highs_rust::lp_data::highs_solution::{self as hsol, HighsPrimalDualErrors};
use highs_rust::lp_data::highs_solution_debug as hsd;

#[derive(Clone, Default)]
struct SolState {
    model: HighsModel,
    sol: HighsSolution,
    basis: HighsBasis,
    info: hinfo::HighsInfo,
    errors: HighsPrimalDualErrors,
    ms: HighsModelStatus,
    opt: Option<HighsOptions>,
}

fn dump_errors(o: &mut Dump, e: &HighsPrimalDualErrors) {
    o.i("e.num_nonzero_basic_duals", e.num_nonzero_basic_duals as i64);
    o.d("e.max_nonzero_basic_dual", e.max_nonzero_basic_dual);
    o.d("e.sum_nonzero_basic_duals", e.sum_nonzero_basic_duals);
    o.i("e.num_off_bound_nonbasic", e.num_off_bound_nonbasic as i64);
    o.d("e.max_off_bound_nonbasic", e.max_off_bound_nonbasic);
    o.d("e.sum_off_bound_nonbasic", e.sum_off_bound_nonbasic);
    o.i("e.glpsol_num_primal_residual_errors", e.glpsol_num_primal_residual_errors as i64);
    o.i("e.glpsol_num_dual_residual_errors", e.glpsol_num_dual_residual_errors as i64);
    for x in [&e.glpsol_max_primal_residual, &e.glpsol_max_primal_infeasibility, &e.glpsol_max_dual_residual, &e.glpsol_max_dual_infeasibility] {
        o.d("e.abs", x.absolute_value);
        o.i("e.abs_ix", x.absolute_index as i64);
        o.d("e.rel", x.relative_value);
        o.i("e.rel_ix", x.relative_index as i64);
    }
}

fn basis_status_of_i(v: i64) -> HighsBasisStatus {
    read_basis_statuses(&mut Reader::new(&{
        let mut p = Prog::default();
        p.vi(&[v]);
        p
    }))[0]
}

fn step_solution(st: &mut SolState, r: &mut Reader, o: &mut Dump, opt: &HighsOptions, dump_every: bool) {
    if st.opt.is_none() {
        st.opt = Some(opt.clone());
    }
    let so = st.opt.as_mut().unwrap();
    let op = r.i();
    o.i("op", op);
    let mut model_changed = false;
    let lo = so.log_options.clone();
    match op {
        0 => {
            read_lp(r, &mut st.model.lp_);
            st.model.hessian_.clear();
            model_changed = true;
        }
        1 => {
            let path = r.s();
            let quiet = HighsOptions::new();
            quiet.output_flag.set(false);
            st.model.clear();
            if let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) {
                o.i("read", reader.read_model_from_file(&quiet, &path, &mut st.model) as i64);
            }
            st.model.lp_.set_matrix_dimensions();
            model_changed = true;
        }
        2 => {
            st.sol.value_valid = r.i() != 0;
            st.sol.dual_valid = r.i() != 0;
            st.sol.col_value = r.vd();
            st.sol.row_value = r.vd();
            st.sol.col_dual = r.vd();
            st.sol.row_dual = r.vd();
        }
        3 => {
            st.basis.valid = r.i() != 0;
            st.basis.useful = r.i() != 0;
            st.basis.col_status = read_basis_statuses(r);
            st.basis.row_status = read_basis_statuses(r);
        }
        4 => {
            so.primal_feasibility_tolerance = r.d();
            so.dual_feasibility_tolerance = r.d();
            so.mip_feasibility_tolerance = r.d();
            so.primal_residual_tolerance = r.d();
            so.dual_residual_tolerance = r.d();
            so.optimality_tolerance = r.d();
            so.kkt_tolerance = r.d();
            so.solve_relaxation = r.i() != 0;
            so.highs_debug_level = hint(r);
            so.glpsol_cost_row_location = hint(r);
        }
        5 => {
            st.info.objective_function_value = r.d();
            st.info.primal_solution_status = hint(r);
            st.info.dual_solution_status = hint(r);
            st.info.mip_gap = r.d();
            st.info.mip_dual_bound = r.d();
            st.info.valid = r.i() != 0;
            st.info.max_integrality_violation = r.d();
        }
        6 | 7 => {
            let with_errors = r.i() != 0;
            let get_residuals = r.i() != 0;
            let e = if with_errors { Some(&mut st.errors) } else { None };
            if op == 6 {
                hsol::get_kkt_failures_model(so, &st.model, &st.sol, &st.basis, &mut st.info, e, get_residuals);
            } else {
                hsol::get_lp_kkt_failures(so, &st.model.lp_, &st.sol, &st.basis, &mut st.info, e, get_residuals);
            }
        }
        8 => o.vd("effective_costs", &hsol::get_effective_costs(&st.model.lp_, so)),
        9 => {
            let (mut num, mut mx): (HighsInt, f64) = (-3, -3.0);
            o.i("ok", b(hsol::get_complementarity_violations(&st.model.lp_, &st.sol, r.d(), &mut num, &mut mx)));
            o.i("num", num as i64);
            o.d("max", mx);
        }
        10 => {
            let mut v = -3.0;
            o.i("ok", b(hsol::compute_dual_objective_value_model(&st.model, &st.sol, &mut v)));
            o.d("dual_objective", v);
            v = -3.0;
            o.i("ok", b(hsol::compute_dual_objective_value(None, &st.model.lp_, &st.sol, &mut v)));
            o.d("dual_objective", v);
        }
        11 | 12 => {
            st.ms = model_status_of(r.i());
            let message = r.s();
            if op == 11 {
                hsol::lp_kkt_check(&mut st.ms, &mut st.info, &st.model.lp_, &st.sol, &st.basis, so, &message);
            } else {
                hsol::lp_no_basis_kkt_check(&mut st.ms, &mut st.info, &st.model.lp_, &st.sol, so, &message);
            }
        }
        13 => hsol::refine_basis(&st.model.lp_, &st.sol, &mut st.basis),
        14 => {
            let (lp, s) = (&st.model.lp_, &st.sol);
            o.i("consistent", b(hsol::is_basis_consistent(lp, &st.basis)));
            o.i("basis_size", b(hsol::is_basis_right_size(lp, &st.basis)));
            o.i("col_primal", b(hsol::is_col_primal_solution_right_size(lp, s)));
            o.i("row_primal", b(hsol::is_row_primal_solution_right_size(lp, s)));
            o.i("primal", b(hsol::is_primal_solution_right_size(lp, s)));
            o.i("col_dual", b(hsol::is_col_dual_solution_right_size(lp, s)));
            o.i("row_dual", b(hsol::is_row_dual_solution_right_size(lp, s)));
            o.i("dual", b(hsol::is_dual_solution_right_size(lp, s)));
            o.i("solution", b(hsol::is_solution_right_size(lp, s)));
        }
        15 => {
            let m = r.s();
            o.i("failures", b(hsol::report_kkt_failures(&st.model.lp_, so, &st.info, &m)));
        }
        16 | 17 => {
            let num_entries = hint(r);
            let packed = r.i() != 0;
            let index: Vec<HighsInt> = r.vi();
            let value = r.vd();
            let ix = packed.then_some(index.as_slice());
            if op == 16 {
                let check = r.i() != 0;
                o.i("status", hsol::assess_user_col_values(&st.model.lp_, so, num_entries, ix, &value, check) as i64);
            } else {
                let mut col_value = r.vd();
                hsol::assign_user_col_values(st.model.lp_.num_col_, &mut col_value, num_entries, ix, &value);
                o.vd("col_value", &col_value);
            }
        }
        18 => o.d("objective", hsol::compute_objective_value(&st.model.lp_, &st.sol)),
        19 => {
            let (prefix, message) = (r.s(), r.s());
            st.sol.print(&prefix, &message);
            st.basis.print(&prefix, &message);
        }
        20 => {
            let where_ = r.i();
            let _path = r.s();
            let status = model_status_of(r.i());
            let style = hint(r);
            let buf = Rc::new(RefCell::new(Vec::<u8>::new()));
            let file = match where_ {
                0 => Some(LpLogStream::Writer(buf.clone())),
                1 => Some(LpLogStream::Stdout),
                _ => None,
            };
            hmu::write_solution_file(file.as_ref(), so, &st.model, &st.basis, &st.sol, &st.info, status, style);
            if where_ == 0 {
                o.str("file", &buf.borrow());
            }
        }
        21 => {
            let t = file_type_of(r.i());
            o.i("status", hmu::normalise_names(&lo, &mut st.model.lp_, t) as i64);
            let lp = &st.model.lp_;
            o.str("col_prefix", &lp.col_name_prefix_);
            o.i("col_suffix", lp.col_name_suffix_ as i64);
            o.str("row_prefix", &lp.row_name_prefix_);
            o.i("row_suffix", lp.row_name_suffix_ as i64);
            model_changed = true;
        }
        22 => match r.i() {
            0 => {
                let s = basis_status_of_i(r.i());
                let (l, u) = (r.d(), r.d());
                o.str("s", hmu::status_to_string(s, l, u).as_bytes());
                o.i("checked", hmu::checked_var_highs_nonbasic_status(s, l, u) as i64);
            }
            1 => o.str("s", hmu::type_to_string(var_type(r.i())).as_bytes()),
            2 => o.str("s", hmu::util_solution_status_to_string(hint(r)).as_bytes()),
            3 => {
                let t = hmu::util_basis_status_to_string(basis_status_of_i(r.i()));
                o.str("full", &t.full_);
                o.str("s2", &t.s2_);
            }
            4 => o.str("s", hmu::util_basis_validity_to_string(hint(r)).as_bytes()),
            5 => {
                let m = model_status_of(r.i());
                o.str("s", hmu::util_model_status_to_string(m).as_bytes());
                o.i("status", hmu::highs_status_from_highs_model_status(m) as i64);
            }
            6 => o.str("s", hmu::util_presolve_rule_type_to_string(hint(r)).as_bytes()),
            7 => {
                use highs_rust::lp_data::hconst::HighsPostsolveStatus as P;
                let p = [P::NotPresolved, P::NoPrimalSolutionError, P::SolutionRecovered, P::BasisError][(r.i() + 1) as usize];
                o.str("s", hmu::util_postsolve_status_to_string(p).as_bytes());
            }
            8 => {
                let f = r.s();
                o.i("type", hmu::get_file_type(&String::from_utf8_lossy(&f)) as i64);
            }
            9 => {
                let n = r.i();
                let names: Vec<Vec<u8>> = (0..n).map(|_| r.s()).collect();
                o.i("illegal", b(hmu::has_illegal_name_for_lp_file(&names)));
                let mut x = names.first().cloned().unwrap_or_default();
                o.i("spaces", b(hmu::replace_spaces_by_underscores(&mut x)));
                o.str("replaced", &x);
            }
            _ => {
                let d = |v: i64| {
                    use HighsDebugStatus as D;
                    [D::NotChecked, D::Ok, D::SmallError, D::Warning, D::LargeError, D::Error, D::ExcessiveError, D::LogicalError][(v + 1) as usize]
                };
                let (a, c) = (d(r.i()), d(r.i()));
                o.i("to_status", hdbg::debug_debug_to_highs_status(a) as i64);
                o.i("worse", hdbg::debug_worse_status(a, c) as i64);
            }
        },
        23 => {
            let message = r.s();
            let status = if r.i() != 0 {
                let m = model_status_of(r.i());
                hsd::debug_highs_solution_with_status(&message, so, &st.model, &st.sol, &st.basis, m, &st.info)
            } else {
                hsd::debug_highs_solution(&message, so, &st.model, &st.sol, &st.basis)
            };
            o.i("debug", status as i64);
        }
        24 => {
            let lp = &st.model.lp_;
            o.i("consistent", hsd::debug_highs_basis_consistent(so, lp, &st.basis) as i64);
            o.i("basis_size", hsd::debug_basis_right_size(so, lp, &st.basis) as i64);
            o.i("primal_size", hsd::debug_primal_solution_right_size(so, lp, &st.sol) as i64);
            o.i("dual_size", hsd::debug_dual_solution_right_size(so, lp, &st.sol) as i64);
            o.i("analyse", hsd::debug_analyse_primal_dual_errors(so, &mut st.errors) as i64);
        }
        25 => {
            let mut other = st.info.clone();
            other.objective_function_value = r.d();
            other.primal_solution_status = hint(r);
            other.dual_solution_status = hint(r);
            other.num_primal_infeasibilities = hint(r);
            other.sum_primal_infeasibilities = r.d();
            other.max_primal_infeasibility = r.d();
            other.num_dual_infeasibilities = hint(r);
            other.sum_dual_infeasibilities = r.d();
            other.max_dual_infeasibility = r.d();
            o.i("compare", hsd::debug_compare_highs_info(so, &st.info, &other) as i64);
        }
        26 => hsol::reset_model_status_and_highs_info(&mut st.ms, &mut st.info),
        27 => {
            let m = &st.model;
            o.d("objective", m.objective_value(&st.sol.col_value));
            let mut g = Vec::new();
            m.objective_gradient(&st.sol.col_value, &mut g);
            o.vd("gradient", &g);
            let mut copy = m.clone();
            o.i("equal", b(copy == *m));
            copy.flip_objective_and_sense();
            o.i("equal_flipped", b(copy == *m));
            o.i("equal_but_for_names", b(copy.equal_but_for_names(m)));
            o.i("compatible", m.lp_hessian_dimensions_compatible(&lo) as i64);
            let mut copy2 = m.clone();
            copy2.hessian_.negate();
            o.i("equal_negated_hessian", b(copy2 == *m));
        }
        29 => {
            let where_ = r.i();
            let _path = r.s();
            let objective = r.d();
            let style = hint(r);
            let mut ranging = HighsRanging { valid: r.i() != 0, ..Default::default() };
            for rec in [
                &mut ranging.col_cost_up,
                &mut ranging.col_cost_dn,
                &mut ranging.col_bound_up,
                &mut ranging.col_bound_dn,
                &mut ranging.row_bound_up,
                &mut ranging.row_bound_dn,
            ] {
                rec.value_ = r.vd();
                rec.objective_ = r.vd();
                rec.in_var_ = r.vi();
                rec.ou_var_ = r.vi();
            }
            if r.i() != 0 {
                ranging.clear();
            }
            o.i("ranging.valid", b(ranging.valid));
            o.i("ranging.size", (ranging.col_cost_up.value_.len() + ranging.row_bound_dn.ou_var_.len()) as i64);
            let buf = Rc::new(RefCell::new(Vec::<u8>::new()));
            let file = if where_ == 0 { LpLogStream::Writer(buf.clone()) } else { LpLogStream::Stdout };
            highs_rust::lp_data::highs_ranging::write_ranging_file(&file, &st.model.lp_, objective, &st.basis, &st.sol, &ranging, style);
            if where_ == 0 {
                o.str("file", &buf.borrow());
            }
        }
        28 => {
            so.infinite_cost = r.d();
            so.infinite_bound = r.d();
            o.i("status", st.model.assess(so) as i64);
            model_changed = true;
        }
        _ => unreachable!(),
    }
    if dump_every || !r.more() {
        o.i("ms", st.ms as i64);
        dump_records_of(o, "info.", st.info.valid, &hinfo::INFO_RECORDS, |i| st.info.record_value(i));
        dump_errors(o, &st.errors);
        dump_solution(o, &st.sol);
        dump_basis(o, &st.basis);
        if model_changed || !r.more() {
            o.s.extend_from_slice(&dump_model(&st.model));
        }
    }
}

fn run_solution(p: &Prog, opt: &HighsOptions) -> Dump {
    run_solution_dumping(p, opt, true)
}

fn run_solution_dumping(p: &Prog, opt: &HighsOptions, dump_every: bool) -> Dump {
    let mut st = SolState::default();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_solution(&mut st, &mut r, &mut o, opt, dump_every);
    }
    o
}

/// The shadow run of program 12 (see `shadow_step_lp`).
fn shadow_step_solution(st: &mut SolState, one: &Prog, opt: &HighsOptions, dump_every: bool) -> bool {
    quiet_cxx_exceptions();
    let saved = st.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ub::capture(|| {
            capture_printf(|| {
                let mut rd = Reader::new(one);
                step_solution(st, &mut rd, &mut Dump::default(), opt, dump_every)
            })
        })
    }));
    match result {
        Ok((_, notes)) if notes.is_empty() => true,
        Ok(_) => {
            *st = saved;
            false
        }
        Err(e) if e.downcast_ref::<CxxException>().is_some() => {
            *st = saved;
            false
        }
        Err(e) => std::panic::resume_unwind(e),
    }
}

/// Values for a solution vector: near the bounds, between them, or far.
fn sol_values(g: &mut Gen, lower: &[f64], upper: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| {
            let (l, u) = (lower.get(j).copied().unwrap_or(0.0), upper.get(j).copied().unwrap_or(0.0));
            match g.below(6) {
                0 if l.is_finite() => l,
                1 if u.is_finite() => u,
                2 if l.is_finite() => l - [1e-8, 1e-6, 0.5, 3.0][g.below(4) as usize],
                3 if u.is_finite() => u + [1e-8, 1e-6, 0.5, 3.0][g.below(4) as usize],
                4 => [0.0, 0.5, -1.0, 1e-9, 2.5][g.below(5) as usize],
                _ => m_value(g),
            }
        })
        .collect()
}

/// The duals: zero mostly, small or signed otherwise.
fn dual_values(g: &mut Gen, n: usize) -> Vec<f64> {
    (0..n).map(|_| if g.coin(40) { 0.0 } else { [1e-9, -1e-9, 1e-6, -0.5, 2.0, -3.0][g.below(6) as usize] }).collect()
}

/// A plausible solution: row values from the column values (mostly), or
/// perturbed.
fn gen_solution(g: &mut Gen, p: &mut Prog, lp: &HighsLp) {
    let (nc, nr) = (lp.num_col_.max(0) as usize, lp.num_row_.max(0) as usize);
    let value_valid = g.coin(85);
    let dual_valid = value_valid && g.coin(70);
    p.i(b(value_valid)).i(b(dual_valid));
    let x = sol_values(g, &lp.col_lower_, &lp.col_upper_, nc);
    let mut y = vec![0.0; nr];
    if lp_valid(lp) && lp.a_matrix_.format_ == MatrixFormat::Colwise {
        let _ = hlu::calculate_row_values_quad(lp, &x, &mut y, -1);
    }
    for v in y.iter_mut() {
        if g.coin(20) {
            *v += [1e-8, -1e-6, 0.5][g.below(3) as usize];
        }
    }
    p.vd(&x).vd(&y);
    p.vd(&dual_values(g, nc)).vd(&dual_values(g, nr));
}

fn gen_solution_op(g: &mut Gen, st: &SolState, instance: bool) -> Option<Prog> {
    let mut p = Prog::default();
    let lp = &st.model.lp_;
    let (nc, nr) = (lp.num_col_ as i64, lp.num_row_ as i64);
    let valid = lp_valid(lp);
    let colwise = lp.a_matrix_.format_ == MatrixFormat::Colwise;
    let s = &st.sol;
    let sized = |v: &Vec<f64>, n: i64| v.len() as i64 >= n;
    let primal_ok = !s.value_valid || (sized(&s.col_value, nc) && sized(&s.row_value, nr));
    let dual_ok = !s.dual_valid || (sized(&s.col_dual, nc) && sized(&s.row_dual, nr));
    let basis_ok = !st.basis.valid
        || !s.value_valid
        || (st.basis.col_status.len() as i64 >= nc
            && st.basis.row_status.len() as i64 >= nr
            && sized(&s.col_dual, nc)
            && sized(&s.row_dual, nr));
    let qp_ok = !st.model.is_qp() || (st.model.hessian_.dim() as i64 == nc && sized(&s.col_value, nc));
    let kkt_ok = valid && colwise && primal_ok && dual_ok && basis_ok && qp_ok;
    let pick = |g: &mut Gen, v: &[f64]| v[g.below(v.len() as u64) as usize];
    let op = if instance {
        [2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 20, 20, 21, 23, 24, 27, 28, 29][g.below(24) as usize]
    } else {
        g.below(30) as i64
    };
    p.i(op);
    let ok = match op {
        0 => {
            let (c, r) = (g.below(7) as i64, g.below(7) as i64);
            let consistent = g.coin(90);
            gen_lp(g, &mut p, c, r, consistent);
            !instance
        }
        1 => false,
        2 => {
            gen_solution(g, &mut p, lp);
            true
        }
        3 => {
            let v = g.coin(80);
            p.i(b(v)).i(b(g.coin(80)));
            let d = |g: &mut Gen| if g.coin(90) { 0 } else { g.range_i64(-1, 1) };
            let (a, c) = (d(g), d(g));
            p.vi(&statuses(g, nc + a)).vi(&statuses(g, nr + c));
            true
        }
        4 => {
            for _ in 0..6 {
                p.d(pick(g, &[1e-7, 1e-6, 1e-9, 0.5, 1e-7]));
            }
            p.d(pick(g, &[1e-7, 1e-7, 1e-5]));
            p.i(b(g.coin(30))).i(g.range_i64(0, 3)).i(g.range_i64(-2, nr + 2));
            true
        }
        5 => {
            p.d(m_value(g)).i(g.range_i64(-1, 2)).i(g.range_i64(-1, 2));
            p.d(pick(g, &[f64::INFINITY, 0.0, 0.25, 1e-5])).d(m_value(g)).i(b(g.coin(70))).d(pick(g, &[0.0, 1e-7, 0.5, -1.0]));
            true
        }
        6 | 7 => {
            p.i(b(g.coin(60))).i(b(g.coin(60)));
            kkt_ok
        }
        8 => valid && colwise,
        9 => {
            p.d(pick(g, &[1e-7, 0.5]));
            kkt_ok
        }
        10 => kkt_ok,
        11 | 12 => {
            p.i(g.range_i64(0, 19)).s([b"".as_ref(), b"test"][g.below(2) as usize]);
            kkt_ok && (op == 12 || basis_ok)
        }
        13 => {
            valid && st.basis.col_status.len() as i64 >= nc && st.basis.row_status.len() as i64 >= nr && primal_ok
        }
        14 => valid,
        15 => {
            p.s([b"".as_ref(), b"check"][g.below(2) as usize]);
            valid
        }
        16 | 17 => {
            let packed = g.coin(50);
            let n = if packed { g.range_i64(-1, 4) } else if g.coin(85) { nc } else { nc + 1 };
            let m = n.max(0) as usize;
            let index: Vec<i64> = (0..m).map(|_| if op == 17 || g.coin(90) { g.below(nc.max(1) as u64) as i64 } else { nc }).collect();
            let value = sol_values(g, &lp.col_lower_, &lp.col_upper_, m);
            p.i(n).i(b(packed)).vi(&index).vd(&value);
            if op == 16 {
                p.i(b(g.coin(80)));
            } else {
                let k = g.below(3) as usize;
                p.vd(&vals(g, k));
            }
            // A packed call needs a nonempty index array: an empty vector's
            // data() may be null, which the original reads as "not packed".
            valid && (!packed || m > 0) && (op == 16 || ((packed && nc > 0) || (!packed && n == nc)))
        }
        18 => valid && sized(&s.col_value, nc),
        19 => {
            p.s([b"".as_ref(), b">"][g.below(2) as usize]).s(b"msg");
            true
        }
        20 => {
            let where_ = [0, 0, 1, 2][g.below(4) as usize];
            p.i(where_).s(case_file_path().to_str().unwrap().as_bytes()).i(g.range_i64(0, 19)).i(g.range_i64(-1, 5));
            let names_ok = lp.col_names_.len() as i64 == nc && lp.row_names_.len() as i64 == nr;
            let basis_sized = !st.basis.valid || (st.basis.col_status.len() as i64 >= nc && st.basis.row_status.len() as i64 >= nr);
            kkt_ok && names_ok && basis_sized && (lp.integrality_.is_empty() || lp.integrality_.len() as i64 >= nc)
        }
        21 => {
            p.i(g.range_i64(0, 4));
            nc >= 0 && nr >= 0
        }
        22 => {
            let kind = g.below(11) as i64;
            p.i(kind);
            match kind {
                0 => {
                    p.i(g.below(5) as i64).d(pick(g, &[0.0, 1.0, -f64::INFINITY])).d(pick(g, &[0.0, 1.0, f64::INFINITY]));
                }
                1 | 3 => {
                    p.i(g.below(if kind == 1 { 5 } else { 5 }) as i64);
                }
                2 | 4 | 6 => {
                    p.i(g.range_i64(-2, 25));
                }
                5 => {
                    p.i(g.range_i64(0, 19));
                }
                7 => {
                    p.i(g.range_i64(-1, 2));
                }
                8 => {
                    p.s([b"a.mps".as_ref(), b"b.LP", b"c.Mps.gz", b"noext", b".lp", b"x.lp."][g.below(6) as usize]);
                }
                9 => {
                    let n = g.below(4) as i64;
                    p.i(n);
                    for _ in 0..n {
                        p.s([b"x1".as_ref(), b"a b", b"1x", b".r", b"x+y", b"", b"q\xe2\x80\x98", b"\xc3\xa9", b"_k"][g.below(9) as usize]);
                    }
                }
                _ => {
                    p.i(g.range_i64(-1, 6)).i(g.range_i64(-1, 6));
                }
            }
            true
        }
        23 => {
            p.s(b"debug");
            let with = g.coin(50);
            p.i(b(with));
            if with {
                p.i(g.range_i64(0, 19));
            }
            kkt_ok && basis_ok
        }
        24 => valid,
        25 => {
            let i = &st.info;
            let near = |g: &mut Gen, v: f64| if g.coin(50) { v } else { v * (1.0 + [1e-13, 1e-9, 1e-3][g.below(3) as usize]) + 1e-300 };
            p.d(near(g, i.objective_function_value)).i(i.primal_solution_status as i64).i(i.dual_solution_status as i64 + g.below(2) as i64);
            p.i(i.num_primal_infeasibilities as i64).d(near(g, i.sum_primal_infeasibilities)).d(near(g, i.max_primal_infeasibility));
            p.i(i.num_dual_infeasibilities as i64 + g.below(2) as i64).d(near(g, i.sum_dual_infeasibilities)).d(near(g, i.max_dual_infeasibility));
            true
        }
        26 => true,
        27 => {
            valid && sized(&s.col_value, nc) && (!st.model.is_qp() || st.model.hessian_.dim() as i64 <= s.col_value.len() as i64 && st.model.hessian_.dim() as i64 == nc)
        }
        28 => {
            p.d(pick(g, &[1e20, 10.0])).d(pick(g, &[1e20, 5.0]));
            valid
        }
        29 => {
            p.i([0, 0, 1][g.below(3) as usize]).s(case_file_path().to_str().unwrap().as_bytes());
            p.d(m_value(g)).i([0, 1, 1, 4][g.below(4) as usize]).i(b(g.coin(85)));
            for k in 0..6 {
                let n = if k < 4 { nc } else { nr }.max(0) as usize;
                let v: Vec<f64> = (0..n).map(|_| if g.coin(15) { pick(g, &[f64::INFINITY, -f64::INFINITY, 0.0]) } else { m_value(g) }).collect();
                let w: Vec<f64> = (0..n).map(|_| if g.coin(15) { pick(g, &[f64::INFINITY, -f64::INFINITY, 0.0]) } else { m_value(g) }).collect();
                let ix: Vec<i64> = (0..n).map(|_| g.range_i64(-1, 5)).collect();
                p.vd(&v).vd(&w).vi(&ix).vi(&ix);
            }
            p.i(b(g.coin(10)));
            let names_ok = lp.col_names_.len() as i64 == nc && lp.row_names_.len() as i64 == nr;
            valid
                && names_ok
                && st.basis.col_status.len() as i64 >= nc
                && st.basis.row_status.len() as i64 >= nr
                && sized(&s.col_value, nc)
                && sized(&s.row_value, nr)
        }
        _ => unreachable!(),
    };
    ok.then_some(p)
}

#[test]
fn solution_operations_match() {
    let mut g = Gen::new(512);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 1);
    let mut hist = [0u64; 30];
    let mut rejected = [0u64; 30];
    for case in 0..n(300) {
        let mut p = Prog::default();
        let mut st = SolState::default();
        let mut one = Prog::default();
        one.i(0);
        let (c, r) = (g.below(7) as i64, g.below(7) as i64);
        gen_lp(&mut g, &mut one, c, r, true);
        assert!(shadow_step_solution(&mut st, &one, &opt, true));
        append(&mut p, &one);
        let mut ops = 0;
        let mut attempts = 0;
        while ops < 5 + g.below(25) && attempts < 1000 {
            attempts += 1;
            let Some(one) = gen_solution_op(&mut g, &st, false) else { continue };
            if !shadow_step_solution(&mut st, &one, &opt, true) {
                rejected[one.ia[0] as usize] += 1;
                continue;
            }
            hist[one.ia[0] as usize] += 1;
            append(&mut p, &one);
            ops += 1;
        }
        check("solution", case, 12, &p, 1, run_solution);
        remove_case_files();
        t.cases += 1;
    }
    report(&t, "HighsSolution, HighsSolutionDebug, HighsModelUtils");
    eprintln!("    operations per kind: {hist:?}");
    eprintln!("    left out: {rejected:?}");
    assert!(hist.iter().enumerate().all(|(i, &h)| h > 0 || i == 1), "operations never generated");
}

#[test]
fn solution_operations_on_instances_match() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(513);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 1);
    for round in 0..scale() {
        for (case, f) in files.iter().enumerate() {
            let path = f.to_str().unwrap().as_bytes().to_vec();
            let mut p = Prog::default();
            let mut st = SolState::default();
            let mut one = Prog::default();
            one.i(1).s(&path);
            assert!(shadow_step_solution(&mut st, &one, &opt, false));
            append(&mut p, &one);
            for _ in 0..8 + g.below(8) {
                let Some(one) = gen_solution_op(&mut g, &st, true) else { continue };
                if shadow_step_solution(&mut st, &one, &opt, false) {
                    append(&mut p, &one);
                }
            }
            check("solution instance", round * 1000 + case as u64, 13, &p, 1, |p, opt| run_solution_dumping(p, opt, false));
            remove_case_files();
            t.cases += 1;
        }
    }
    report(&t, "HighsSolution and HighsModelUtils on the instance models");
}

/// Program 12 on fixed LPs: the paths that random solutions rarely reach.
#[test]
fn solution_operations_edges_match() {
    let base = FixedLp::default();
    let tol_op = |p: &mut Prog, pf: f64| {
        p.i(4);
        for v in [pf, 1e-7, 1e-6, 1e-7, 1e-7, 1e-7, 1e-7] {
            p.d(v);
        }
        p.i(0).i(1).i(0);
    };
    let sol_op = |p: &mut Prog, vv: bool, dv: bool, x: &[f64], y: &[f64], cd: &[f64], rd: &[f64]| {
        p.i(2).i(b(vv)).i(b(dv)).vd(x).vd(y).vd(cd).vd(rd);
    };
    let mut programs: Vec<(&str, Prog)> = Vec::new();
    let mut add = |what: &'static str, lp: &FixedLp, ops: &dyn Fn(&mut Prog)| {
        let mut p = Prog::default();
        p.i(0);
        lp.body(&mut p);
        ops(&mut p);
        programs.push((what, p));
    };
    // A value 1e-6 below a bound of 5: at the bound by the squared test.
    add("at bound by the squared residual", &FixedLp { col_lower: [5.0, 0.0], col_upper: [10.0, 1.0], ..base.clone() }, &|p| {
        tol_op(p, 1e-7);
        sol_op(p, true, false, &[5.0 - 1e-6, 0.5], &[6.0 - 1e-6, 15.0 - 3e-6], &[], &[]);
        p.i(7).i(1).i(1);
    });
    // A free column singleton in an equality row passes its cost on.
    let free = FixedLp { col_lower: [0.0, -f64::INFINITY], col_upper: [4.0, f64::INFINITY], row_lower: [4.0, -f64::INFINITY], row_upper: [4.0, 6.0], ..base.clone() };
    add("effective costs", &free, &|p| {
        p.i(8);
    });
    add("complementarity of a free column", &free, &|p| {
        sol_op(p, true, true, &[1.0, 1.5], &[4.0, 3.0], &[0.0, 0.5], &[0.0, 0.0]);
        p.i(9).d(1e-7);
        p.i(10);
    });
    // lpKktCheck promoting Unknown, and Unbounded from UnboundedOrInfeasible.
    for (what, status) in [("Unknown promoted to Optimal", 15i64), ("Unbounded from UnboundedOrInfeasible", 9), ("Optimal kept", 7)] {
        add(what, &base, &move |p| {
            tol_op(p, 1e-7);
            // Optimal: x0 at its lower bound, x1 at its upper bound, duals
            // equal to the costs.
            sol_op(p, true, true, &[0.0, 3.0], &[6.0, 0.0], &[1.0, -1.0], &[0.0, 0.0]);
            p.i(11).i(status).s(b"");
            p.i(12).i(status).s(b"edge");
        });
    }
    // refineBasis without a solution: |lower| == |upper|.
    add("refineBasis on [-1, 1]", &FixedLp { col_lower: [-1.0, -2.0], col_upper: [1.0, 1.0], ..base.clone() }, &|p| {
        p.i(3).i(1).i(1).vi(&[4i64, 4]).vi(&[4i64, 1]);
        p.i(13);
    });
    // User values: an undefined value is not checked.
    add("undefined user value", &base, &|p| {
        p.i(16).i(2).i(0).vi::<i64>(&[]).vd(&[f64::INFINITY, 9.0]).i(1);
    });
    // A MIP with an infinite gap: no bound and gap lines.
    add("MIP without a gap", &FixedLp { integrality: vec![1, 0], ..base.clone() }, &|p| {
        sol_op(p, true, false, &[1.0, 0.5], &[2.0, 3.0], &[], &[]);
        p.i(5).d(1.5).i(2).i(0).d(f64::INFINITY).d(1.0).i(1).d(0.0);
        p.i(20).i(0).s(case_file_path().to_str().unwrap().as_bytes()).i(7).i(0);
        p.i(5).d(1.5).i(2).i(0).d(0.25).d(1.0).i(1).d(0.0);
        p.i(20).i(0).s(case_file_path().to_str().unwrap().as_bytes()).i(7).i(0);
    });
    // Glpsol: 13-character names, a tiny value, a MIP without a basis, and
    // a relative infeasibility of 5e-6 ("Low quality").
    let long = FixedLp {
        names: vec![b"abcdefghijklm", b"x1", b"abcdefghijklm", b"r1"],
        integrality: vec![1, 0],
        row_lower: [-f64::INFINITY, -f64::INFINITY],
        row_upper: [f64::INFINITY, f64::INFINITY],
        ..base.clone()
    };
    for style in [2i64, 3] {
        add("Glpsol report", &long, &move |p| {
            tol_op(p, 1e-7);
            sol_op(p, true, true, &[-5e-6, 1e-10], &[-5e-6, -1.5e-5], &[1e-10, 0.25], &[2e-10, 0.0]);
            p.i(5).d(1.5).i(1).i(1).d(0.25).d(1.0).i(1).d(0.0);
            p.i(20).i(0).s(case_file_path().to_str().unwrap().as_bytes()).i(7).i(style);
            p.i(3).i(1).i(1).vi(&[1i64, 0]).vi(&[0i64, 1]);
            p.i(20).i(0).s(case_file_path().to_str().unwrap().as_bytes()).i(8).i(style);
        });
    }
    // Every presolve rule name, and the other status strings.
    add("status strings", &base, &|p| {
        for v in -2..26 {
            p.i(22).i(6).i(v);
        }
        for v in 0..20 {
            p.i(22).i(5).i(v);
        }
    });
    // Within the tolerance of a lower bound of 2, yet 2 - value rounds to
    // 1.0000000005838672e-7 > 1e-7: the residual is capped at the tolerance.
    let x0 = 2.0 - 1e-7;
    add("residual capped at the tolerance", &FixedLp { col_lower: [2.0, 0.0], col_upper: [4.0, 1.0], ..base.clone() }, &move |p| {
        tol_op(p, 1e-7);
        sol_op(p, true, false, &[x0, 0.5], &[x0 + 1.0, 3.0 * x0], &[], &[]);
        p.i(7).i(1).i(1);
    });
    // (1 + 2^-30)^2 - 1 = 2^-29 + 2^-60 needs the exact product.
    let a = 1.0 + 2f64.powi(-30);
    add("dual objective in double-double", &FixedLp { col_lower: [a, 1.0], col_upper: [4.0, 3.0], ..base.clone() }, &move |p| {
        sol_op(p, true, true, &[a, 1.0], &[a + 2.0, 3.0 * a], &[a, -1.0], &[0.0, 0.0]);
        p.i(10);
    });
    // A valid ranging cleared before it is written.
    add("ranging cleared", &base, &|p| {
        sol_op(p, true, true, &[0.0, 3.0], &[6.0, 0.0], &[1.0, -1.0], &[0.0, 0.0]);
        p.i(3).i(1).i(1).vi(&[0i64, 2]).vi(&[1i64, 1]);
        for clear in [0i64, 1] {
            p.i(29).i(0).s(case_file_path().to_str().unwrap().as_bytes()).d(-3.0).i(1).i(1);
            for k in 0..6 {
                let v = [0.5 + k as f64, 1.5 + k as f64];
                p.vd(&v).vd(&[-v[0], -v[1]]).vi(&[0i64, 1]).vi(&[1i64, 0]);
            }
            p.i(clear);
        }
    });
    let mut t = Tally::default();
    for (case, (what, p)) in programs.iter().enumerate() {
        check(&format!("solution edges ({what})"), case as u64, 12, p, 1, run_solution);
        t.cases += 1;
    }
    // A QP model: equality sees the Hessian.
    let qp = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances/qjh.mps");
    let mut p = Prog::default();
    p.i(1).s(qp.to_str().unwrap().as_bytes());
    p.i(2).i(1).i(0).vd(&[0.5, 1.0, 1.5]).vd(&[0.0; 8]).vd(&[]).vd(&[]);
    p.i(27);
    check("solution edges (QP model equality)", 99, 12, &p, 1, run_solution);
    t.cases += 1;
    remove_case_files();
    report(&t, "solution edges");
}
