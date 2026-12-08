//! Phase 3 equivalence gate (options, logging, status, HighsIO strings)
//! against the reference library itself (libhighs.so).

use highs_oracle::ffi3::oracle_options_dump;
use highs_oracle::ffi3b as o;
use highs_oracle::{same, Gen, Tally, STDOUT_LOCK};
use highs_rust::cxx::printf::Arg;
use highs_rust::io::highs_io::{self as hio, HighsFileType, LogStream};
use highs_rust::lp_data::hconst::{HighsLogType, HighsOptionType};
use highs_rust::lp_data::highs_options::{self as ho, HighsOptions, OPTION_RECORDS, NUM_OPTIONS};
use highs_rust::lp_data::highs_options_table::OptionDef;
use highs_rust::lp_data::highs_status::{self as hs, HighsStatus};
use highs_rust::util::highs_int::HighsInt;
use std::cell::RefCell;
use std::ffi::CString;
use std::rc::Rc;

fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}
fn n(base: u64) -> u64 {
    base * scale()
}
fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}
fn tmp(name: &str) -> String {
    format!("{}/highs-oracle-{}-{}", std::env::temp_dir().display(), std::process::id(), name)
}

#[test]
fn option_table_matches() {
    let p = tmp("options.tsv");
    let k = unsafe { oracle_options_dump(c(&p).as_ptr()) };
    assert_eq!(k as usize, NUM_OPTIONS);
    let text = std::fs::read_to_string(&p).unwrap();
    for (i, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        let r = &OPTION_RECORDS[i];
        assert_eq!(f[2], r.name, "record {i} name");
        assert_eq!(f[3] == "1", r.advanced, "record {i} advanced");
        let desc = f[4].replace("\\t", "\t").replace("\\n", "\n").replace("\\\\", "\\");
        assert_eq!(desc, r.description, "record {i} description");
        match r.def {
            OptionDef::Bool { default } => {
                assert_eq!(f[1], "0");
                assert_eq!(f[5] == "1", default);
            }
            OptionDef::Int { default, lower, upper } => {
                assert_eq!(f[1], "1");
                assert_eq!((f[5].parse::<i64>().unwrap(), f[6].parse::<i64>().unwrap(), f[7].parse::<i64>().unwrap()), (default as i64, lower as i64, upper as i64), "record {i}");
            }
            OptionDef::Double { default, lower, upper } => {
                assert_eq!(f[1], "2");
                let b = |s: &str| u64::from_str_radix(s, 16).unwrap();
                assert_eq!((b(f[5]), b(f[6]), b(f[7])), (default.to_bits(), lower.to_bits(), upper.to_bits()), "record {i}");
            }
            OptionDef::Str { default } => {
                assert_eq!(f[1], "3");
                assert_eq!(f[5], default);
            }
        }
    }
    eprintln!("{NUM_OPTIONS} option records identical (name, type, flags, description, default, bounds)");
}

/// The port's options with a log capture equivalent to the shim's.
fn rust_options(log: &Rc<RefCell<Vec<u8>>>) -> HighsOptions {
    let mut opt = HighsOptions::new();
    opt.output_flag.set(true);
    opt.log_to_console.set(false);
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

fn rust_value(opt: &HighsOptions, index: usize) -> String {
    match OPTION_RECORDS[index].def {
        OptionDef::Bool { .. } => (if opt.s.get_bool(index) { "1" } else { "0" }).to_string(),
        OptionDef::Int { .. } => (opt.s.get_int(index) as i64).to_string(),
        OptionDef::Double { .. } => format!("{:016x}", opt.s.get_double(index).to_bits()),
        OptionDef::Str { .. } => opt.s.get_string(index).clone(),
    }
}

fn cpp_value(h: *mut std::os::raw::c_void, index: usize) -> String {
    let mut buf = vec![0u8; 4096];
    let k = unsafe { o::oracle_opts_get(h, index, buf.as_mut_ptr() as *mut _, buf.len()) };
    String::from_utf8_lossy(&buf[..k]).into_owned()
}

fn cpp_log() -> Vec<u8> {
    let mut buf = vec![0u8; 1 << 20];
    let k = unsafe { o::oracle_log_take(buf.as_mut_ptr() as *mut _, buf.len()) };
    buf.truncate(k);
    buf
}

fn value_text(g: &mut Gen, t: HighsOptionType, name: &str) -> String {
    let pick = |g: &mut Gen, v: &[&str]| v[g.below(v.len() as u64) as usize].to_string();
    let sp = |g: &mut Gen, s: String| if g.coin(20) { format!("  {s} ") } else { s };
    let v = match t {
        HighsOptionType::Bool => pick(g, &["true", "false", "T", "f", "1", "0", "on", "OFF", "True", "yes", "2", ""]),
        HighsOptionType::Int => {
            let base = match g.below(6) {
                0 => g.range_i64(-3, 10).to_string(),
                1 => g.range_i64(-1000, 100_000).to_string(),
                2 => format!("+{}", g.below(100)),
                3 => pick(g, &["1e3", "12a", "007", "99999999999", "-99999999999", "2147483647", "-2147483648", "5-", "3E2"]),
                4 => (g.u64() as i64 >> g.below(60)).to_string(),
                _ => g.range_i64(0, 5).to_string(),
            };
            base
        }
        HighsOptionType::Double => match g.below(6) {
            0 => format!("{:e}", g.f64_wide()),
            1 => pick(g, &["inf", "+inf", "-inf", "INF", "-Inf", "1e400", "-1e400", "1e-400", ".5", "5.", "1.5e", "abc", "-0", "1e+3", "++1", "1.2.3"]),
            2 => (g.range_i64(-10, 100) as f64 * 0.25).to_string(),
            3 => format!("{}", g.f64_wide()),
            4 => format!("1e{}", g.range_i64(-12, 30)),
            _ => g.range_i64(0, 1000).to_string(),
        },
        HighsOptionType::String => {
            let opts: &[&str] = match name {
                "presolve" | "parallel" | "run_crossover" => &["off", "choose", "on", "ON", "Choose", "mip", "maybe"],
                "ranging" => &["off", "on", "choose", "On"],
                "solver" | "mip_lp_solver" | "mip_ipm_solver" => &["choose", "simplex", "ipm", "ipx", "pdlp", "hipdlp", "qpasm", "SIMPLEX", "barrier"],
                "hipo_system" => &["normaleq", "augmented", "choose", "other"],
                "hipo_parallel_type" => &["tree", "node", "both", "choose", "x"],
                "hipo_ordering" => &["amd", "metis", "rcm", "choose", "AMD"],
                "hipo_factor" => &["multifrontal", "uplooking", "choose", "lu"],
                _ => &["", "MyFile.mps", "some_value", "  Mixed Case  ", "x"],
            };
            pick(g, opts)
        }
    };
    sp(g, v)
}

/// Integer text whose leading integer sscanf can read (otherwise the
/// original reads uninitialised locals: out of domain).
fn int_text_defined(s: &str) -> bool {
    let t = s.trim_matches(' ');
    let b = t.as_bytes();
    let k = if !b.is_empty() && (b[0] == b'+' || b[0] == b'-') { 1 } else { 0 };
    b.len() > k && b[k].is_ascii_digit()
}

#[test]
fn option_setting_and_reporting_match() {
    let _lock = STDOUT_LOCK.lock().unwrap();
    let mut g = Gen::new(401);
    let mut t = Tally::default();
    let names: Vec<&str> = OPTION_RECORDS.iter().map(|r| r.name).filter(|&n| n != "log_file").collect();
    for prog in 0..n(60) {
        let h = unsafe { o::oracle_opts_new() };
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut opt = rust_options(&log);
        let _ = cpp_log();
        for step in 0..60 {
            let (name, value): (String, String) = if g.coin(4) {
                (["no_such_option", "Presolve", "model_file"][g.below(3) as usize].to_string(), "on".to_string())
            } else {
                let name = names[g.below(names.len() as u64) as usize];
                let idx = OPTION_RECORDS.iter().position(|r| r.name == name).unwrap();
                let v = value_text(&mut g, ho::option_type(idx), name);
                (name.to_string(), v)
            };
            let idx = OPTION_RECORDS.iter().position(|r| r.name == name).unwrap_or(NUM_OPTIONS);
            if idx < NUM_OPTIONS && ho::option_type(idx) == HighsOptionType::Int && !int_text_defined(&value) {
                continue;
            }
            let typed = g.coin(15) && idx < NUM_OPTIONS;
            let (cs, rs) = if typed {
                let kind = g.below(3) as i32;
                let (iv, dv) = (g.range_i64(-5, 200), g.f64_wide());
                let cs = unsafe { o::oracle_opts_set_typed(h, c(&name).as_ptr(), kind, iv, dv) };
                let lo = opt.log_options.clone();
                let rs = match kind {
                    0 => ho::set_local_option_value_bool(&lo, &name, &mut opt.s, iv != 0),
                    1 => ho::set_local_option_value_int(&lo, &name, &mut opt.s, iv as HighsInt),
                    _ => ho::set_local_option_value_double(&lo, &name, &mut opt.s, dv),
                };
                (cs, rs)
            } else {
                let cs = unsafe { o::oracle_opts_set(h, c(&name).as_ptr(), c(&value).as_ptr()) };
                let report = opt.log_options.clone();
                let mut lo = opt.log_options.clone();
                let rs = ho::set_local_option_value_string(&report, &name, &mut lo, &mut opt.s, &value);
                (cs, rs)
            };
            assert_eq!(cs, rs as i32, "program {prog} step {step}: set {name} = {value:?}");
            for i in 0..NUM_OPTIONS {
                assert_eq!(cpp_value(h, i), rust_value(&opt, i), "program {prog} step {step}: value of {}", OPTION_RECORDS[i].name);
            }
            let cl = cpp_log();
            let rl = std::mem::take(&mut *log.borrow_mut());
            if !(name == "solver" || name.starts_with("mip_") && name.ends_with("solver")) || !value.to_lowercase().contains("hipo") {
                assert_eq!(String::from_utf8_lossy(&cl), String::from_utf8_lossy(&rl), "program {prog} step {step}: log of set {name} = {value:?}");
            }
            t.cases += 1;
        }
        // reports of the final state, all file types, full and deviations only
        for (ft, ftn) in [(0, HighsFileType::Minimal), (1, HighsFileType::Full), (4, HighsFileType::Md)] {
            for dev in [0, 1] {
                let pc = tmp(&format!("opt-c-{ft}-{dev}.txt"));
                let rc = unsafe { o::oracle_opts_write(h, c(&pc).as_ptr(), dev, ft) };
                let buf: Rc<RefCell<Vec<u8>>> = Rc::new(RefCell::new(Vec::new()));
                struct W(Rc<RefCell<Vec<u8>>>);
                impl std::io::Write for W {
                    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                        self.0.borrow_mut().extend_from_slice(b);
                        Ok(b.len())
                    }
                    fn flush(&mut self) -> std::io::Result<()> {
                        Ok(())
                    }
                }
                let ls = LogStream::Writer(Rc::new(RefCell::new(W(buf.clone()))));
                let rr = ho::write_options_to_file(&ls, &opt.log_options, &opt.s, dev != 0, ftn);
                assert_eq!(rc, rr as i32);
                let ctext = std::fs::read(&pc).unwrap();
                assert_eq!(String::from_utf8_lossy(&ctext), String::from_utf8_lossy(&buf.borrow()), "report type {ft} deviations {dev}");
                t.cases += 1;
            }
        }
        // checkOptions, passLocalOptions into a fresh object, reset
        let cc = unsafe { o::oracle_opts_check(h) };
        assert_eq!(cc, ho::check_options(&opt.log_options, &opt.s) as i32);
        let h2 = unsafe { o::oracle_opts_new() };
        let log2 = Rc::new(RefCell::new(Vec::new()));
        let mut opt2 = rust_options(&log2);
        let cp = unsafe { o::oracle_opts_pass(h, h2) };
        let lo2 = opt2.log_options.clone();
        let rp = ho::pass_local_options(&lo2, &opt.s, &mut opt2.s);
        assert_eq!(cp, rp as i32, "passLocalOptions");
        for i in 0..NUM_OPTIONS {
            assert_eq!(cpp_value(h2, i), rust_value(&opt2, i), "after pass: {}", OPTION_RECORDS[i].name);
        }
        unsafe { o::oracle_opts_reset(h) };
        ho::reset_local_options(&mut opt.s);
        for i in 0..NUM_OPTIONS {
            assert_eq!(cpp_value(h, i), rust_value(&opt, i), "after reset: {}", OPTION_RECORDS[i].name);
        }
        let cl = cpp_log();
        let rl = [std::mem::take(&mut *log.borrow_mut()), std::mem::take(&mut *log2.borrow_mut())].concat();
        assert_eq!(String::from_utf8_lossy(&cl), String::from_utf8_lossy(&rl), "check/pass/reset logs");
        unsafe {
            o::oracle_opts_free(h);
            o::oracle_opts_free(h2);
        }
        t.cases += 3;
    }
    t.report("option set/get/check/pass/reset/report");
}

#[test]
fn logging_matches() {
    let _lock = STDOUT_LOCK.lock().unwrap();
    let mut g = Gen::new(402);
    let mut t = Tally::default();
    let strs = ["", "abc", "a_long_identifier_with_underscores", "%d literal", "x\ty", "1234567890123"];
    let h = unsafe { o::oracle_opts_new() };
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut opt = rust_options(&log);
    let _ = cpp_log();
    for _ in 0..n(20_000) {
        if g.coin(10) {
            let lvl = g.below(4) as i64;
            unsafe { o::oracle_opts_set_typed(h, c("log_dev_level").as_ptr(), 1, lvl, 0.0) };
            let lo = opt.log_options.clone();
            ho::set_local_option_value_int(&lo, "log_dev_level", &mut opt.s, lvl as HighsInt);
        }
        if g.coin(5) {
            let f = g.coin(80);
            unsafe { o::oracle_opts_set_typed(h, c("output_flag").as_ptr(), 0, f as i64, 0.0) };
            let lo = opt.log_options.clone();
            ho::set_local_option_value_bool(&lo, "output_flag", &mut opt.s, f);
        }
        let dev = g.coin(50) as i32;
        let ty = if dev != 0 { 1 + g.below(5) as i32 } else { [1, 4, 5][g.below(3) as usize] };
        let fmt = g.below(4) as i32;
        let (i, d) = (g.range_i64(-100_000, 100_000), g.f64_mix());
        let s = if g.coin(5) { "y".repeat(g.below(1500) as usize) } else { strs[g.below(strs.len() as u64) as usize].to_string() };
        unsafe { o::oracle_log_call(h, dev, ty, fmt, i, d, c(&s).as_ptr()) };
        let lt = match ty {
            1 => HighsLogType::Info,
            2 => HighsLogType::Detailed,
            3 => HighsLogType::Verbose,
            4 => HighsLogType::Warning,
            _ => HighsLogType::Error,
        };
        let sb = s.as_bytes();
        let (f, args): (&str, Vec<Arg>) = match fmt {
            0 => ("Value %d and %g with %s\n", vec![Arg::I(i as i32 as i64), Arg::F(d), Arg::S(sb)]),
            1 => ("%s", vec![Arg::S(sb)]),
            2 => ("%-12s|%12.4e|%+.3f|%5d%%\n", vec![Arg::S(sb), Arg::F(d), Arg::F(d), Arg::I(i as i32 as i64)]),
            _ => ("Plain message\n", vec![]),
        };
        if dev != 0 {
            hio::highs_log_dev(&opt.log_options, lt, f, &args);
        } else {
            hio::highs_log_user(&opt.log_options, lt, f, &args);
        }
        let cl = cpp_log();
        let rl = std::mem::take(&mut *log.borrow_mut());
        assert_eq!(cl, rl, "log dev={dev} type={ty} fmt={fmt}");
        t.cases += 1;
    }
    unsafe { o::oracle_opts_free(h) };
    t.report("highsLogUser / highsLogDev (callback text, truncation)");
}

#[test]
fn io_strings_and_status_match() {
    let mut g = Gen::new(403);
    let mut t = Tally::default();
    let mut out = vec![0u8; 256];
    for _ in 0..n(200_000) {
        let (v, tol) = if g.coin(50) {
            let v = g.f64_mix();
            (v, [1e-15, 1e-10, 1e-6, 1e-3, 0.1, 1.0, g.f64_wide().abs()][g.below(7) as usize])
        } else {
            // Full-precision mantissas at every decade near the tolerance,
            // so that every digit count 0..=16 is chosen (mutant P3-M4).
            let m = 1.0 + 9.0 * ((g.u64() >> 11) as f64 / (1u64 << 53) as f64);
            let sign = if g.coin(50) { -1.0 } else { 1.0 };
            let v = sign * m * 10f64.powi(g.range_i64(-20, 20) as i32);
            (v, 10f64.powi(-(g.below(17) as i32)))
        };
        let k = unsafe { o::oracle_double_to_string(v, tol, out.as_mut_ptr() as *mut _) };
        assert_eq!(String::from_utf8_lossy(&out[..k]), hio::highs_double_to_string(v, tol), "highsDoubleToString({v:e}, {tol:e})");
        let k = unsafe { o::oracle_gap_to_string(v, out.as_mut_ptr() as *mut _) };
        assert_eq!(String::from_utf8_lossy(&out[..k]), hio::highs_gap_to_string(v), "highsGapToString({v:e})");
        let op = g.below(11) as i32;
        let i = g.range_i64(-5, 5);
        let d = if g.coin(50) { g.f64_wide().clamp(-1e9, 1e9) } else { g.range_i64(-3, 3) as f64 * 0.7 };
        let s = ["", "a_b_c", "file.mps", "dir.v2/file", "x.", ".hidden", "no_ext"][g.below(7) as usize];
        let i = if op == 9 { g.range_i64(-1, 1) } else if op == 10 { g.range_i64(0, 8) } else if op == 0 { g.range_i64(-6, 6) } else { i };
        let k = unsafe { o::oracle_io_strings(op, i, d, c(s).as_ptr(), out.as_mut_ptr() as *mut _, out.len()) };
        let st = |x: i64| match x {
            -1 => HighsStatus::Error,
            0 => HighsStatus::Ok,
            _ => HighsStatus::Warning,
        };
        let r: String = match op {
            0 => hio::highs_bool_to_string(i & 1 != 0, (i >> 1) as HighsInt).to_string(),
            1 => hio::highs_int_to_plural(i as HighsInt, false).to_string(),
            2 => hio::highs_int_to_plural(i as HighsInt, true).to_string(),
            3 => hio::highs_int_to_be(i as HighsInt).to_string(),
            4 => hio::highs_time_to_string(d),
            5 => hio::highs_time_second_to_string(d),
            6 => String::from_utf8(hio::highs_insert_md_escapes(s.as_bytes())).unwrap(),
            7 => String::from_utf8(hio::highs_insert_md_id(s.as_bytes())).unwrap(),
            8 => hio::get_filename_ext(s),
            9 => hs::highs_status_to_string(st(i)).to_string(),
            _ => (hs::worse_status(st(i % 3 - 1), st(i / 3 % 3 - 1)) as i32).to_string(),
        };
        assert_eq!(String::from_utf8_lossy(&out[..k]), r, "io string op {op} i {i} d {d:e} s {s:?}");
        let _ = same(0.0, 0.0);
        t.cases += 3;
    }
    t.report("highsDoubleToString, highsGapToString, string helpers, status");
}
