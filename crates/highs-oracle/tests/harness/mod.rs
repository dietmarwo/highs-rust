//! The comparison harness of the Phase 7 gates (taken from Phase 6's):
//! programs run in the shim and in the port, with dumps, logs and standard
//! output compared, NaNs as a class (H17).

#![allow(dead_code)]

use highs_oracle::dump::{first_diff, Dump};
use highs_oracle::ffi5::{Prog, Reader};
use highs_oracle::{Tally, NAN_PAYLOAD_DIFFS};
use highs_rust::cxx::printf::capture_printf;
use highs_rust::lp_data::hconst::HighsLogType;
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::util::highs_int::HighsInt;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

/// A shim entry point: (program, ops, log-dev level) to (dump, log, stdout).
pub type Runner = fn(i32, &Prog, i32) -> (Vec<u8>, Vec<u8>, Vec<u8>);

pub fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

pub fn n(base: u64) -> u64 {
    base * scale()
}

/// The shim redirects the process's standard output, so calls must not
/// overlap.
pub static SHIM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// ---------------------------------------------------------------------
// Comparison (as in Phase 5)

/// NaN is compared as a class (H17): 16-digit hex tokens of NaNs and
/// printed NaNs (`nan`, `-nan`, with their padding) become "nan", and the
/// lengths of dumped strings are dropped. `reportLu` prints vector
/// capacities, which are libstdc++'s (H39): they are masked.
pub fn nan_class(d: &[u8]) -> Vec<u8> {
    string_lengths_dropped(&printed_nan_class(&hex_nan_class(d)))
}

/// `debugCheckData` prints matrix addresses after "pointer error: ".
pub fn pointers_masked(d: &[u8]) -> Vec<u8> {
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

pub fn capacity_masked(d: &[u8]) -> Vec<u8> {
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

pub fn string_lengths_dropped(d: &[u8]) -> Vec<u8> {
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

pub fn printed_nan_class(d: &[u8]) -> Vec<u8> {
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

pub fn hex_nan_class(d: &[u8]) -> Vec<u8> {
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

pub fn compare(what: &str, case: u64, cpp: &(Vec<u8>, Vec<u8>, Vec<u8>), rust: &(Vec<u8>, Vec<u8>, Vec<u8>)) {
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
pub fn check(run: Runner, what: &str, case: u64, prog: i32, p: &Prog, rust: impl FnOnce(&Prog) -> Dump) {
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
pub fn rust_options(log: &Rc<RefCell<Vec<u8>>>, log_dev_level: HighsInt) -> HighsOptions {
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
pub fn check_opt(run: Runner, what: &str, case: u64, prog: i32, p: &Prog, dev: i32, rust: impl FnOnce(&Prog, &HighsOptions) -> Dump) {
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
    if let Ok(path) = std::env::var("HIGHS_ORACLE_LOG_TO") {
        // For looking at what the programs report (which branches ran).
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        f.write_all(&r.1).unwrap();
        f.write_all(&r.2).unwrap();
    }
    compare(what, case, &cpp, &r);
    VOLUME.with(|v| {
        let mut v = v.borrow_mut();
        v.0 += r.0.len() as u64;
        v.1 += r.1.len() as u64;
        v.2 += r.2.len() as u64;
    });
}

pub fn report(t: &Tally, what: &str) {
    t.report(what);
    VOLUME.with(|v| {
        let v = v.borrow();
        eprintln!("    compared: {} KiB of dumps, {} KiB of log, {} KiB of standard output", v.0 >> 10, v.1 >> 10, v.2 >> 10);
    });
}

pub fn hint(r: &mut Reader) -> HighsInt {
    r.i() as HighsInt
}

// ---------------------------------------------------------------------
// Time masks (moved from phase8_mods/highs_run.rs, stage 8f)

thread_local! {
    /// Fields masked and clock-decided lines removed on the reference's
    /// side, by pattern.
    pub static MASKED: RefCell<BTreeMap<&'static str, u64>> = const { RefCell::new(BTreeMap::new()) };
    pub static COUNTING: Cell<bool> = const { Cell::new(false) };
}

pub fn count(what: &'static str) {
    if COUNTING.with(|c| c.get()) {
        MASKED.with(|m| *m.borrow_mut().entry(what).or_insert(0) += 1);
    }
}

/// The log lines (by their fixed text) whose next number is a wall-clock
/// time: `reportSolvedLpQpStats` and `lpReportTimes`.
pub const TIME_FIELDS: [(&[u8], &str); 5] = [
    (b"HiGHS run time      : ", "HiGHS run time      : %13.2f"),
    (b"Time           : ", "Time           : %8.2f"),
    (b"Time Pre       : ", "Time Pre       : %8.2f"),
    (b"Time PreLP     : ", "Time PreLP     : %8.2f"),
    (b"Time OriginalLP: ", "Time OriginalLP: %8.2f"),
];

/// The `lpReportTimes` pieces with a time and a percentage of times.
pub const TIME_PCT_FIELDS: [(&[u8], &str); 4] = [
    (b"    : Presolve ", "    : Presolve %8.2f (%3d%%)"),
    (b"    : Solve presolved LP ", "    : Solve presolved LP %8.2f (%3d%%)"),
    (b"    : Postsolve ", "    : Postsolve %8.2f (%3d%%)"),
    (b"    : Solve original LP ", "    : Solve original LP %8.2f (%3d%%)"),
];

/// The run data records with times, as `writeRunData` prints them.
pub const RUN_DATA_TIME_FIELDS: [(&[u8], &str); 3] = [
    (b"presolve_time", "presolve_time = %g (run data file)"),
    (b"solve_time", "solve_time = %g (run data file)"),
    (b"postsolve_time", "postsolve_time = %g (run data file)"),
];

/// Masks a number starting at `i` with the spaces that pad it to its
/// field width: returns the new index.
pub fn mask_number(d: &[u8], mut i: usize, out: &mut Vec<u8>) -> usize {
    while i < d.len() && d[i] == b' ' {
        i += 1;
    }
    let start = i;
    while i < d.len() && (d[i].is_ascii_digit() || matches!(d[i], b'.' | b'-' | b'+' | b'e' | b'E')) {
        i += 1;
    }
    if i > start {
        out.push(b'#');
    }
    i
}

pub fn at_line_start(d: &[u8], i: usize) -> bool {
    i == 0 || d[i - 1] == b'\n' || d[i - 1] == b'|' || d[i - 1] == 0x1f
}

/// Masks the wall-clock times of a log text or a written file.
pub fn mask_text(d: &[u8]) -> Vec<u8> {
    // The clock-decided line: removed with its callback prefix
    let strange = b"Strange: Solve time = ";
    let mut d = d.to_vec();
    while let Some(k) = d.windows(strange.len()).position(|w| w == strange) {
        let mut start = k;
        while start > 0 && d[start - 1] != b'\n' && d[start - 1] != 0x1f {
            start -= 1;
        }
        let mut end = k;
        while end < d.len() && d[end] != b'\n' {
            end += 1;
        }
        if end < d.len() {
            end += 1;
        }
        if end < d.len() && d[end] == 0x1f && (start == 0 || d[start - 1] == 0x1f) {
            end += 1;
        }
        d.drain(start..end);
        count("Strange: Solve time = %g; ... (line removed: printed or not by the clock)");
    }
    let mut out = Vec::with_capacity(d.len());
    let mut i = 0;
    'outer: while i < d.len() {
        for (anchor, what) in TIME_FIELDS.iter() {
            if d[i..].starts_with(anchor) {
                out.extend_from_slice(anchor);
                i = mask_number(&d, i + anchor.len(), &mut out);
                count(what);
                continue 'outer;
            }
        }
        for (anchor, what) in TIME_PCT_FIELDS.iter() {
            if d[i..].starts_with(anchor) {
                out.extend_from_slice(anchor);
                i = mask_number(&d, i + anchor.len(), &mut out);
                if d[i..].starts_with(b" (") {
                    out.extend_from_slice(b" (");
                    i = mask_number(&d, i + 2, &mut out);
                }
                count(what);
                continue 'outer;
            }
        }
        // Presolve's dependent equations line (log_dev_level > 0):
        // " in %.2fs with bounds in (%.2f, %.2f)s", all from the clock
        if d[i..].starts_with(b" in ") {
            let mut number = Vec::new();
            let j = mask_number(&d, i + 4, &mut number);
            let bounds = b"s with bounds in (";
            if !number.is_empty() && d[j..].starts_with(bounds) {
                let mut masked = b" in #".to_vec();
                masked.extend_from_slice(bounds);
                let k = mask_number(&d, j + bounds.len(), &mut masked);
                if d[k..].starts_with(b", ") {
                    masked.extend_from_slice(b", ");
                    let k = mask_number(&d, k + 2, &mut masked);
                    if d[k..].starts_with(b")s") {
                        out.extend_from_slice(&masked);
                        i = k;
                        count("Dependent equations search \" in %.2fs with bounds in (%.2f, %.2f)s\"");
                        continue 'outer;
                    }
                }
            }
        }
        if at_line_start(&d, i) {
            for (name, what) in RUN_DATA_TIME_FIELDS.iter() {
                if d[i..].starts_with(name) {
                    let mut j = i + name.len();
                    while j < d.len() && d[j] == b' ' {
                        j += 1;
                    }
                    if d[j..].starts_with(b"= ") {
                        out.extend_from_slice(&d[i..j + 2]);
                        i = mask_number(&d, j + 2, &mut out);
                        count(what);
                        continue 'outer;
                    }
                }
            }
        }
        // The simplex user log line (timeless_log off): " %.1fs" at the end
        if d[i] == b'\n' {
            let line_start = out.iter().rposition(|&c| c == b'\n' || c == 0x1f).map(|p| p + 1).unwrap_or(0);
            let line = &out[line_start..];
            let is_report = (line.windows(5).any(|w| w == b" Pr: ") || line.windows(6).any(|w| w == b" Ph1: "))
                && line.ends_with(b"s");
            // Stage 8e: an IIS iteration line ("%11d%21d%24s" with the run
            // time "%.2fs" last), possibly behind a callback prefix
            let iis_keep: Option<usize> = if is_report {
                None
            } else {
                let body_start = line.iter().rposition(|&c| c == b'|').map(|p| p + 1).unwrap_or(0);
                let body = &line[body_start..];
                let tokens: Vec<&[u8]> = body.split(|&c| c == b' ').filter(|t| !t.is_empty()).collect();
                let digits = |t: &[u8]| !t.is_empty() && t.iter().all(|c| c.is_ascii_digit());
                let is_iis = body.len() >= 56
                    && body[0] == b' '
                    && tokens.len() == 3
                    && digits(tokens[0])
                    && digits(tokens[1])
                    && tokens[2].ends_with(b"s")
                    && tokens[2].len() >= 5
                    && tokens[2][tokens[2].len() - 4] == b'.'
                    && digits(&tokens[2][..tokens[2].len() - 4])
                    && digits(&tokens[2][tokens[2].len() - 3..tokens[2].len() - 1]);
                is_iis.then(|| line_start + body_start + body.len() - tokens[2].len())
            };
            // Presolve's report "%d rows, %d cols, %d nonzeros %ds"
            // (timeless_log off): whole seconds of the run clock
            let presolve_report = {
                let body_start = line.iter().rposition(|&c| c == b'|').map(|p| p + 1).unwrap_or(0);
                let tokens: Vec<&[u8]> =
                    line[body_start..].split(|&c| c == b' ').filter(|t| !t.is_empty()).collect();
                let digits = |t: &[u8]| !t.is_empty() && t.iter().all(|c| c.is_ascii_digit());
                tokens.len() == 7
                    && digits(tokens[0])
                    && tokens[1] == b"rows,"
                    && digits(tokens[2])
                    && tokens[3] == b"cols,"
                    && digits(tokens[4])
                    && tokens[5] == b"nonzeros"
                    && tokens[6].len() >= 2
                    && tokens[6].ends_with(b"s")
                    && digits(&tokens[6][..tokens[6].len() - 1])
                    && line.ends_with(tokens[6])
            };
            if presolve_report {
                let sp = line.iter().rposition(|&c| c == b' ').unwrap();
                out.truncate(line_start + sp + 1);
                out.extend_from_slice(b"#s");
                count("presolve report run time \"%ds\"");
            } else if is_report {
                if let Some(sp) = line.iter().rposition(|&c| c == b' ') {
                    let tail = &line[sp + 1..line.len() - 1];
                    let ok = tail.split(|&c| c == b'.').count() == 2 && tail.iter().all(|&c| c.is_ascii_digit() || c == b'.');
                    if ok && !tail.is_empty() {
                        out.truncate(line_start + sp + 1);
                        out.extend_from_slice(b"#s");
                        count("simplex user log run time \" %.1fs\"");
                    }
                }
            } else if let Some(keep) = iis_keep {
                out.truncate(keep);
                out.extend_from_slice(b"#s");
                count("IIS iteration line run time \"%.2fs\"");
            }
        }
        out.push(d[i]);
        i += 1;
    }
    out
}

pub fn report_masks() {
    MASKED.with(|m| {
        let m = m.borrow();
        let total: u64 = m.values().sum();
        if total > 0 {
            let list: Vec<String> = m.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            eprintln!("    wall-clock fields masked (reference side): {total} ({})", list.join("; "));
        }
    });
}

// ---------------------------------------------------------------------

pub mod hekk_dump;
pub mod nla_dump;
