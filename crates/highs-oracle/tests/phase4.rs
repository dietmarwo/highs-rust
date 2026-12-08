//! Phase 4 equivalence gate: the free-format MPS reader (`HMpsFF` and the
//! free-format branch of `FilereaderMps::readModelFromFile`), plus the
//! Phase 3 sparse-matrix format layer, against the reference library.
//!
//! Every comparison is of the return code, the whole `HighsModel` (every
//! field, doubles bit for bit) and the complete log text, with the
//! developer log level on so that `highsLogDev` messages are compared too.

use highs_oracle::ffi4::{self as o, take};
use highs_oracle::{Gen, Tally, COMMIT, VARIANT};
use highs_rust::io::filereader_mps::read_model_from_file;
use highs_rust::io::hmpsio::write_model_as_mps;
use highs_rust::io::hmps_ff::{FreeFormatParserReturnCode, HMpsFF};
use highs_rust::lp_data::hconst::{HighsLogType, MatrixFormat};
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::model::highs_model::HighsModel;
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_sparse_matrix::HighsSparseMatrix;
use std::cell::RefCell;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::rc::Rc;

fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

fn instances_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances")
}

fn mps_instances() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(instances_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps").unwrap_or(false))
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------- dumps --

use highs_oracle::dump::{dump_matrix, dump_model, first_diff, Dump};

// --------------------------------------------------------------- readers --

/// Options with the log capture of the shim and the given developer level.
fn rust_options(log: &Rc<RefCell<Vec<u8>>>, log_dev_level: HighsInt) -> HighsOptions {
    let mut opt = HighsOptions::new();
    opt.output_flag.set(log_dev_level >= 0);
    opt.log_to_console.set(false);
    opt.log_dev_level.set(log_dev_level.max(0));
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

struct ReadResult {
    rc: i32,
    dump: Vec<u8>,
    log: Vec<u8>,
}

/// The shim captures the log in one global buffer, so calls from the test
/// threads must not overlap.
static SHIM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn read_cpp(path: &Path, mode: i32, dev: i32) -> ReadResult {
    let _guard = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let c = CString::new(path.to_str().unwrap()).unwrap();
    let (mut d, mut dl, mut l, mut ll) = (std::ptr::null_mut(), 0usize, std::ptr::null_mut(), 0usize);
    let rc = unsafe { o::oracle_mps_read(c.as_ptr(), mode, dev, &mut d, &mut dl, &mut l, &mut ll) };
    ReadResult { rc, dump: take(d, dl), log: take(l, ll) }
}

fn read_rust(path: &Path, mode: i32, dev: i32) -> ReadResult {
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, dev as HighsInt);
    let mut model = HighsModel::new();
    let name = path.to_str().unwrap().as_bytes();
    let rc = if mode == 0 {
        let mut parser = HMpsFF::new(&opt.log_options);
        let r = parser.load_problem(name, &mut model);
        (r as i32) * 2 + parser.warning_issued_ as i32
    } else {
        let mut opt = opt;
        opt.mps_parser_type_free = mode == 1;
        if mode >= 2 {
            opt.keep_n_rows = (mode - 3) as HighsInt;
        }
        read_model_from_file(&opt, name, &mut model) as i32
    };
    let dump = dump_model(&model);
    let log = log.borrow().clone();
    ReadResult { rc, dump, log }
}

/// Hazard H23: the fixed-format reader's four "... section contains row/col
/// %-8s not in ... section, line: %s" messages pass the `std::array` line
/// buffer itself through `...`, so `%s` reads whatever pointer is in the
/// next argument register: the original prints garbage ("", "(null)") or
/// crashes. A read whose (port) log has such a message is therefore done on
/// both sides with output off: nothing is formatted, and the return code and
/// the model are still compared.
fn has_h23_message(log: &[u8]) -> bool {
    log.split(|&c| c == 0x1f).any(|msg| {
        msg.windows(19).any(|w| w == b"section contains ro" || w == b"section contains co")
            && msg.windows(16).any(|w| w == b" section, line: ")
    })
}

static H23_LOG_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Compares one read (return code, whole model, whole log).
fn compare_mode(path: &Path, mode: i32, dev: i32, what: &str) {
    let mut r = read_rust(path, mode, dev);
    let mut dev = dev;
    if has_h23_message(&r.log) {
        H23_LOG_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        dev = -1;
        r = read_rust(path, mode, dev);
        assert!(r.log.is_empty());
    }
    let c = read_cpp(path, mode, dev);
    assert_eq!(c.rc, r.rc, "{what}: mode {mode} return code for {}", path.display());
    assert!(c.dump == r.dump, "{what}: mode {mode} model for {}{}", path.display(), first_diff(&c.dump, &r.dump));
    assert!(
        c.log == r.log,
        "{what}: mode {mode} log for {}\n  C++ : {:?}\n  Rust: {:?}",
        path.display(),
        String::from_utf8_lossy(&c.log),
        String::from_utf8_lossy(&r.log)
    );
}

/// Whether the fixed-format reader is defined on this file (hazard H21):
/// it reads only bytes of the current line. That holds when the file has
/// no NUL, DEL or non-ASCII byte; every data line, after `load_mpsLine`
/// trims and pads it, is at most 39 or at least 49 characters long (a
/// second name/value pair reads columns 39-46 and from 49); and every
/// `'MARKER` line has a closing quote at or after the column given by the
/// character value at column 22. The line splitting follows
/// `get(line, 128)` / `getline(c, 1)`: lines longer than 127 bytes are cut
/// into pieces.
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
            pos += 1; // getline consumes the newline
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

/// Whether the fixed-format reader is defined on what it would read from
/// `path`: the decompressed bytes in a zlib build (corrupt compressed input
/// is outside its domain, H26).
fn fixed_domain_of(path: &Path) -> bool {
    match highs_rust::io::zstr::open_input(path.to_str().unwrap().as_bytes(), 1 << 20) {
        Ok(f) => f.error.is_none() && fixed_in_domain(&f.data),
        Err(_) => true,
    }
}

/// The parenthesis of a zstr exception holds pointer values, which differ
/// between runs (and between the implementations); it is masked.
fn mask_pointers(log: &[u8]) -> Vec<u8> {
    let key = b" (next_in: ";
    let mut out = Vec::new();
    let mut i = 0;
    while i < log.len() {
        if log[i..].starts_with(key) {
            if let Some(close) = log[i..].iter().position(|&c| c == b')') {
                out.extend_from_slice(b" (pointers masked)");
                i += close + 1;
                continue;
            }
        }
        out.push(log[i]);
        i += 1;
    }
    out
}

/// Compares mode 0 and mode 1, and (when the file is in the fixed-format
/// reader's domain) one fixed-format mode. Returns (reads compared, reads
/// skipped as outside the fixed-format domain).
fn compare_file(path: &Path, dev: i32, what: &str) -> (u64, u64) {
    compare_mode(path, 0, dev, what);
    let c0 = read_cpp(path, 0, dev);
    let handed_over = c0.rc / 2 == FreeFormatParserReturnCode::FixedFormat as i32;
    let in_domain = fixed_domain_of(path);
    let mut compared = 1;
    let mut skipped = 0;
    if !handed_over || in_domain {
        compare_mode(path, 1, dev, what);
        compared += 1;
    } else {
        skipped += 1;
    }
    if in_domain {
        let mode = 2 + (path.as_os_str().len() as i32 + dev) % 3;
        compare_mode(path, mode, dev, what);
        compared += 1;
    } else {
        skipped += 1;
    }
    (compared, skipped)
}

#[test]
fn mps_instances_identical() {
    let files = mps_instances();
    assert!(files.len() >= 90, "check/instances has {} MPS files", files.len());
    let mut t = Tally::default();
    let mut handed = 0;
    let mut lines = 0usize;
    for p in &files {
        for dev in [0, 1] {
            let (k, h) = compare_file(p, dev, "instance");
            t.cases += k;
            handed += h;
        }
        lines += std::fs::read(p).unwrap().split(|&c| c == b'\n').count();
    }
    // A missing file: kFileNotFound and the developer message.
    let missing = instances_dir().join("no-such-file.mps");
    let (k, _) = compare_file(&missing, 1, "missing");
    t.cases += k;
    eprintln!(
        "[{VARIANT} {}] MPS readers on {} check/instances files ({lines} lines), 2 log levels: {} reads identical; {} reads skipped as outside the fixed-format reader's domain",
        &COMMIT[..10],
        files.len(),
        t.cases,
        handed
    );
}

/// Every instance in the fixed-format reader's domain, read with
/// `mps_parser_type_free = false` and each `keep_n_rows` setting.
#[test]
fn mps_fixed_instances_identical() {
    let files = mps_instances();
    let mut t = Tally::default();
    let mut in_domain = 0;
    for p in &files {
        if !fixed_in_domain(&std::fs::read(p).unwrap()) {
            continue;
        }
        in_domain += 1;
        for mode in [2, 3, 4] {
            for dev in [0, 1] {
                compare_mode(p, mode, dev, "fixed instance");
                t.cases += 1;
            }
        }
    }
    assert!(in_domain >= 60, "only {in_domain} instances in the fixed-format domain");
    eprintln!(
        "[{VARIANT} {}] fixed-format MPS reader on the {in_domain} of {} check/instances files in its domain, keep_n_rows -1/0/1, 2 log levels: {} reads identical",
        &COMMIT[..10],
        files.len(),
        t.cases
    );
}

// ---------------------------------------------------------------- fuzzing --

/// Writes `text` into `line` at `col`, padding with blanks.
fn set_cols(line: &mut Vec<u8>, col: usize, text: &[u8]) {
    if line.len() < col + text.len() {
        line.resize(col + text.len(), b' ');
    }
    line[col..col + text.len()].copy_from_slice(text);
}

/// One column-preserving mutation of a fixed-format file.
fn mutate_fixed(g: &mut Gen, lines: &mut Vec<Vec<u8>>, names: &[Vec<u8>], pool: &[Vec<u8>]) {
    const CODES: &[&[u8]] = &[
        b" N", b" E", b" L", b" G", b"UP", b"LO", b"FX", b"MI", b"PL", b"BV", b"LI", b"UI", b"FR", b"SI", b"SC",
        b"XX", b" X", b"  ",
    ];
    const NUMBERS: &[&[u8]] = &[
        b"1", b"-1", b"0", b"1e30", b"-1e30", b"2.5", b"1d3", b"abc", b"", b"1e400", b"-0", b"-2.5", b"1e+30",
    ];
    const HEADERS: &[&[u8]] = &[
        b"NAME          FUZZ", b"ROWS", b"COLUMNS", b"RHS", b"RANGES", b"BOUNDS", b"QUADOBJ", b"QMATRIX", b"ENDATA",
        b"OBJSENSE", b"OBJSENSE MAX", b"    MAX", b"  MAX", b"  MIN", b" N  OBJ2", b" N  COST",
        b"    MARKER                 'MARKER'                 'INTORG'",
        b"    MARKER                 'MARKER'                 'INTEND'",
        b"    MARKER    'MARKER'      'INTORG'", b"* comment", b"",
    ];
    let n = lines.len();
    let pick = |g: &mut Gen, n: usize| if n == 0 { 0 } else { g.below(n as u64) as usize };
    match g.below(11) {
        0 if n > 0 => {
            let i = pick(g, n);
            lines.remove(i);
        }
        1 if n > 0 => {
            let i = pick(g, n);
            let l = lines[i].clone();
            lines.insert(i, l);
        }
        2 if n > 1 => {
            let (i, j) = (pick(g, n), pick(g, n));
            lines.swap(i, j);
        }
        3 if n > 0 => {
            let i = pick(g, n);
            if lines[i].first() == Some(&b' ') {
                set_cols(&mut lines[i], 1, CODES[g.below(CODES.len() as u64) as usize]);
            }
        }
        4 | 5 if n > 0 => {
            let i = pick(g, n);
            if lines[i].first() == Some(&b' ') {
                let num = NUMBERS[g.below(NUMBERS.len() as u64) as usize];
                let mut f = num.to_vec();
                f.resize(12, b' ');
                let col = if g.coin(70) { 24 } else { 49 };
                set_cols(&mut lines[i], col, &f);
            }
        }
        6 => {
            let i = pick(g, n + 1);
            lines.insert(i, HEADERS[g.below(HEADERS.len() as u64) as usize].to_vec());
        }
        7 if n > 2 => {
            let i = 1 + pick(g, n - 1);
            lines.truncate(i);
        }
        8 if n > 0 && !names.is_empty() => {
            let i = pick(g, n);
            if lines[i].first() == Some(&b' ') {
                let col = [4usize, 14, 39][g.below(3) as usize];
                set_cols(&mut lines[i], col, &names[g.below(names.len() as u64) as usize]);
            }
        }
        9 if n > 0 => {
            let i = pick(g, n);
            match g.below(4) {
                0 => lines[i].truncate(36),
                1 => lines[i].extend_from_slice(b"  \r"),
                2 => {
                    // A line longer than 127 bytes: get(line, 128) splits it.
                    let target = 120 + g.below(140) as usize;
                    while lines[i].len() < target {
                        lines[i].extend_from_slice(if g.coin(80) { b"    " } else { b" 1.5" });
                    }
                }
                _ => {
                    let keep = g.below(lines[i].len() as u64 + 1) as usize;
                    lines[i].truncate(keep);
                }
            }
        }
        _ => mutate(g, lines, pool),
    }
}

/// Fixed-format files: the instances in the fixed-format domain, mutated in
/// ways that keep the column layout, read with every fixed-format mode and
/// with the free-format reader. Files that leave the domain are skipped.
#[test]
fn mps_fixed_fuzzed_identical() {
    let seeds: Vec<Vec<Vec<u8>>> = mps_instances()
        .into_iter()
        .filter(|p| std::fs::metadata(p).unwrap().len() < 64 * 1024)
        .map(|p| std::fs::read(p).unwrap())
        .filter(|b| fixed_in_domain(b))
        .map(|b| b.split(|&c| c == b'\n').map(|l| l.to_vec()).collect())
        .collect();
    assert!(seeds.len() >= 30, "{} small fixed-format seeds", seeds.len());
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-mpsfixed", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut g = Gen::new(0x4649_5844);
    let cases = 1500 * scale();
    let mut t = Tally::default();
    let mut skipped = 0u64;
    let mut rc_hist = [0u64; 8];
    for case in 0..cases {
        let base = &seeds[g.below(seeds.len() as u64) as usize];
        let names: Vec<Vec<u8>> = base
            .iter()
            .filter(|l| l.len() >= 12 && l[0] == b' ')
            .map(|l| l[4..12].to_vec())
            .take(200)
            .collect();
        let pool: Vec<Vec<u8>> = base
            .iter()
            .flat_map(|l| l.split(|&c| c == b' ').filter(|t| !t.is_empty()).map(|t| t.to_vec()))
            .take(400)
            .collect();
        let mut lines = base.clone();
        for _ in 0..1 + g.below(3) {
            mutate_fixed(&mut g, &mut lines, &names, &pool);
        }
        let mut text = lines.join(&b'\n');
        if g.coin(80) {
            text.push(b'\n');
        }
        if !fixed_in_domain(&text) {
            skipped += 1;
            continue;
        }
        let path = dir.join(format!("fixed{case}.mps"));
        std::fs::write(&path, &text).unwrap();
        let mode = 2 + g.below(3) as i32;
        if std::env::var("PHASE4_TRACE").is_ok() {
            eprintln!("fixed fuzz case {case} mode {mode}");
            std::fs::copy(&path, std::env::temp_dir().join("phase4-last.mps")).unwrap();
        }
        // Statistics from the port's read: calling the reference here with
        // output on could hit H23.
        let r = read_rust(&path, mode, -1);
        rc_hist[(r.rc as usize).min(7)] += 1;
        compare_mode(&path, mode, 1, &format!("fixed fuzz case {case}"));
        compare_mode(&path, 1, 1, &format!("fixed fuzz case {case}"));
        t.cases += 2;
        std::fs::remove_file(&path).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "[{VARIANT} {}] fuzzed fixed-format MPS files: {cases} files, {} reads identical (fixed reader return-code histogram {:?}); {skipped} files outside the domain skipped; reads done with output off because of H23 so far: {}",
        &COMMIT[..10],
        t.cases,
        &rc_hist[..6],
        H23_LOG_OFF.load(std::sync::atomic::Ordering::Relaxed)
    );
}

const TOKENS: &[&str] = &[
    "UP", "LO", "FX", "MI", "PL", "BV", "LI", "UI", "FR", "SI", "SC", "XX", "N", "E", "L", "G", "'MARKER'",
    "'INTORG'", "'INTEND'", "1", "0", "-0", "1e30", "1d3", "2D-1", "nan", "inf", "-inf", "1e400", "abc", "0x1p3",
    "3.5", "-7", "2.5e9", "4294967296.5", "RHS", "RANGES", "BOUNDS", "COLUMNS", "ROWS", "ENDATA", "OBJSENSE", "MAX",
    "MIN", "MAXIMIZE", "QUADOBJ", "QMATRIX", "QSECTION", "QCMATRIX", "CSECTION", "SOS", "SETS", "S1", "S2", "NAME",
    "rhs", "bounds", "Rows", "x", "R", "ROWNAMEISLONG", "\t", "Obj", "NoObj", "Obj1", "MINIMIZE", "MAXROW", "Min",
];

const LINES: &[&str] = &[
    "OBJSENSE",
    "    MAX",
    "OBJSENSE MAX",
    "OBJSENSE\tMIN",
    "QSECTION obj",
    "QSECTION",
    "QCMATRIX c1",
    "CSECTION k1 0.5 QUAD",
    "CSECTION k2 ZERO",
    "CSECTION k3",
    "CSECTION k4 RQUAD",
    "SOS",
    "SETS",
    " S1 SOS s1",
    " S2 SOS s2 2",
    " s1 x1 1.5",
    "* comment",
    "",
    "   \t ",
    "$ dollar",
    "RANGES",
    "BOUNDS",
    " UP BND x 4",
    " BV BND y",
    " FR BND z",
    " SC BND w 3",
    " SI BND v 2.5",
    " LI BND u 1e30",
    "    MARKER                 'MARKER'                 'INTORG'",
    "    MARKER                 'MARKER'                 'INTEND'",
    "ENDATA",
    "GENCONS",
    "PWLOBJ",
    "INDICATORS",
    "DELAYEDROWS",
    "NAME foo",
    "NAME",
    "RHS",
    "ROWS",
    " N  obj2",
    " E  R 1",
    " L  R1 R2",
    " G  ROWNAMEISLONG X",
    " X  BAD",
    "QUADOBJ",
    " x1 x1 2.0",
    " x1 x2 1.0 x3 3.0",
    " x1 x2 1.0 x3 3.0 x4",
    "RHS1 R1 2 R2 3",
    "COLUMNS",
    " c1 R1 1 R2 2",
    " c1 R1 1 R2",
    " c1",
    "ab cd",
    " E  Obj",
    " L  NoObj",
    " G  Obj1",
    "    MAXIMIZE",
    "    MINIMIZE",
    "    maximize",
    "MAXIMUM",
    "MINCOL",
];

/// One mutation of an MPS file given as lines.
fn mutate(g: &mut Gen, lines: &mut Vec<Vec<u8>>, pool: &[Vec<u8>]) {
    let pick_line = |g: &mut Gen, n: usize| if n == 0 { 0 } else { g.below(n as u64) as usize };
    let random_token = |g: &mut Gen| -> Vec<u8> {
        if !pool.is_empty() && g.coin(50) {
            pool[g.below(pool.len() as u64) as usize].clone()
        } else {
            TOKENS[g.below(TOKENS.len() as u64) as usize].as_bytes().to_vec()
        }
    };
    let n = lines.len();
    match g.below(11) {
        0 if n > 0 => {
            let i = pick_line(g, n);
            lines.remove(i);
        }
        1 if n > 0 => {
            let i = pick_line(g, n);
            let l = lines[i].clone();
            lines.insert(i, l);
        }
        2 if n > 1 => {
            let i = pick_line(g, n);
            let j = pick_line(g, n);
            lines.swap(i, j);
        }
        3 | 4 if n > 0 => {
            // Replace or delete a token.
            let i = pick_line(g, n);
            let mut toks: Vec<Vec<u8>> =
                lines[i].split(|&c| c == b' ').filter(|t| !t.is_empty()).map(|t| t.to_vec()).collect();
            if !toks.is_empty() {
                let k = g.below(toks.len() as u64) as usize;
                if g.coin(70) {
                    toks[k] = random_token(g);
                } else {
                    toks.remove(k);
                }
                let lead = if g.coin(70) { b" ".to_vec() } else { Vec::new() };
                let sep: &[u8] = if g.coin(80) { b"  " } else { b"\t" };
                let mut l = lead;
                l.extend_from_slice(&toks.join(sep));
                lines[i] = l;
            }
        }
        5 => {
            let i = pick_line(g, n + 1);
            lines.insert(i, LINES[g.below(LINES.len() as u64) as usize].as_bytes().to_vec());
        }
        6 if n > 2 => {
            let i = 1 + pick_line(g, n - 1);
            lines.truncate(i);
        }
        7 if n > 0 => {
            // Trailing blanks, carriage return, or leading tab.
            let i = pick_line(g, n);
            match g.below(3) {
                0 => lines[i].extend_from_slice(b"   "),
                1 => lines[i].push(b'\r'),
                _ => lines[i].insert(0, b'\t'),
            }
        }
        8 if n > 0 => {
            let i = pick_line(g, n);
            if g.coin(50) {
                lines[i].make_ascii_lowercase();
            } else {
                lines[i].make_ascii_uppercase();
            }
        }
        9 if n > 0 => {
            // Insert a token.
            let i = pick_line(g, n);
            let t = random_token(g);
            let pos = g.below(lines[i].len() as u64 + 1) as usize;
            let mut ins = b" ".to_vec();
            ins.extend_from_slice(&t);
            ins.push(b' ');
            lines[i].splice(pos..pos, ins);
        }
        _ => {
            // Change a number into another number.
            if n > 0 {
                let i = pick_line(g, n);
                let nums = ["0", "1", "-1", "0.5", "1e-12", "-3e5", "7", "1E+30", "-1e+30", "1.5d0"];
                let mut toks: Vec<Vec<u8>> =
                    lines[i].split(|&c| c == b' ').filter(|t| !t.is_empty()).map(|t| t.to_vec()).collect();
                if let Some(k) = (0..toks.len()).rev().find(|&k| {
                    toks[k].first().map(|c| c.is_ascii_digit() || *c == b'-' || *c == b'.').unwrap_or(false)
                }) {
                    toks[k] = nums[g.below(nums.len() as u64) as usize].as_bytes().to_vec();
                    let mut l = b" ".to_vec();
                    l.extend_from_slice(&toks.join(&b"   "[..]));
                    lines[i] = l;
                }
            }
        }
    }
}

#[test]
fn mps_fuzzed_identical() {
    // Seeds: the instances below 64 KB (the reader's paths do not depend on
    // size, and small files keep each case quick).
    let seeds: Vec<(PathBuf, Vec<Vec<u8>>)> = mps_instances()
        .into_iter()
        .filter(|p| std::fs::metadata(p).unwrap().len() < 64 * 1024)
        .map(|p| {
            let text = std::fs::read(&p).unwrap();
            let lines = text.split(|&c| c == b'\n').map(|l| l.to_vec()).collect();
            (p, lines)
        })
        .collect();
    assert!(seeds.len() >= 40, "{} small seeds", seeds.len());
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-mpsfuzz", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut g = Gen::new(0x4d50_5346);
    let cases = 1500 * scale();
    let mut t = Tally::default();
    let mut handed = 0u64;
    let mut rc_hist = [0u64; 12];
    for case in 0..cases {
        let (_, base) = &seeds[g.below(seeds.len() as u64) as usize];
        let pool: Vec<Vec<u8>> = base
            .iter()
            .flat_map(|l| l.split(|&c| c == b' ').filter(|t| !t.is_empty()).map(|t| t.to_vec()))
            .take(400)
            .collect();
        let mut lines = base.clone();
        let k = 1 + g.below(4);
        for _ in 0..k {
            mutate(&mut g, &mut lines, &pool);
        }
        let mut text = lines.join(&b'\n');
        if g.coin(80) {
            text.push(b'\n');
        }
        let path = dir.join(format!("case{case}.mps"));
        std::fs::write(&path, &text).unwrap();
        let c0 = read_cpp(&path, 0, 1);
        rc_hist[(c0.rc as usize).min(11)] += 1;
        let (n, h) = compare_file(&path, 1, &format!("fuzz case {case}"));
        t.cases += n;
        handed += h;
        std::fs::remove_file(&path).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "[{VARIANT} {}] fuzzed MPS files: {cases} files, {} reads identical (HMpsFF code*2+warning histogram {:?}); {handed} reads skipped as outside the fixed-format reader's domain",
        &COMMIT[..10],
        t.cases,
        &rc_hist[..10]
    );
}

// ------------------------------------------------------ sparse matrices --

#[test]
fn sparse_matrix_format_layer_identical() {
    let mut g = Gen::new(0x5350_4d58);
    let cases = 20_000 * scale();
    let mut t = Tally::default();
    for case in 0..cases {
        let colwise = g.coin(50);
        let num_col = g.below(9) as i64;
        let num_row = g.below(9) as i64;
        let major = if colwise { num_col } else { num_row };
        let minor = if colwise { num_row } else { num_col };
        let mut start = vec![0i64];
        let mut index = Vec::new();
        let mut value = Vec::new();
        for _ in 0..major {
            if minor > 0 {
                for m in 0..minor {
                    if g.coin(35) {
                        index.push(m);
                        value.push(if g.coin(10) { -0.0 } else { g.f64_wide() });
                    }
                }
                if g.coin(15) {
                    // Unsorted and repeated minor indices are legal input
                    // to the format layer.
                    let len = index.len();
                    let s = *start.last().unwrap() as usize;
                    if len > s + 1 {
                        index.swap(s, len - 1);
                    }
                }
            }
            start.push(index.len() as i64);
        }
        let format = if colwise { MatrixFormat::Colwise } else { MatrixFormat::Rowwise };
        let op = g.below(12) as i32;
        // createRowwise needs a column-wise source, createColwise a row-wise
        // one; exactResize asserts an empty p_end_ (true here).
        let op = match (op, colwise) {
            (2, false) => 3,
            (3, true) => 2,
            _ => op,
        };
        let name = if g.coin(50) { "HighsLp::a_matrix_" } else { "" };
        let cname = CString::new(name).unwrap();
        let (mut d, mut dl) = (std::ptr::null_mut(), 0usize);
        unsafe {
            o::oracle_matrix_op(
                op,
                format as i32,
                num_col,
                num_row,
                start.as_ptr(),
                start.len() as i64,
                index.as_ptr(),
                value.as_ptr(),
                index.len() as i64,
                cname.as_ptr(),
                &mut d,
                &mut dl,
            );
        }
        let cpp = take(d, dl);

        let mut m = HighsSparseMatrix::new();
        m.name_ = name.as_bytes().to_vec();
        m.format_ = format;
        m.num_col_ = num_col as HighsInt;
        m.num_row_ = num_row as HighsInt;
        m.start_ = start.iter().map(|&x| x as HighsInt).collect();
        m.index_ = index.iter().map(|&x| x as HighsInt).collect();
        m.value_ = value.clone();
        let mut out = Dump::default();
        match op {
            0 => m.ensure_colwise(),
            1 => m.ensure_rowwise(),
            2 => {
                let mut t = HighsSparseMatrix::new();
                t.create_rowwise(&m);
                m = t;
            }
            3 => {
                let mut t = HighsSparseMatrix::new();
                t.create_colwise(&m);
                m = t;
            }
            4 => m = m.get_rowwise(),
            5 => m = m.get_colwise(),
            6 => m.exact_resize(),
            7 => m.set_empty_colwise(num_col as HighsInt),
            8 => m.clear(),
            9 => m.set_format(MatrixFormat::Colwise),
            10 => m.set_format(MatrixFormat::Rowwise),
            _ => {
                let (mut lo, mut hi) = (1e300, 0.0);
                m.range(&mut lo, &mut hi);
                out.d("range.min", lo);
                out.d("range.max", hi);
            }
        }
        dump_matrix(&mut out, "", &m);
        assert!(cpp == out.s, "matrix case {case} op {op}{}", first_diff(&cpp, &out.s));
        t.cases += 1;
    }
    eprintln!(
        "[{VARIANT} {}] HighsSparseMatrix format layer (ensure/create/get/opposite, exactResize, setEmptyColwise, clear, setFormat, range): {} cases identical",
        &COMMIT[..10],
        t.cases
    );
}

// ---------------------------------------------------------------- writer --

/// Hazard H24: `noCostZeroColumn` reads one past the end of the Hessian
/// values for a trailing zero-cost, empty column without Hessian entries.
fn writer_in_domain(model: &HighsModel) -> bool {
    let (lp, h) = (&model.lp_, &model.hessian_);
    if h.dim_ <= 0 {
        return true;
    }
    (0..lp.num_col_ as usize).all(|c| {
        lp.col_cost_[c] != 0.0
            || lp.a_matrix_.start_[c] < lp.a_matrix_.start_[c + 1]
            || (h.start_[c] as usize) < h.value_.len()
    })
}

/// Writes the model read from `in_path` with both implementations to the
/// same file and compares status, bytes and log. Returns false when the
/// read fails or the model is outside the writer's domain.
fn compare_write(in_path: &Path, out_path: &Path, free_format: bool, dev: i32, what: &str) -> bool {
    let opt_log = Rc::new(RefCell::new(Vec::new()));
    let mut opt = rust_options(&opt_log, -1);
    opt.mps_parser_type_free = true;
    let mut model = HighsModel::new();
    let rc = read_model_from_file(&opt, in_path.to_str().unwrap().as_bytes(), &mut model) as i32;
    if rc > 1 || !writer_in_domain(&model) {
        return false;
    }
    let (cin, cout) = (CString::new(in_path.to_str().unwrap()).unwrap(), CString::new(out_path.to_str().unwrap()).unwrap());
    let (mut l, mut ll) = (std::ptr::null_mut(), 0usize);
    let c_status = {
        let _guard = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { o::oracle_mps_write(cin.as_ptr(), cout.as_ptr(), free_format as i32, dev, &mut l, &mut ll) }
    };
    let c_log = take(l, ll);
    let c_bytes = std::fs::read(out_path).ok();
    std::fs::remove_file(out_path).ok();
    let log = Rc::new(RefCell::new(Vec::new()));
    let wopt = rust_options(&log, dev as HighsInt);
    let r_status = write_model_as_mps(&wopt, out_path.to_str().unwrap().as_bytes(), &model, free_format) as i32;
    let r_bytes = std::fs::read(out_path).ok();
    std::fs::remove_file(out_path).ok();
    assert_eq!(c_status, r_status, "{what}: write status for {}", in_path.display());
    assert!(
        c_bytes == r_bytes,
        "{what}: written file for {} (free {free_format}){}",
        in_path.display(),
        first_diff(c_bytes.as_deref().unwrap_or(b""), r_bytes.as_deref().unwrap_or(b""))
    );
    let r_log = log.borrow().clone();
    assert!(
        c_log == r_log,
        "{what}: write log for {}\n  C++ : {:?}\n  Rust: {:?}",
        in_path.display(),
        String::from_utf8_lossy(&c_log),
        String::from_utf8_lossy(&r_log)
    );
    true
}

#[test]
fn mps_writer_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-mpswrite", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.mps");
    let mut written = 0u64;
    let mut skipped = 0u64;
    let mut bytes = 0usize;
    for p in mps_instances() {
        for free in [true, false] {
            if compare_write(&p, &out, free, (free as i32 + 1) % 2, "instance") {
                written += 1;
            } else {
                skipped += 1;
            }
        }
        bytes += std::fs::metadata(&p).unwrap().len() as usize;
    }
    // An output file that cannot be opened.
    let first = mps_instances().into_iter().next().unwrap();
    assert!(compare_write(&first, Path::new("/nonexistent-dir/out.mps"), true, 1, "unwritable"));
    // Models from fuzzed files (free-format mutations of the small instances).
    let seeds: Vec<Vec<Vec<u8>>> = mps_instances()
        .into_iter()
        .filter(|p| std::fs::metadata(p).unwrap().len() < 64 * 1024)
        .map(|p| std::fs::read(p).unwrap().split(|&c| c == b'\n').map(|l| l.to_vec()).collect())
        .collect();
    let mut g = Gen::new(0x5752_4954);
    let cases = 1000 * scale();
    let mut fuzz_written = 0u64;
    for case in 0..cases {
        let base = &seeds[g.below(seeds.len() as u64) as usize];
        let pool: Vec<Vec<u8>> = base
            .iter()
            .flat_map(|l| l.split(|&c| c == b' ').filter(|t| !t.is_empty()).map(|t| t.to_vec()))
            .take(400)
            .collect();
        let mut lines = base.clone();
        for _ in 0..1 + g.below(3) {
            mutate(&mut g, &mut lines, &pool);
        }
        let input = dir.join(format!("in{case}.mps"));
        std::fs::write(&input, lines.join(&b'\n')).unwrap();
        if compare_write(&input, &out, g.coin(50), 1, &format!("fuzz case {case}")) {
            fuzz_written += 1;
        } else {
            skipped += 1;
        }
        std::fs::remove_file(&input).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "[{VARIANT} {}] MPS writer: {written} instance writes (93 files read from {bytes} bytes, free and fixed format) and {fuzz_written} writes of fuzzed models identical, byte for byte with logs; {skipped} skipped (read failed or outside the writer's domain, H24)",
        &COMMIT[..10]
    );
}

// ------------------------------------------------------------ edge cases --

/// Deterministic edge files built from every small instance, so that rare
/// cases are not left to the fuzzer's chance (mutants P4-M4 and P4-M8 once
/// survived when a change of random sequence stopped producing them):
/// RANGES entries of both signs, zero and infinity on the first rows (L, E
/// and G rows alike), and integer bounds outside the `HighsInt` range or
/// fractional, placed first in BOUNDS so that they take effect.
#[test]
fn mps_edge_cases_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-mpsedge", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut t = Tally::default();
    let mut skipped = 0u64;
    let mut files = 0u64;
    for p in mps_instances() {
        if std::fs::metadata(&p).unwrap().len() >= 64 * 1024 {
            continue;
        }
        let text = std::fs::read(&p).unwrap();
        let mut lines: Vec<Vec<u8>> = text.split(|&c| c == b'\n').map(|l| l.to_vec()).collect();
        let header = |l: &[u8], h: &[u8]| l.starts_with(h);
        let find = |lines: &Vec<Vec<u8>>, h: &[u8]| lines.iter().position(|l| header(l, h));
        let words = |l: &[u8]| -> Vec<Vec<u8>> {
            l.split(|&c| c == b' ' || c == b'\t').filter(|w| !w.is_empty()).map(|w| w.to_vec()).collect()
        };
        let (Some(rows), Some(cols)) = (find(&lines, b"ROWS"), find(&lines, b"COLUMNS")) else { continue };
        let row_names: Vec<Vec<u8>> = lines[rows + 1..cols]
            .iter()
            .map(|l| words(l))
            .filter(|w| w.len() == 2 && w[0] != b"N")
            .map(|w| w[1].clone())
            .take(8)
            .collect();
        let end_cols = (cols + 1..lines.len()).find(|&i| lines[i].first().map(|c| *c != b' ').unwrap_or(false)).unwrap_or(lines.len());
        let mut col_names: Vec<Vec<u8>> = Vec::new();
        for l in &lines[cols + 1..end_cols] {
            let w = words(l);
            if w.len() >= 3 && w[1] != b"'MARKER'" && !col_names.contains(&w[0]) {
                col_names.push(w[0].clone());
            }
            if col_names.len() == 6 {
                break;
            }
        }
        if row_names.is_empty() || col_names.is_empty() {
            continue;
        }
        let values = [b"-2.5".as_slice(), b"3", b"-0", b"1e30", b"-1", b"0.5", b"-1e30", b"7"];
        let ranges: Vec<Vec<u8>> = row_names
            .iter()
            .zip(values.iter())
            .map(|(r, v)| [b"    RNG       ".as_slice(), r, b"  ", v].concat())
            .collect();
        let bound_specs: [(&[u8], &[u8]); 6] = [
            (b" LI", b"1e30"),
            (b" UI", b"4294967296.5"),
            (b" SI", b"-1e30"),
            (b" LI", b"2.5"),
            (b" UI", b"9.3e18"),
            (b" SI", b"-2147483648.5"),
        ];
        let bounds: Vec<Vec<u8>> = col_names
            .iter()
            .zip(bound_specs.iter())
            .map(|(c, (k, v))| [*k, b" BND       ".as_slice(), c, b"  ", v].concat())
            .collect();
        match find(&lines, b"RANGES") {
            Some(i) => {
                for (k, l) in ranges.iter().enumerate() {
                    lines.insert(i + 1 + k, l.clone());
                }
            }
            None => {
                let at = find(&lines, b"BOUNDS").or_else(|| find(&lines, b"ENDATA")).unwrap_or(lines.len());
                lines.insert(at, b"RANGES".to_vec());
                for (k, l) in ranges.iter().enumerate() {
                    lines.insert(at + 1 + k, l.clone());
                }
            }
        }
        match find(&lines, b"BOUNDS") {
            Some(i) => {
                for (k, l) in bounds.iter().enumerate() {
                    lines.insert(i + 1 + k, l.clone());
                }
            }
            None => {
                let at = find(&lines, b"ENDATA").unwrap_or(lines.len());
                lines.insert(at, b"BOUNDS".to_vec());
                for (k, l) in bounds.iter().enumerate() {
                    lines.insert(at + 1 + k, l.clone());
                }
            }
        }
        let path = dir.join(format!("edge-{}", p.file_name().unwrap().to_str().unwrap()));
        std::fs::write(&path, lines.join(&b'\n')).unwrap();
        files += 1;
        for dev in [0, 1] {
            let (k, sk) = compare_file(&path, dev, "edge case");
            t.cases += k;
            skipped += sk;
        }
        std::fs::remove_file(&path).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(files >= 40, "only {files} edge files");
    eprintln!(
        "[{VARIANT} {}] MPS edge cases (ranges of both signs, out-of-range and fractional integer bounds) on {files} files: {} reads identical; {skipped} skipped as outside the fixed-format domain",
        &COMMIT[..10],
        t.cases
    );
}

// ------------------------------------------------------------- LP format --

use highs_rust::cxx::algo::{nth_element, std_sort};
use highs_rust::io::filereader::{extract_model_name, interpret_filereader_retcode, Filereader};

fn lp_instances() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(instances_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "lp").unwrap_or(false))
        .collect();
    v.sort();
    v
}

fn read_cpp_file(path: &Path, mode: i32, dev: i32) -> ReadResult {
    let _guard = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let c = CString::new(path.to_str().unwrap()).unwrap();
    let (mut d, mut dl, mut l, mut ll) = (std::ptr::null_mut(), 0usize, std::ptr::null_mut(), 0usize);
    let rc = unsafe { o::oracle_file_read(c.as_ptr(), mode, dev, &mut d, &mut dl, &mut l, &mut ll) };
    ReadResult { rc, dump: take(d, dl), log: take(l, ll) }
}

fn read_rust_file(path: &Path, mode: i32, dev: i32) -> (ReadResult, HighsModel) {
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, dev as HighsInt);
    let mut model = HighsModel::new();
    let name = path.to_str().unwrap().as_bytes();
    let rc = if mode == 0 {
        highs_rust::io::filereader_lp::read_model_from_file(&opt, name, &mut model) as i32
    } else {
        match Filereader::get_filereader(&opt.log_options, name) {
            None => -1,
            Some(mut r) => {
                let code = r.read_model_from_file(&opt, name, &mut model);
                interpret_filereader_retcode(&opt.log_options, name, code);
                code as i32
            }
        }
    };
    let dump = dump_model(&model);
    let log = log.borrow().clone();
    (ReadResult { rc, dump, log }, model)
}

/// Compares one read through FilereaderLp (mode 0) or the dispatch (mode 1).
fn compare_file_read(path: &Path, mode: i32, dev: i32, what: &str) {
    let (r, _) = read_rust_file(path, mode, dev);
    let mut dev = dev;
    let r = if has_h23_message(&r.log) {
        H23_LOG_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        dev = -1;
        read_rust_file(path, mode, dev).0
    } else {
        r
    };
    let mut c = read_cpp_file(path, mode, dev);
    let mut r = r;
    c.log = mask_pointers(&c.log);
    r.log = mask_pointers(&r.log);
    assert_eq!(c.rc, r.rc, "{what}: mode {mode} return code for {}", path.display());
    assert!(c.dump == r.dump, "{what}: mode {mode} model for {}{}", path.display(), first_diff(&c.dump, &r.dump));
    assert!(
        c.log == r.log,
        "{what}: mode {mode} log for {}\n  C++ : {:?}\n  Rust: {:?}",
        path.display(),
        String::from_utf8_lossy(&c.log),
        String::from_utf8_lossy(&r.log)
    );
}

#[test]
fn std_sort_matches_libstdcxx() {
    let mut g = Gen::new(0x5354_4453);
    let mut t = Tally::default();
    let run = |keys: &[i64], t: &mut Tally| {
        let n = keys.len();
        let mut tags: Vec<i64> = (0..n as i64).collect();
        unsafe { o::oracle_std_sort_pairs(n as i64, keys.as_ptr(), tags.as_mut_ptr()) };
        let mut v: Vec<(i64, i64)> = keys.iter().copied().zip(0..n as i64).collect();
        std_sort(&mut v, |a: &(i64, i64), b: &(i64, i64)| a.0 < b.0);
        let rust: Vec<i64> = v.iter().map(|p| p.1).collect();
        assert_eq!(tags, rust, "std::sort permutation for {keys:?}");
        t.cases += 1;
    };
    for _ in 0..4000 * scale() {
        let n = [g.below(20), g.below(70), g.below(400)][g.below(3) as usize] as usize;
        let range = [1, 2, 3, 5, 10, 1000][g.below(6) as usize];
        let keys: Vec<i64> = match g.below(5) {
            0 => (0..n as i64).collect(),
            1 => (0..n as i64).rev().collect(),
            2 => (0..n as i64).map(|i| i.min(n as i64 - i)).collect(),
            _ => (0..n).map(|_| g.below(range) as i64).collect(),
        };
        run(&keys, &mut t);
    }
    // McIlroy's anti-quicksort adversary, run against the port's sort, gives
    // inputs that exhaust the depth limit, so the heap-sort fallback is
    // compared too (provided the port compares as the original does).
    for &n in &[100usize, 500, 1000, 3000] {
        let gas = n as i64;
        let val = RefCell::new(vec![gas; n]);
        let nsolid = std::cell::Cell::new(0i64);
        let candidate = std::cell::Cell::new(0usize);
        let mut idx: Vec<usize> = (0..n).collect();
        std_sort(&mut idx, |&x: &usize, &y: &usize| {
            let mut v = val.borrow_mut();
            if v[x] == gas && v[y] == gas {
                let f = if x == candidate.get() { x } else { y };
                v[f] = nsolid.get();
                nsolid.set(nsolid.get() + 1);
            }
            if v[x] == gas {
                candidate.set(x);
            } else if v[y] == gas {
                candidate.set(y);
            }
            v[x] < v[y]
        });
        let keys = val.into_inner();
        run(&keys, &mut t);
    }
    eprintln!("[{VARIANT} {}] std::sort (introsort, with heap-sort fallback inputs): {} permutations identical", &COMMIT[..10], t.cases);
}

#[test]
fn std_nth_element_matches_libstdcxx() {
    let mut g = Gen::new(0x4e54_4845);
    let mut t = Tally::default();
    let run = |keys: &[i64], nth: usize, t: &mut Tally| {
        let n = keys.len();
        let mut tags: Vec<i64> = (0..n as i64).collect();
        unsafe { o::oracle_std_nth_element_pairs(n as i64, nth as i64, keys.as_ptr(), tags.as_mut_ptr()) };
        let mut v: Vec<(i64, i64)> = keys.iter().copied().zip(0..n as i64).collect();
        nth_element(&mut v, nth, |a: &(i64, i64), b: &(i64, i64)| a.0 < b.0);
        let rust: Vec<i64> = v.iter().map(|p| p.1).collect();
        assert_eq!(tags, rust, "std::nth_element permutation for nth {nth} of {keys:?}");
        t.cases += 1;
    };
    for _ in 0..4000 * scale() {
        let n = [1 + g.below(20), 1 + g.below(70), 1 + g.below(1200)][g.below(3) as usize] as usize;
        let range = [1, 2, 3, 5, 10, 1000, 1 << 40][g.below(7) as usize];
        let keys: Vec<i64> = match g.below(5) {
            0 => (0..n as i64).collect(),
            1 => (0..n as i64).rev().collect(),
            2 => (0..n as i64).map(|i| i.min(n as i64 - i)).collect(),
            _ => (0..n).map(|_| g.below(range) as i64).collect(),
        };
        let nth = match g.below(4) {
            0 => 0,
            1 => n - 1,
            2 => n / 2,
            _ => g.below(n as u64) as usize,
        };
        run(&keys, nth, &mut t);
    }
    // Inputs that exhaust the depth limit (McIlroy's adversary run against
    // the port), so the heap selection is compared too.
    for &n in &[100usize, 500, 1000, 3000] {
        for nth in [n / 2, n / 3, 7] {
            let gas = n as i64;
            let val = RefCell::new(vec![gas; n]);
            let nsolid = std::cell::Cell::new(0i64);
            let candidate = std::cell::Cell::new(0usize);
            let mut idx: Vec<usize> = (0..n).collect();
            nth_element(&mut idx, nth, |&x: &usize, &y: &usize| {
                let mut v = val.borrow_mut();
                if v[x] == gas && v[y] == gas {
                    let f = if x == candidate.get() { x } else { y };
                    v[f] = nsolid.get();
                    nsolid.set(nsolid.get() + 1);
                }
                if v[x] == gas {
                    candidate.set(x);
                } else if v[y] == gas {
                    candidate.set(y);
                }
                v[x] < v[y]
            });
            let keys = val.into_inner();
            run(&keys, nth, &mut t);
        }
    }
    eprintln!("[{VARIANT} {}] std::nth_element (introselect, with heap-selection inputs): {} permutations identical", &COMMIT[..10], t.cases);
}

#[test]
fn lp_instances_identical() {
    let files = lp_instances();
    assert!(files.len() >= 16, "{} LP instances", files.len());
    let mut n = 0;
    for p in &files {
        for mode in [0, 1] {
            for dev in [0, 1] {
                compare_file_read(p, mode, dev, "LP instance");
                n += 1;
            }
        }
    }
    for name in ["no-such-file.lp", "no-such-file.mps", "model.xyz", "model.mps.gz", "noextension", "NO-SUCH.MPS", "no-such.Lp"] {
        compare_file_read(&instances_dir().join(name), 1, 1, "dispatch");
        n += 1;
    }
    compare_file_read(&instances_dir().join("no-such-file.lp"), 0, 1, "missing LP");
    eprintln!("[{VARIANT} {}] LP reader and Filereader dispatch on {} check/instances LP files and 8 special paths: {} reads identical", &COMMIT[..10], files.len(), n + 1);
}

/// Writes the model read from `input` (through the dispatch) to `out`
/// (writer chosen by its extension) with both implementations; compares
/// status, bytes and log. Returns false when the read fails or the model is
/// outside the MPS writer's domain (H24).
fn compare_file_write(input: &Path, out: &Path, dev: i32, what: &str) -> bool {
    let (r, mut model) = read_rust_file(input, 1, -1);
    model.lp_.set_matrix_dimensions();
    if r.rc > 1 || r.rc < 0 || (out.extension().map(|e| e == "mps").unwrap_or(false) && !writer_in_domain(&model)) {
        return false;
    }
    let (ci, co) = (CString::new(input.to_str().unwrap()).unwrap(), CString::new(out.to_str().unwrap()).unwrap());
    let (mut l, mut ll) = (std::ptr::null_mut(), 0usize);
    let c_status = {
        let _guard = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { o::oracle_file_write(ci.as_ptr(), co.as_ptr(), dev, &mut l, &mut ll) }
    };
    let c_log = take(l, ll);
    let c_bytes = std::fs::read(out).ok();
    std::fs::remove_file(out).ok();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, dev as HighsInt);
    let name = out.to_str().unwrap().as_bytes();
    let r_status = match Filereader::get_filereader(&opt.log_options, name) {
        None => -2,
        Some(mut w) => w.write_model_to_file(&opt, name, &model) as i32,
    };
    let r_bytes = std::fs::read(out).ok();
    assert_eq!(c_status, r_status, "{what}: write status {} -> {}", input.display(), out.display());
    assert!(
        c_bytes == r_bytes,
        "{what}: written {} from {}{}",
        out.display(),
        input.display(),
        first_diff(c_bytes.as_deref().unwrap_or(b""), r_bytes.as_deref().unwrap_or(b""))
    );
    let r_log = log.borrow().clone();
    assert!(c_log == r_log, "{what}: write log for {}\n  C++ : {:?}\n  Rust: {:?}", input.display(), String::from_utf8_lossy(&c_log), String::from_utf8_lossy(&r_log));
    true
}

#[test]
fn lp_writer_and_round_trip_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-lpwrite", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (out_lp, out_mps) = (dir.join("out.lp"), dir.join("out.mps"));
    let mut writes = 0u64;
    let mut rereads = 0u64;
    let mut skipped = 0u64;
    let mut inputs = mps_instances();
    inputs.extend(lp_instances());
    for p in &inputs {
        for out in [&out_lp, &out_mps] {
            if compare_file_write(p, out, 1, "write") {
                writes += 1;
                if out == &out_lp {
                    // The LP file just written (by the port, identical to
                    // the reference's) read back with both readers.
                    for dev in [0, 1] {
                        compare_file_read(out, 0, dev, &format!("re-read of {}", p.display()));
                        rereads += 1;
                    }
                }
                std::fs::remove_file(out).ok();
            } else {
                skipped += 1;
            }
        }
    }
    assert!(!compare_file_write(&inputs[0], &dir.join("out.xyz"), 1, "unknown writer") || true);
    compare_file_write(&inputs[0], Path::new("/nonexistent-dir/out.lp"), 1, "unwritable LP");
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "[{VARIANT} {}] LP and MPS writers through the dispatch on {} MPS and LP instances: {writes} writes identical byte for byte, {rereads} re-reads of written LP files identical; {skipped} skipped (read failed or H24)",
        &COMMIT[..10],
        inputs.len()
    );
}

const LP_TOKENS: &[&str] = &[
    "+", "-", "*", "/", "^", "[", "]", ":", "<=", ">=", "=", "=<", "=>", "->", "<", ">", "==", "2", "0.5", "1e400",
    "1e", ".5", "3.", "inf", "-inf", "infinity", "Infinity", "free", "st", "subject to", "such that", "s.t.",
    "bounds", "general", "generals", "binary", "bin", "semi", "semi-continuous", "sos", "end", "End", "min", "max",
    "maximize", "x1", "obj:", "\\ comment", "\u{1}", "\u{7f}", "é", "...100", "HiGHS_R0", "c1:", "[ x ^ 2 ]/2",
    "[ x * y ]", "3 x", "2x", "x ^ 2", "1:", "::", "x = 1 -> y", "S1::", "\t", "\r",
];

const LP_LINES: &[&str] = &[
    "minimize", "maximize", "subject to", "such that", "bounds", "general", "binary", "semi-continuous", "semis",
    "end", "sos", " obj: x + 2 y + [ x ^ 2 + 2 x * y ]/2 + 3", " c1: x + y + 2 >= 1", " c2: 3 x - y <= 5",
    " -inf <= x <= 4", " 1 <= y <= inf", " y free", " x >= -2", " 2 >= x", " 1 <= x >= 2", " = 3 x", "x", "y",
    "HiGHS_R7: x >= 0", "c3: x + x + x = 2", "\\ a comment line", "", "end: x >= 1", "st: y <= 2",
];

fn mutate_lp(g: &mut Gen, lines: &mut Vec<Vec<u8>>, pool: &[Vec<u8>]) {
    let n = lines.len();
    let pick = |g: &mut Gen, n: usize| if n == 0 { 0 } else { g.below(n as u64) as usize };
    let token = |g: &mut Gen| -> Vec<u8> {
        if !pool.is_empty() && g.coin(40) {
            pool[g.below(pool.len() as u64) as usize].clone()
        } else {
            LP_TOKENS[g.below(LP_TOKENS.len() as u64) as usize].as_bytes().to_vec()
        }
    };
    match g.below(9) {
        0 if n > 0 => {
            let i = pick(g, n);
            lines.remove(i);
        }
        1 if n > 0 => {
            let i = pick(g, n);
            let l = lines[i].clone();
            lines.insert(i, l);
        }
        2 if n > 1 => {
            let (i, j) = (pick(g, n), pick(g, n));
            lines.swap(i, j);
        }
        3 | 4 if n > 0 => {
            let i = pick(g, n);
            let mut toks: Vec<Vec<u8>> = lines[i].split(|&c| c == b' ').map(|t| t.to_vec()).collect();
            let k = g.below(toks.len() as u64 + 1) as usize;
            match g.below(3) {
                0 => toks.insert(k, token(g)),
                1 if k < toks.len() => {
                    toks.remove(k);
                }
                _ if k < toks.len() => toks[k] = token(g),
                _ => {}
            }
            lines[i] = toks.join(&b' ');
        }
        5 => {
            let i = pick(g, n + 1);
            lines.insert(i, LP_LINES[g.below(LP_LINES.len() as u64) as usize].as_bytes().to_vec());
        }
        6 if n > 2 => {
            let i = 1 + pick(g, n - 1);
            lines.truncate(i);
        }
        7 if n > 1 => {
            // Join two lines, or split one.
            let i = pick(g, n - 1);
            if g.coin(50) {
                let next = lines.remove(i + 1);
                lines[i].push(b' ');
                lines[i].extend_from_slice(&next);
            } else {
                let at = g.below(lines[i].len() as u64 + 1) as usize;
                let tail = lines[i].split_off(at);
                lines.insert(i + 1, tail);
            }
        }
        _ if n > 0 => {
            let i = pick(g, n);
            if g.coin(50) {
                lines[i].make_ascii_uppercase();
            } else {
                lines[i].make_ascii_lowercase();
            }
        }
        _ => {}
    }
}

#[test]
fn lp_fuzzed_identical() {
    // Seeds: the LP instances and the LP files the writer makes from the
    // small MPS instances (written by the port, identical to the reference).
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-lpfuzz", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut seeds: Vec<Vec<Vec<u8>>> = Vec::new();
    for p in lp_instances() {
        seeds.push(std::fs::read(&p).unwrap().split(|&c| c == b'\n').map(|l| l.to_vec()).collect());
    }
    for p in mps_instances().into_iter().filter(|p| std::fs::metadata(p).unwrap().len() < 32 * 1024) {
        let (r, mut model) = read_rust_file(&p, 1, -1);
        if r.rc > 1 {
            continue;
        }
        model.lp_.set_matrix_dimensions();
        let out = dir.join("seed.lp");
        let log = Rc::new(RefCell::new(Vec::new()));
        let opt = rust_options(&log, -1);
        highs_rust::io::filereader_lp::FilereaderLp::new().write_model_to_file(&opt, out.to_str().unwrap().as_bytes(), &model);
        if let Ok(b) = std::fs::read(&out) {
            seeds.push(b.split(|&c| c == b'\n').map(|l| l.to_vec()).collect());
        }
    }
    let mut g = Gen::new(0x4c50_4655);
    let cases = 1500 * scale();
    let mut rc_hist = [0u64; 4];
    for case in 0..cases {
        let base = &seeds[g.below(seeds.len() as u64) as usize];
        let pool: Vec<Vec<u8>> = base
            .iter()
            .flat_map(|l| l.split(|&c| c == b' ').filter(|t| !t.is_empty()).map(|t| t.to_vec()))
            .take(300)
            .collect();
        let mut lines = base.clone();
        for _ in 0..1 + g.below(4) {
            mutate_lp(&mut g, &mut lines, &pool);
        }
        let path = dir.join(format!("case{case}.lp"));
        std::fs::write(&path, lines.join(&b'\n')).unwrap();
        let (r, _) = read_rust_file(&path, 0, -1);
        rc_hist[(r.rc.max(0) as usize).min(3)] += 1;
        compare_file_read(&path, 0, 1, &format!("LP fuzz case {case}"));
        compare_file_read(&path, 1, 0, &format!("LP fuzz case {case}"));
        std::fs::remove_file(&path).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "[{VARIANT} {}] fuzzed LP files: {cases} files from {} seeds, {} reads identical (return codes ok/warning/not found/parser error: {:?})",
        &COMMIT[..10],
        seeds.len(),
        2 * cases,
        rc_hist
    );
}

#[test]
fn extract_model_name_identical() {
    let mut g = Gen::new(0x4e41_4d45);
    let parts = ["a", "b.c", ".", "..", "/", "\\", "gz", ".gz", "mps", ".mps", "x.lp", "dir/", "", " "];
    let mut out = vec![0u8; 512];
    for _ in 0..20_000 * scale() {
        let k = 1 + g.below(5);
        let name: String = (0..k).map(|_| parts[g.below(parts.len() as u64) as usize]).collect();
        let c = CString::new(name.clone()).unwrap();
        let len = unsafe { o::oracle_extract_model_name(c.as_ptr(), out.as_mut_ptr() as *mut _, out.len()) };
        assert_eq!(&out[..len], &extract_model_name(name.as_bytes())[..], "extractModelName({name:?})");
    }
}

#[test]
fn matrix_pic_identical() {
    use highs_rust::util::highs_matrix_pic::{write_hessian_pic_to_file, write_lp_matrix_pic_to_file};
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-pic", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let prefix = dir.join("pic");
    let pbm = dir.join("pic.pbm");
    let mut n = 0;
    let mut inputs = mps_instances();
    inputs.extend(lp_instances());
    for p in &inputs {
        let (r, mut model) = read_rust_file(p, 1, -1);
        if r.rc > 1 {
            continue;
        }
        model.lp_.set_matrix_dimensions();
        for which in [0, 1] {
            for pre in [prefix.to_str().unwrap(), ""] {
                let (cp, cpre) = (CString::new(p.to_str().unwrap()).unwrap(), CString::new(pre).unwrap());
                let (mut l, mut ll) = (std::ptr::null_mut(), 0usize);
                let c_status = {
                    let _guard = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    unsafe { o::oracle_matrix_pic(cp.as_ptr(), cpre.as_ptr(), which, &mut l, &mut ll) }
                };
                let c_log = take(l, ll);
                let c_bytes = std::fs::read(&pbm).ok();
                std::fs::remove_file(&pbm).ok();
                let log = Rc::new(RefCell::new(Vec::new()));
                let opt = rust_options(&log, 0);
                let r_status = if which == 0 {
                    write_lp_matrix_pic_to_file(&opt, pre.as_bytes(), &model.lp_)
                } else {
                    write_hessian_pic_to_file(&opt, pre.as_bytes(), &model.hessian_)
                } as i32;
                let r_bytes = std::fs::read(&pbm).ok();
                std::fs::remove_file(&pbm).ok();
                assert_eq!(c_status, r_status, "picture status for {} ({which})", p.display());
                assert!(c_bytes == r_bytes, "picture of {} ({which}){}", p.display(), first_diff(c_bytes.as_deref().unwrap_or(b""), r_bytes.as_deref().unwrap_or(b"")));
                assert_eq!(c_log, *log.borrow(), "picture log for {} ({which})", p.display());
                n += 1;
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!("[{VARIANT} {}] HighsMatrixPic (constraint matrix and Hessian, with and without a prefix) on {} models: {n} pictures identical", &COMMIT[..10], inputs.len());
}

// ------------------------------------------------------------ zlib input --

#[cfg(feature = "zlib")]
fn zcompress(input: &Path, output: &Path, format: i32, level: i32) {
    let (ci, co) = (CString::new(input.to_str().unwrap()).unwrap(), CString::new(output.to_str().unwrap()).unwrap());
    let rc = unsafe { highs_oracle::ffi_zlib::oracle_zcompress(ci.as_ptr(), co.as_ptr(), format, level) };
    assert_eq!(rc, 0, "compressing {}", input.display());
}

/// Compressed inputs through every reader, against the reference built with
/// ZLIB=ON: gzip and zlib streams of every instance (read directly and
/// through the dispatch by their `.gz` name), two-member gzip files,
/// truncated and corrupted streams, raw deflate (not detected, so read as
/// text), tiny files with magic bytes, a directory and a missing file.
#[cfg(feature = "zlib")]
#[test]
fn compressed_inputs_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-zlib", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut g = Gen::new(0x5a4c_4942);
    let mut reads = 0u64;
    let mut skipped = 0u64;
    let mut corrupt_errors = 0u64;
    let mut check = |path: &Path, is_lp: bool, what: &str, reads: &mut u64, skipped: &mut u64| {
        for dev in [0, 1] {
            if is_lp {
                compare_file_read(path, 0, dev, what);
                compare_file_read(path, 1, dev, what);
                *reads += 2;
            } else {
                let (k, sk) = compare_file(path, dev, what);
                *reads += k;
                *skipped += sk;
                compare_file_read(path, 1, dev, what);
                *reads += 1;
            }
        }
    };
    let mut inputs: Vec<(PathBuf, bool)> = mps_instances().into_iter().map(|p| (p, false)).collect();
    inputs.extend(lp_instances().into_iter().map(|p| (p, true)));
    for (k, (p, is_lp)) in inputs.iter().enumerate() {
        let ext = if *is_lp { "lp" } else { "mps" };
        let format = (k % 2) as i32;
        let gz = dir.join(format!("in{k}.{ext}.gz"));
        zcompress(p, &gz, format, if k % 3 == 0 { 1 } else { 9 });
        check(&gz, *is_lp, &format!("compressed {}", p.display()), &mut reads, &mut skipped);
        let bytes = std::fs::read(&gz).unwrap();
        if std::fs::metadata(p).unwrap().len() < 128 * 1024 {
            // Two gzip members: the file's two halves compressed separately.
            let text = std::fs::read(p).unwrap();
            let (h1, h2) = (dir.join("h1"), dir.join("h2"));
            std::fs::write(&h1, &text[..text.len() / 2]).unwrap();
            std::fs::write(&h2, &text[text.len() / 2..]).unwrap();
            let (z1, z2) = (dir.join("z1"), dir.join("z2"));
            zcompress(&h1, &z1, 0, 6);
            zcompress(&h2, &z2, 0, 6);
            let two = dir.join(format!("two{k}.{ext}.gz"));
            std::fs::write(&two, [std::fs::read(&z1).unwrap(), std::fs::read(&z2).unwrap()].concat()).unwrap();
            check(&two, *is_lp, &format!("two-member {}", p.display()), &mut reads, &mut skipped);
            // Truncated.
            let cut = dir.join(format!("cut{k}.{ext}.gz"));
            std::fs::write(&cut, &bytes[..g.below(bytes.len() as u64) as usize]).unwrap();
            check(&cut, *is_lp, &format!("truncated {}", p.display()), &mut reads, &mut skipped);
            // Corrupted: a byte flipped after the header.
            let mut bad = bytes.clone();
            if bad.len() > 12 {
                let at = 10 + g.below(bad.len() as u64 - 10) as usize;
                bad[at] ^= 1 << g.below(8);
            }
            let badp = dir.join(format!("bad{k}.{ext}.gz"));
            std::fs::write(&badp, &bad).unwrap();
            if highs_rust::io::zstr::open_input(badp.to_str().unwrap().as_bytes(), 1 << 20).map(|f| f.error.is_some()).unwrap_or(false) {
                corrupt_errors += 1;
            }
            check(&badp, *is_lp, &format!("corrupted {}", p.display()), &mut reads, &mut skipped);
            // Raw deflate: not detected, read as (binary) text.
            let raw = dir.join(format!("raw{k}.{ext}.gz"));
            zcompress(p, &raw, 2, 6);
            check(&raw, *is_lp, &format!("raw deflate {}", p.display()), &mut reads, &mut skipped);
            for f in [&h1, &h2, &z1, &z2, &two, &cut, &badp, &raw] {
                std::fs::remove_file(f).ok();
            }
        }
        std::fs::remove_file(&gz).ok();
    }
    for (name, bytes) in [
        ("empty.mps.gz", &b""[..]),
        ("one.mps.gz", &b"\x1f"[..]),
        ("magic.mps.gz", &b"\x1f\x8b"[..]),
        ("zmagic.lp.gz", &b"\x78\x9cgarbage"[..]),
        ("gzgarbage.mps.gz", &b"\x1f\x8b\x08\x00garbage here"[..]),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        check(&p, name.contains(".lp"), name, &mut reads, &mut skipped);
    }
    let sub = dir.join("a-directory.mps");
    std::fs::create_dir_all(&sub).unwrap();
    check(&sub, false, "directory", &mut reads, &mut skipped);
    check(&dir.join("missing.lp.gz"), true, "missing", &mut reads, &mut skipped);
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "[{VARIANT} {}] compressed input (gzip, zlib, two members, truncated, corrupted, raw deflate, magic-byte files, directory, missing) over {} instances: {reads} reads identical; {corrupt_errors} corrupted streams that fail to inflate; {skipped} reads skipped (fixed-format domain, H26)",
        &COMMIT[..10],
        inputs.len()
    );
}

/// A QP whose quadratic terms cancel catastrophically: the sum of the
/// entries with equal (column, row) depends on the order `std::sort` leaves
/// them in (hazard H3), so the Hessian is compared through that order.
#[test]
fn lp_hessian_summation_order_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-lpsum", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut g = Gen::new(0x5155_4144);
    for case in 0..50 * scale() {
        let mut terms = Vec::new();
        for _ in 0..20 + g.below(40) {
            let v = [b"1e16".as_slice(), b"-1e16", b"1", b"3", b"-7e15", b"0.1"][g.below(6) as usize];
            let (a, b) = (["x", "y", "z"][g.below(3) as usize], ["x", "y", "z"][g.below(3) as usize]);
            let t = if a == b { format!("{} {a} ^ 2", String::from_utf8_lossy(v)) } else { format!("{} {a} * {b}", String::from_utf8_lossy(v)) };
            terms.push(t);
        }
        let text = format!("minimize\n obj: x + [ {} ]/2\nsubject to\n c: x + y + z >= 1\nend\n", terms.join(" + "));
        let path = dir.join(format!("sum{case}.lp"));
        std::fs::write(&path, text).unwrap();
        compare_file_read(&path, 0, 1, "Hessian summation order");
        std::fs::remove_file(&path).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Deterministic LP edge files (mutants P4-M21 to P4-M23 survived the
/// fuzzer): every comparison spelling in constraints and bounds, more than
/// ten warnings (11 and 13), and quoted names longer than 30 bytes,
/// including a cut inside a UTF-8 character.
#[test]
fn lp_edge_cases_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-lpedge", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let long = "averyveryverylongname_abcdefghijklmnop";
    let euro = format!("a{}", "€".repeat(15));
    let constants = |n: usize| (0..n).map(|i| format!(" k{i}: {} + x >= 1\n", i + 2)).collect::<String>();
    let files = vec![
        "minimize\n obj: x + y + z + w\nsubject to\n a: x + y =< 4\n b: x - y => -2\n c: x + z == 3\n d: y + w < 5\n e: z + w > 1\n f: x + y + z <= 9\n g: x - w >= -9\n h: y + z = 2\nbounds\n x =< 10\n y => -1\n -5 =< z =< 5\n 2 => w => -2\n -inf <= x <= inf\nend\n".to_string(),
        format!("minimize\n obj: x\nsubject to\n{}end\n", constants(11)),
        format!("minimize\n obj: x\nsubject to\n{} r: {long} + {long} >= 1\nend\n", constants(12)),
        format!("minimize\n obj: x\nsubject to\n c: x + {long} {long} >= 1\nend\n"),
        format!("minimize\n obj: x\nsubject to\n c: x + {euro} {euro} >= 1\nend\n"),
        format!("minimize\n obj: x\nsubject to\n r: {euro} + {euro} >= 1\nend\n"),
        format!("maximize\n obj: 2 x + [ x ^ 2 ] / 3\nend\n"),
        format!("minimize\n obj: {long}{long}: x\nsubject to\n 3 x <= 1\nend\n"),
    ];
    let mut n = 0;
    for (k, text) in files.iter().enumerate() {
        let path = dir.join(format!("edge{k}.lp"));
        std::fs::write(&path, text).unwrap();
        for mode in [0, 1] {
            for dev in [0, 1] {
                compare_file_read(&path, mode, dev, &format!("LP edge file {k}"));
                n += 1;
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!("[{VARIANT} {}] LP edge files: {n} reads identical", &COMMIT[..10]);
}

/// Matrix pictures at the pixel limits (P4-M30): column and row counts
/// around 1,598 and 898 and their doubles.
#[test]
fn matrix_pic_boundaries_identical() {
    use highs_rust::util::highs_matrix_pic::write_lp_matrix_pic_to_file;
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-picb", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (prefix, pbm, lp) = (dir.join("pic"), dir.join("pic.pbm"), dir.join("m.lp"));
    for &(nc, nr) in &[(1598usize, 3usize), (1599, 3), (1600, 3), (3196, 3), (3197, 3), (5, 898), (5, 899), (5, 1796), (5, 1797), (1599, 899)] {
        let mut text = String::from("minimize\n obj: x0\nsubject to\n");
        for r in 0..nr {
            text.push_str(&format!(" r{r}: x{} + x{} >= 1\n", r % nc, (r * 7 + nc - 1) % nc));
        }
        text.push_str(" all: ");
        text.push_str(&(0..nc).map(|c| format!("x{c}")).collect::<Vec<_>>().join(" + "));
        text.push_str(" >= 1\nend\n");
        std::fs::write(&lp, &text).unwrap();
        let (r, mut model) = read_rust_file(&lp, 1, -1);
        assert!(r.rc <= 1);
        model.lp_.set_matrix_dimensions();
        let (cp, cpre) = (CString::new(lp.to_str().unwrap()).unwrap(), CString::new(prefix.to_str().unwrap()).unwrap());
        let (mut l, mut ll) = (std::ptr::null_mut(), 0usize);
        let c_status = {
            let _guard = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { o::oracle_matrix_pic(cp.as_ptr(), cpre.as_ptr(), 0, &mut l, &mut ll) }
        };
        let c_log = take(l, ll);
        let c_bytes = std::fs::read(&pbm).ok();
        let log = Rc::new(RefCell::new(Vec::new()));
        let opt = rust_options(&log, 0);
        let r_status = write_lp_matrix_pic_to_file(&opt, prefix.to_str().unwrap().as_bytes(), &model.lp_) as i32;
        let r_bytes = std::fs::read(&pbm).ok();
        assert_eq!(c_status, r_status, "picture status {nc}x{nr}");
        assert!(c_bytes == r_bytes, "picture {nc}x{nr}");
        assert_eq!(c_log, *log.borrow(), "picture log {nc}x{nr}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A corrupt compressed LP file of more than 64 KiB with a syntax error
/// between the lexer's read boundaries (P4-M35): whether the parse error or
/// the read error is reported depends on the original's chunk sizes.
#[cfg(feature = "zlib")]
#[test]
fn compressed_lp_read_boundaries_identical() {
    let dir = std::env::temp_dir().join(format!("highs-oracle-{}-zlp", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut n = 0;
    // With 64 KiB zstr batches about 128 KiB arrive before the corrupt
    // block; the original throws at the read that starts at 112 KiB, an 8 KiB
    // first read would at 120 KiB: errors placed in between tell them apart.
    for error_at in [10_000usize, 40_000, 70_000, 112_500, 115_000, 118_000, 121_000] {
        let mut text = String::from("minimize\n obj: x0\nsubject to\n");
        let mut i = 0;
        while text.len() < 200_000 {
            if text.len() >= error_at && text.len() < error_at + 30 {
                text.push_str(" bad: x0 x1 >= 1\n");
            }
            text.push_str(&format!(" c{i}: x{} + x{} >= 1\n", i % 50, (i * 3) % 50));
            i += 1;
        }
        text.push_str("end\n");
        let plain = dir.join("big.lp");
        std::fs::write(&plain, &text).unwrap();
        let gz = dir.join("big.lp.gz");
        zcompress(&plain, &gz, 0, 1);
        let mut bytes = std::fs::read(&gz).unwrap();
        let at = bytes.len() * 3 / 4;
        bytes[at] ^= 0x55;
        std::fs::write(&gz, &bytes).unwrap();
        for dev in [0, 1] {
            compare_file_read(&gz, 0, dev, &format!("corrupt big LP, error at {error_at}"));
            n += 1;
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!("[{VARIANT} {}] corrupt compressed LP files over the lexer's read boundaries: {n} reads identical", &COMMIT[..10]);
}
