//! Phase 8 gate, stage 8f: the `highs` command-line program.
//!
//! The port's binary (`crates/highs-cli`, binary `highs`) and the
//! reference's (`reference/install-<variant>/bin/highs`) run as child
//! processes on the same command lines, each in a fresh directory of its own
//! with the same relative file names; models of `check/instances` are given
//! by the same absolute path on both sides, so that logged paths match.
//! After every process the exit code, standard output and standard error are
//! compared, and so is every file in the two directories (solution files of
//! each style, basis files, written models, log files), byte for byte after
//! the wall-clock masks of stage 8c (`harness::mask_text`; the count is
//! printed).
//!
//! **The port's binary.** Cargo gives `CARGO_BIN_EXE_*` only to tests of the
//! package that owns the binary, and `highs-cli` is not this package. So the
//! test builds it once per test process: `cargo build -p highs-cli --bin
//! highs --profile test` with the width (`highs-cli/highsint64`) and `zlib`
//! features of this test binary, reads the executable's path from cargo's
//! JSON messages and runs it from there (in `target/debug`). The
//! environment variable `HIGHS_CLI_PORT_BIN` names a prebuilt binary
//! instead (it must have been built with the same features).
//!
//! **Outside the ported domain.** The port's binary exits with 2 for a
//! command line that its parser does not port, 3 at a stub of a later phase
//! and 4 where the original's behaviour is undefined. Such a process is not
//! compared: its reason is counted, what it printed must be a prefix of the
//! reference's output (standard output and every file it wrote, after the
//! masks), and the rest of its case is skipped. In `highs_cli_instances_match`
//! no run may leave the domain; the edges name the reason they expect.
//!
//! **Threads and time** (the rules of stage 8c): the option files set
//! `threads = 1` and `timeless_log = on`; time limits are 0, 1000 or
//! infinite, which the clock does not decide on these models.

mod harness;

use harness::{n, COUNTING, MASKED};
use highs_oracle::dump::first_diff;
use highs_oracle::{Gen, COMMIT, VARIANT};
use highs_rust::io::filereader::{Filereader, FilereaderRetcode};
use highs_rust::lp_data::hconst::HighsVarType;
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::model::highs_model::HighsModel;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------
// The two programs

struct Bins {
    reference: PathBuf,
    ref_lib: PathBuf,
    port: PathBuf,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

static BINS: OnceLock<Bins> = OnceLock::new();

fn bins() -> &'static Bins {
    BINS.get_or_init(|| {
        let root = root();
        let reference = root.join(format!("reference/install-{VARIANT}/bin/highs"));
        let ref_lib = root.join(format!("reference/install-{VARIANT}/lib"));
        assert!(reference.exists(), "{} not found (tools/build_reference.sh)", reference.display());
        let port = match std::env::var("HIGHS_CLI_PORT_BIN") {
            Ok(p) => PathBuf::from(p),
            Err(_) => build_port(&root),
        };
        let b = Bins { reference, ref_lib, port };
        // Both must be the pinned version
        let check = |bin: &Path| {
            let out = Command::new(bin).arg("--version").env("LD_LIBRARY_PATH", &b.ref_lib).output().unwrap();
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        let (rv, pv) = (check(&b.reference), check(&b.port));
        assert!(rv.contains(&COMMIT[..10]), "reference version: {rv}");
        assert_eq!(rv, pv, "--version differs");
        b
    })
}

/// Builds the port's binary with this test binary's features; returns the
/// executable's path from cargo's JSON messages.
fn build_port(root: &Path) -> PathBuf {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let mut features: Vec<&str> = Vec::new();
    if cfg!(feature = "highsint64") {
        features.push("highs-cli/highsint64");
    }
    if cfg!(feature = "zlib") {
        features.push("highs-cli/zlib");
    }
    let mut cmd = Command::new(cargo);
    cmd.current_dir(root)
        .args(["build", "-p", "highs-cli", "--bin", "highs", "--profile", "test", "--message-format=json-render-diagnostics"]);
    if !features.is_empty() {
        cmd.arg("--features").arg(features.join(","));
    }
    let out = cmd.stderr(Stdio::inherit()).output().expect("cargo build -p highs-cli");
    assert!(out.status.success(), "cargo build -p highs-cli failed");
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if line.contains("\"reason\":\"compiler-artifact\"") && line.contains("\"name\":\"highs\"") {
            if let Some(k) = line.find("\"executable\":\"") {
                let rest = &line[k + 14..];
                let end = rest.find('"').unwrap();
                return PathBuf::from(&rest[..end]);
            }
        }
    }
    panic!("no executable for highs-cli in cargo's output");
}

/// The time limit per process (seconds): `HIGHS_ORACLE_CLI_TIMEOUT`, else
/// 600.
fn process_limit() -> Duration {
    Duration::from_secs(std::env::var("HIGHS_ORACLE_CLI_TIMEOUT").ok().and_then(|s| s.parse().ok()).unwrap_or(600))
}

/// One process: exit code (`None` for a signal), whether it was killed at
/// the time limit, standard output and error.
struct Proc {
    code: Option<i32>,
    timed_out: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn run_proc(bin: &Path, lib: &Path, cwd: &Path, io: &Path, args: &[String]) -> Proc {
    use std::os::unix::process::ExitStatusExt;
    let out_path = io.join("stdout");
    let err_path = io.join("stderr");
    let mut child = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .env("LD_LIBRARY_PATH", lib)
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(&out_path).unwrap())
        .stderr(std::fs::File::create(&err_path).unwrap())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {}: {e}", bin.display()));
    let start = Instant::now();
    let limit = process_limit();
    let mut sleep = Duration::from_millis(1);
    let (status, timed_out) = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break (s, false);
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            break (child.wait().unwrap(), true);
        }
        std::thread::sleep(sleep);
        sleep = (sleep * 2).min(Duration::from_millis(50));
    };
    let _ = status.signal();
    Proc { code: status.code(), timed_out, stdout: std::fs::read(&out_path).unwrap(), stderr: std::fs::read(&err_path).unwrap() }
}

// ---------------------------------------------------------------------
// Masks and comparison

/// Masks the reference's and the port's text (the reference's side counted).
fn masked(cpp: &[u8], rust: &[u8]) -> (Vec<u8>, Vec<u8>) {
    COUNTING.with(|c| c.set(true));
    let a = harness::mask_text(cpp);
    COUNTING.with(|c| c.set(false));
    let b = harness::mask_text(rust);
    (a, b)
}

/// Every regular file under `dir`, by path relative to it.
fn files_in(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd {
            let e = e.unwrap();
            let p = e.path();
            let t = e.file_type().unwrap();
            if t.is_dir() {
                walk(base, &p, out);
            } else {
                let rel = p.strip_prefix(base).unwrap().to_string_lossy().into_owned();
                out.insert(rel, std::fs::read(&p).unwrap_or_default());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

/// What a test counts.
#[derive(Default)]
struct Tally {
    cases: u64,
    models: u64,
    /// Process pairs run (each side once).
    processes: u64,
    /// Process pairs compared in full.
    compared: u64,
    /// File versions compared in full (a file counts again when a later
    /// process rewrote it).
    files: u64,
    exit_codes: BTreeMap<i32, u64>,
    /// Port processes outside the ported domain, by exit code and reason.
    outside: BTreeMap<String, u64>,
    /// Of those, prefixes of the reference's output checked (texts).
    prefix_checked: u64,
    /// Processes of a case not run after it left the domain.
    skipped: u64,
    /// Reference processes that crashed or hung, by rule.
    hazards: BTreeMap<String, u64>,
    /// Other observations, counted.
    notes: BTreeMap<String, u64>,
}

impl Tally {
    fn report(&self, what: &str) {
        eprintln!(
            "[{VARIANT} {}] {what}: {} cases ({} models); {} process pairs run, {} compared in full; {} file versions compared",
            &COMMIT[..10],
            self.cases,
            self.models,
            self.processes,
            self.compared,
            self.files
        );
        let codes: Vec<String> = self.exit_codes.iter().map(|(k, v)| format!("{k}: {v}")).collect();
        eprintln!("    exit codes (compared processes): {}", codes.join(", "));
        if !self.outside.is_empty() {
            eprintln!(
                "    outside the ported domain: {} processes ({} texts checked as prefixes of the reference's; {} later processes skipped)",
                self.outside.values().sum::<u64>(),
                self.prefix_checked,
                self.skipped
            );
            for (k, v) in &self.outside {
                eprintln!("      {v:5}  {k}");
            }
        }
        for (k, v) in &self.hazards {
            eprintln!("    reference outside its domain: {v:5}  {k}");
        }
        for (k, v) in &self.notes {
            eprintln!("    {v:5}  {k}");
        }
        let (total, list) = MASKED.with(|m| {
            let m = m.borrow();
            (m.values().sum::<u64>(), m.iter().map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>())
        });
        eprintln!("    wall-clock fields masked (reference side): {total}{}", if list.is_empty() { String::new() } else { format!(" ({})", list.join("; ")) });
    }
}

/// What a case allows outside the ported domain: substrings of the port's
/// message (exit code 2, 3 or 4), and of the reason the reference may crash
/// or hang (a hazard with its upstream source).
#[derive(Default, Clone)]
struct Allow {
    outside: Vec<&'static str>,
    reference_hazard: Option<&'static str>,
    /// Lines whose rest after this prefix is masked on both sides (a
    /// hazard: text that depends on the installation, not on the port).
    line_masks: Vec<(&'static [u8], &'static str)>,
}

/// H20: without HiPO, the `solver = hipo` message names the features that
/// the extras library could not provide, which depends on where it is
/// installed and found (`HighsOptions.cpp`, the HiPO check of `solver`).
const H20_MASK: (&[u8], &str) = (
    b"ERROR:   The HiPO solver was requested via the \"solver\" option. The following features are unavailable: ",
    "H20: the unavailable HiPO features (installation-dependent)",
);

/// Masks the rest of each line that starts with one of `masks`; counts on
/// the reference's side into `notes`.
fn mask_lines(d: &[u8], masks: &[(&'static [u8], &'static str)], notes: Option<&mut BTreeMap<String, u64>>) -> Vec<u8> {
    if masks.is_empty() {
        return d.to_vec();
    }
    let mut notes = notes;
    let mut out = Vec::with_capacity(d.len());
    for line in d.split_inclusive(|&c| c == b'\n') {
        match masks.iter().find(|(p, _)| line.starts_with(p)) {
            Some((p, rule)) => {
                out.extend_from_slice(p);
                out.extend_from_slice(b"#\n");
                if let Some(n) = notes.as_deref_mut() {
                    *n.entry(format!("line masked by rule {rule}")).or_insert(0) += 1;
                }
            }
            None => out.extend_from_slice(line),
        }
    }
    out
}

/// One case: a directory per side, processes run in it in order.
struct Case<'t> {
    t: &'t mut Tally,
    label: String,
    dir: PathBuf,
    allow: Allow,
    /// The case left the domain: no more processes and no file comparison.
    diverged: bool,
    /// The file versions compared so far.
    seen: BTreeMap<String, Vec<u8>>,
    /// The files the case wrote itself (compared, not counted).
    inputs: Vec<String>,
    keep: bool,
}

static CASE_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl<'t> Case<'t> {
    fn new(t: &'t mut Tally, label: impl Into<String>) -> Self {
        let k = CASE_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("highs8f-cli-{}-{k}", std::process::id()));
        for s in ["ref", "port", "ref-io", "port-io"] {
            std::fs::create_dir_all(dir.join(s)).unwrap();
        }
        t.cases += 1;
        Case { t, label: label.into(), dir, allow: Allow::default(), diverged: false, seen: BTreeMap::new(), inputs: Vec::new(), keep: false }
    }

    fn allow(mut self, a: Allow) -> Self {
        self.allow = a;
        self
    }

    fn side(&self, s: &str) -> PathBuf {
        self.dir.join(s)
    }

    /// Writes a file into both directories.
    fn file(&mut self, rel: &str, bytes: &[u8]) {
        self.inputs.push(rel.to_string());
        for s in ["ref", "port"] {
            let p = self.side(s).join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(p, bytes).unwrap();
        }
    }

    /// Whether a file exists on both sides.
    fn exists(&self, rel: &str) -> bool {
        self.side("ref").join(rel).exists() && self.side("port").join(rel).exists()
    }

    /// `masked` after the case's line masks.
    fn masked(&mut self, cpp: &[u8], rust: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let masks = self.allow.line_masks.clone();
        let a = mask_lines(cpp, &masks, Some(&mut self.t.notes));
        let b = mask_lines(rust, &masks, None);
        masked(&a, &b)
    }

    fn fail(&mut self, msg: String) -> ! {
        self.keep = std::env::var("HIGHS_ORACLE_KEEP").is_ok();
        panic!("{}: {msg}{}", self.label, if self.keep { format!(" (kept in {})", self.dir.display()) } else { String::new() });
    }

    /// Runs one command line on both sides and compares. Returns the common
    /// exit code, or `None` when the process was not compared.
    fn run(&mut self, args: &[&str]) -> Option<i32> {
        if self.diverged {
            self.t.skipped += 1;
            return None;
        }
        let b = bins();
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let r = run_proc(&b.reference, &b.ref_lib, &self.side("ref"), &self.side("ref-io"), &args);
        let p = run_proc(&b.port, &b.ref_lib, &self.side("port"), &self.side("port-io"), &args);
        self.t.processes += 1;
        let line = format!("highs {}", args.join(" "));
        if r.timed_out || r.code.is_none() {
            match self.allow.reference_hazard {
                Some(h) => {
                    let what = if r.timed_out { "hung" } else { "crashed" };
                    *self.t.hazards.entry(format!("{h} (reference {what})")).or_insert(0) += 1;
                    self.diverged = true;
                    return None;
                }
                None => self.fail(format!(
                    "the reference {} on `{line}`; port exit {:?}\n--- reference stdout:\n{}",
                    if r.timed_out { "hung" } else { "crashed" },
                    p.code,
                    String::from_utf8_lossy(&r.stdout)
                )),
            }
        }
        if p.timed_out || p.code.is_none() {
            self.fail(format!("the port {} on `{line}`", if p.timed_out { "hung" } else { "crashed" }));
        }
        let pc = p.code.unwrap();
        if matches!(pc, 2..=4) {
            let reason = String::from_utf8_lossy(&p.stderr).trim_end().replace('\n', " | ");
            if !self.allow.outside.iter().any(|a| reason.contains(a)) {
                self.fail(format!(
                    "the port left the ported domain on `{line}` (exit {pc}): {reason}\n--- port stdout:\n{}",
                    String::from_utf8_lossy(&p.stdout)
                ));
            }
            *self.t.outside.entry(format!("exit {pc}: {reason} (reference exit {})", r.code.unwrap())).or_insert(0) += 1;
            if pc != 2 {
                // What the port printed must be what the reference printed first
                let (a, b) = self.masked(&r.stdout, &p.stdout);
                if !a.starts_with(&b) {
                    self.fail(format!("stdout of `{line}` is not a prefix of the reference's:{}", first_diff(&a, &b)));
                }
                self.t.prefix_checked += 1;
                let (rf, pf) = (files_in(&self.side("ref")), files_in(&self.side("port")));
                for (name, pb) in &pf {
                    let Some(rb) = rf.get(name) else { self.fail(format!("`{line}`: the port wrote {name}, the reference did not")) };
                    let (a, b) = self.masked(rb, pb);
                    if !a.starts_with(&b) {
                        self.fail(format!("`{line}`: {name} is not a prefix of the reference's:{}", first_diff(&a, &b)));
                    }
                    self.t.prefix_checked += 1;
                }
            }
            self.diverged = true;
            return None;
        }
        let rc = r.code.unwrap();
        if rc != pc {
            self.fail(format!(
                "exit code of `{line}`: reference {rc}, port {pc}\n--- reference stdout:\n{}\n--- port stdout:\n{}\n--- port stderr:\n{}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&p.stdout),
                String::from_utf8_lossy(&p.stderr)
            ));
        }
        for (what, x, y) in [("stdout", &r.stdout, &p.stdout), ("stderr", &r.stderr, &p.stderr)] {
            let (a, b) = self.masked(x, y);
            if a != b {
                if std::env::var("HIGHS_ORACLE_SHOW_DUMPS").is_ok() {
                    eprintln!("--- C++ {what}:\n{}\n--- Rust {what}:\n{}", String::from_utf8_lossy(&a), String::from_utf8_lossy(&b));
                }
                self.fail(format!("{what} of `{line}` differs:{}", first_diff(&a, &b)));
            }
        }
        self.compare_files(&line);
        if std::env::var("HIGHS_ORACLE_TRACE").is_ok() {
            let last = String::from_utf8_lossy(&r.stdout).lines().filter(|l| !l.is_empty()).last().unwrap_or("").to_string();
            eprintln!("    [{rc}] {}: {line}\n        last line: {last}", self.label);
        }
        self.t.compared += 1;
        *self.t.exit_codes.entry(rc).or_insert(0) += 1;
        Some(rc)
    }

    /// Compares every file of the two directories (names and contents).
    fn compare_files(&mut self, line: &str) {
        let (rf, pf) = (files_in(&self.side("ref")), files_in(&self.side("port")));
        let rn: Vec<&String> = rf.keys().collect();
        let pn: Vec<&String> = pf.keys().collect();
        if rn != pn {
            self.fail(format!("after `{line}`: files differ: reference {rn:?}, port {pn:?}"));
        }
        for (name, rb) in &rf {
            let pb = &pf[name];
            if self.seen.get(name) == Some(rb) && rb == pb {
                continue;
            }
            let (a, b) = self.masked(rb, pb);
            if a != b {
                if std::env::var("HIGHS_ORACLE_SHOW_DUMPS").is_ok() {
                    eprintln!("--- C++ {name}:\n{}\n--- Rust {name}:\n{}", String::from_utf8_lossy(&a), String::from_utf8_lossy(&b));
                }
                self.fail(format!("after `{line}`: file {name} differs:{}", first_diff(&a, &b)));
            }
            self.seen.insert(name.clone(), rb.clone());
            if !self.inputs.contains(name) {
                self.t.files += 1;
            }
        }
    }
}

impl Drop for Case<'_> {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

// ---------------------------------------------------------------------
// The instance models

fn instances_dir() -> PathBuf {
    root().join("upstream/HiGHS/check/instances")
}

/// The kind of a model (read with the port) and its size (columns plus
/// rows).
fn instance_kind(path: &str) -> (&'static str, i64) {
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, path.as_bytes()) else {
        return ("unread", 0);
    };
    let mut model = HighsModel::default();
    let r = reader.read_model_from_file(&quiet, path.as_bytes(), &mut model);
    if r != FilereaderRetcode::Ok && r != FilereaderRetcode::Warning {
        return ("unread", 0);
    }
    let lp = &model.lp_;
    let kind = if model.hessian_.dim_ > 0 {
        "QP"
    } else if lp.integrality_.iter().any(|&v| v != HighsVarType::Continuous) {
        "MIP"
    } else {
        "LP"
    };
    (kind, (lp.num_col_ + lp.num_row_) as i64)
}

/// Whether the free-format MPS reader hands the file to the fixed-format
/// reader: then the instance is outside the reader's domain (H21, H23: the
/// fixed-format reader of the original prints a line through a garbage
/// pointer for some instances; the stage 8b and 8c gates reject them too).
fn uses_fixed_mps_reader(path: &str) -> bool {
    if !path.to_ascii_lowercase().ends_with(".mps") {
        return false;
    }
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let mut reader = highs_rust::io::hmps_ff::HMpsFF::new(&quiet.log_options);
    let mut model = HighsModel::new();
    reader.load_problem(path.as_bytes(), &mut model) == highs_rust::io::hmps_ff::FreeFormatParserReturnCode::FixedFormat
}

/// The pure LPs of `check/instances` (absolute paths, sizes); the counted
/// exclusions are printed.
fn instance_lps() -> Vec<(String, i64)> {
    let mut paths: Vec<String> =
        std::fs::read_dir(instances_dir()).unwrap().map(|e| e.unwrap().path().to_str().unwrap().to_string()).collect();
    paths.sort();
    let mut kinds: BTreeMap<&str, u64> = BTreeMap::new();
    let mut fixed = Vec::new();
    let mut v = Vec::new();
    for p in paths {
        let (kind, size) = instance_kind(&p);
        *kinds.entry(kind).or_insert(0) += 1;
        if kind != "LP" {
            continue;
        }
        if uses_fixed_mps_reader(&p) {
            fixed.push(p.rsplit('/').next().unwrap().to_string());
            continue;
        }
        v.push((p, size));
    }
    eprintln!(
        "    instance files by kind: {kinds:?}; LPs excluded by rule H21/H23 (fixed-format MPS reader): {} ({})",
        fixed.len(),
        fixed.join(", ")
    );
    v
}

fn pick<T: Copy>(g: &mut Gen, v: &[T]) -> T {
    v[g.below(v.len() as u64) as usize]
}

/// `--name value` or `--name=value`.
fn opt(g: &mut Gen, args: &mut Vec<String>, name: &str, value: &str) {
    if g.coin(50) {
        args.push(format!("--{name}={value}"));
    } else {
        args.push(format!("--{name}"));
        args.push(value.to_string());
    }
}

fn model_arg(g: &mut Gen, args: &mut Vec<String>, model: &str) {
    if g.coin(70) {
        args.push(model.to_string());
    } else {
        opt(g, args, "model_file", model);
    }
}

/// The options file of an instance case: presolve off and one thread
/// (possibly overridden from the command line, which `loadOptions` applies
/// after the file), the simplex with a serial strategy, `timeless_log`.
fn instance_options(g: &mut Gen, strategy: i64, style: i64, presolve_on_cmd: bool, threads_on_cmd: bool) -> String {
    let mut o = String::new();
    o += "# stage 8f gate\n";
    // The command line overrides these when it sets them
    o += if presolve_on_cmd { "presolve = on\n" } else { "presolve = off\n" };
    o += if threads_on_cmd { "threads = 0\n" } else { "threads = 1\n" };
    if g.coin(50) {
        o += "solver = simplex\n";
    }
    o += &format!("simplex_strategy = {strategy}\n");
    o += "timeless_log = on\n";
    o += &format!("write_solution_style = {style}\n");
    if g.coin(20) {
        o += &format!("simplex_scale_strategy = {}\n", pick(g, &[0, 1, 2, 3, 4]));
    }
    o
}

/// One case on an instance LP: a solve that writes a solution, a basis and
/// possibly the model; a warm start from that basis; a run that reads the
/// solution; a solve of the written model.
fn instance_case(t: &mut Tally, g: &mut Gen, model: &str, set: u64) {
    let strategy = [0, 1, 4][(set % 3) as usize];
    let style = [0, 1, 2, 3, 4, -1][(set % 6) as usize];
    let presolve_on_cmd = g.coin(40);
    let threads_on_cmd = g.coin(40);
    let name = model.rsplit('/').next().unwrap();
    let mut c = Case::new(t, format!("instance {name} set {set} (strategy {strategy}, style {style})"));
    let options = instance_options(g, strategy, style, presolve_on_cmd, threads_on_cmd);
    c.file("o.set", options.as_bytes());
    // The warm start writes its solution in a style that can be read back
    // (raw or sparse)
    let style2 = pick(g, &[0, 4]);
    let options2 = options.replace(&format!("write_solution_style = {style}\n"), &format!("write_solution_style = {style2}\n"));
    c.file("o2.set", options2.as_bytes());
    let common = |g: &mut Gen, args: &mut Vec<String>, options_file: &str| {
        opt(g, args, "options_file", options_file);
        if presolve_on_cmd {
            opt(g, args, "presolve", "off");
        }
        if threads_on_cmd {
            opt(g, args, "threads", "1");
        }
        if !options.contains("solver = simplex") {
            opt(g, args, "solver", "simplex");
        }
        if g.coin(20) {
            let v = pick(g, &["off", "choose"]);
            opt(g, args, "parallel", v);
        }
        if g.coin(20) {
            let v = pick(g, &["on", "off", "choose"]);
            opt(g, args, "run_crossover", v);
        }
        if g.coin(20) {
            let seed = pick(g, &["0", "1", "7", "123456"]);
            opt(g, args, "random_seed", seed);
        }
        if g.coin(20) {
            let v = pick(g, &["1000", "inf", "1e3"]);
            opt(g, args, "time_limit", v);
        }
    };
    // 1: solve, write solution, basis and maybe the model
    let mut args = Vec::new();
    common(g, &mut args, "o.set");
    opt(g, &mut args, "solution_file", "s.sol");
    opt(g, &mut args, "write_basis_file", "b.bas");
    if g.coin(50) {
        opt(g, &mut args, "ranging", "on");
    }
    let written = pick(g, &["", "m.mps", "m.lp"]);
    if !written.is_empty() {
        opt(g, &mut args, "write_model_file", written);
    }
    model_arg(g, &mut args, model);
    let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    c.run(&a);
    // 2: from the basis
    if c.exists("b.bas") {
        let mut args = Vec::new();
        common(g, &mut args, "o2.set");
        opt(g, &mut args, "read_basis_file", "b.bas");
        opt(g, &mut args, "solution_file", "s2.sol");
        model_arg(g, &mut args, model);
        let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        c.run(&a);
    }
    // 3: reading a solution (of run 2 if there is one, else of run 1 if
    // its style can be read)
    let read = if c.exists("s2.sol") { "s2.sol" } else if style == 0 || style == 4 { "s.sol" } else { "" };
    if !read.is_empty() && c.exists(read) {
        let mut args = Vec::new();
        common(g, &mut args, "o.set");
        opt(g, &mut args, "read_solution_file", read);
        if g.coin(50) {
            opt(g, &mut args, "write_basis_file", "b3.bas");
        }
        model_arg(g, &mut args, model);
        let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        c.run(&a);
    }
    // 4: the written model
    if !written.is_empty() && c.exists(written) {
        let mut args = Vec::new();
        common(g, &mut args, "o.set");
        opt(g, &mut args, "solution_file", "s4.sol");
        model_arg(g, &mut args, written);
        let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        c.run(&a);
    }
}

/// Every pure LP of `check/instances` with several option sets.
#[test]
fn highs_cli_instances_match() {
    let mut t = Tally::default();
    let lps = instance_lps();
    t.models = lps.len() as u64;
    let mut g = Gen::new(0x8f8f_0001);
    let mut set = 0u64;
    for _round in 0..n(1) {
        for (k, (path, size)) in lps.iter().enumerate() {
            // Two option sets per round, one for the large models
            let sets = if *size > 3000 { 1 } else { 2 };
            for s in 0..sets {
                instance_case(&mut t, &mut g, path, set + s + k as u64);
            }
        }
        set += 2;
    }
    t.report("highs CLI on the instance LPs");
}

// ---------------------------------------------------------------------
// Edges

const INFEASIBLE_LP: &[u8] = b"Minimize\n obj: x + y\nSubject To\n c1: x + y >= 4\n c2: x + y <= 2\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\nEnd\n";
const UNBOUNDED_LP: &[u8] = b"Maximize\n obj: x + y\nSubject To\n c1: x - y <= 1\nEnd\n";
const SMALL_LP: &[u8] = b"Minimize\n obj: x + 2 y\nSubject To\n c1: x + y >= 1\n c2: x - y <= 3\nBounds\n 0 <= x <= 4\n y <= 5\nEnd\n";
const EMPTY_MPS: &[u8] = b"NAME empty\nROWS\n N obj\nCOLUMNS\nRHS\nENDATA\n";
const BAD_MPS: &[u8] = b"NAME bad\nROWS\n N obj\n L c1\nCOLUMNS\n x obj one\nRHS\nENDATA\n";
const BRACKET_NAMES_MPS: &[u8] = b"NAME brackets\nROWS\n N obj\n G c-1\nCOLUMNS\n x[1] obj 1 c-1 1\n x[2] obj 2 c-1 1\nRHS\n rhs c-1 1\nENDATA\n";
const INFINITE_COST_MPS: &[u8] = b"NAME infcost\nROWS\n N obj\n G c1\nCOLUMNS\n x obj 1e+25 c1 1\n y obj 1 c1 1\nRHS\n rhs c1 1\nBOUNDS\n UP bnd x 4\nENDATA\n";
const INCONSISTENT_LP: &[u8] = b"Minimize\n obj: x + y\nSubject To\n c1: x + y >= 1\nBounds\n 5 <= x <= 2\nEnd\n";
const BAD_LP: &[u8] = b"Minimize\n obj: x +\nSubject To\n c1: >= <= 4\nEnd\n";

fn inst(name: &str) -> String {
    instances_dir().join(name).to_str().unwrap().to_string()
}

fn outside(reasons: &[&'static str]) -> Allow {
    Allow { outside: reasons.to_vec(), ..Allow::default() }
}

/// The base options file of the edges.
const BASE: &str = "presolve = off\nthreads = 1\ntimeless_log = on\n";

/// One process pair in a fresh case.
fn edge(t: &mut Tally, label: &str, files: &[(&str, &[u8])], allow: Allow, args: &[&str]) -> Option<i32> {
    let mut c = Case::new(t, label).allow(allow);
    for (n, b) in files {
        c.file(n, b);
    }
    c.run(args)
}

#[test]
fn highs_cli_forcing_rows_match() {
    let mut t = Tally::default();
    let lp = b"Minimize\n obj: x - y + z - w\nSubject To\n a: x + y + z >= 6\n b: x + w <= 5\nBounds\n 0 <= x <= 2\n 0 <= y <= 2\n 0 <= z <= 2\n 0 <= w <= 10\nEnd\n";
    for (mode, limit) in [("choose", -1), ("on", 1), ("on", -1)] {
        let options = format!(
            "threads = 1\ntimeless_log = on\npresolve = {mode}\npresolve_rule_logging = on\npresolve_reduction_limit = {limit}\n"
        );
        assert_eq!(
            edge(
                &mut t,
                "forcing row and dependent singleton",
                &[("forcing.lp", lp), ("o.set", options.as_bytes())],
                Allow::default(),
                &["--options_file", "o.set", "--solution_file", "s.sol", "--write_basis_file", "b.bas", "forcing.lp"],
            ),
            Some(0)
        );
    }
}

#[test]
fn highs_cli_implied_row_prefixes_match() {
    let mut t = Tally::default();
    let forward = b"Minimize\n obj: - x + y + z\nSubject To\n a: x + y <= 4\n b: x + z <= 14\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n";
    let changed = b"Minimize\n obj: - x - 2 y - 3 u - 4 v + z + q1 + q2 + q3 + q4\nSubject To\n a: x + y <= 9\n b: u + v <= 10\n c: x + u + z <= 4\n d: y + v + z <= 5\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= u <= 10\n 0 <= v <= 10\n 0 <= z <= 10\n q1 = 1\n q2 = 1\n q3 = 1\n q4 = 1\nEnd\n";
    let dual_fixing = 1 << highs_rust::lp_data::hconst::K_PRESOLVE_RULE_DUAL_FIXING;
    for (model, limit, mask) in [(forward.as_slice(), 1, 0), (changed.as_slice(), 5, dual_fixing)] {
        let options = format!(
            "threads = 1\ntimeless_log = on\npresolve = choose\npresolve_rule_logging = on\npresolve_reduction_limit = {limit}\npresolve_rule_off = {mask}\n"
        );
        assert_eq!(
            edge(
                &mut t,
                "implied-bound row prefix",
                &[("implied.lp", model), ("o.set", options.as_bytes())],
                Allow::default(),
                &["--options_file", "o.set", "--solution_file", "s.sol", "--write_basis_file", "b.bas", "implied.lp"],
            ),
            Some(0)
        );
    }
}

#[test]
fn highs_cli_linked_doubletons_match() {
    let mut t = Tally::default();
    let lp = b"Maximize\n obj: 2 x - y + z\nSubject To\n a: x - 3 y = 1\n b: y + z = 5\n c: x + z = 9\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n";
    let afiro = inst("afiro.mps");
    for (model, limit) in [("chain.lp", -1), ("chain.lp", 2), (afiro.as_str(), 3)] {
        let options = format!(
            "threads = 1\ntimeless_log = on\npresolve = choose\npresolve_rule_logging = on\npresolve_reduction_limit = {limit}\n"
        );
        assert_eq!(
            edge(
                &mut t,
                "linked and later doubletons",
                &[("chain.lp", lp), ("o.set", options.as_bytes())],
                Allow::default(),
                &["--options_file", "o.set", "--solution_file", "s.sol", "--write_basis_file", "b.bas", model],
            ),
            Some(0)
        );
    }
}

#[test]
fn highs_cli_edges_match() {
    let mut t = Tally::default();
    let afiro = inst("afiro.mps");
    let adlittle = inst("adlittle.mps");
    let base: (&str, &[u8]) = ("o.set", BASE.as_bytes());
    let none = Allow::default();

    // The command line itself
    assert_eq!(edge(&mut t, "no arguments", &[], none.clone(), &[]), Some(255));
    assert_eq!(edge(&mut t, "--version", &[], none.clone(), &["--version"]), Some(0));
    assert_eq!(edge(&mut t, "-v", &[], none.clone(), &["-v"]), Some(0));
    assert_eq!(edge(&mut t, "--notice", &[], none.clone(), &["--notice"]), Some(0));
    edge(&mut t, "-v --notice", &[], none.clone(), &["-v", "--notice", &afiro]);
    edge(&mut t, "version with a model", &[], none.clone(), &["--version", &afiro]);
    edge(&mut t, "version with options", &[base], none.clone(), &["--options_file", "o.set", "-v"]);
    edge(&mut t, "only options", &[base], none.clone(), &["--options_file=o.set"]);
    edge(&mut t, "only options and flags", &[base], none.clone(), &["--options_file", "o.set", "--presolve", "off"]);

    // Model files
    assert_eq!(edge(&mut t, "model does not exist", &[], none.clone(), &["nope.mps"]), Some(105));
    edge(&mut t, "--model_file does not exist", &[], none.clone(), &["--model_file", "nope.lp"]);
    edge(&mut t, "--model_file= does not exist", &[], none.clone(), &["--model_file=nope.lp"]);
    edge(&mut t, "model is a directory", &[("sub/x", b"x")], none.clone(), &["sub"]);
    edge(&mut t, "nonexistent model and options", &[], none.clone(), &["--options_file", "nope.set", "nope.mps"]);
    edge(&mut t, "malformed mps", &[base, ("bad.mps", BAD_MPS)], none.clone(), &["--options_file", "o.set", "bad.mps"]);
    edge(&mut t, "malformed lp", &[base, ("bad.lp", BAD_LP)], none.clone(), &["--options_file", "o.set", "bad.lp"]);
    edge(&mut t, "unknown extension", &[base], none.clone(), &["--options_file", "o.set", &inst("model.xyz")]);
    edge(&mut t, "empty file as model", &[base, ("e.mps", b"")], none.clone(), &["--options_file", "o.set", "e.mps"]);
    edge(&mut t, "empty lp file", &[base, ("e.lp", b"")], none.clone(), &["--options_file", "o.set", "e.lp"]);

    // Options files
    edge(&mut t, "options file does not exist", &[], none.clone(), &["--options_file", "nope.set", &afiro]);
    edge(&mut t, "options file is a directory", &[("d/x", b"x")], none.clone(), &["--options_file", "d", &afiro]);
    edge(&mut t, "unknown option in file", &[("o.set", b"presolve = off\nbogus_option = 3\nthreads = 1\n")], none.clone(), &[
        "--options_file",
        "o.set",
        &afiro,
    ]);
    edge(&mut t, "invalid value in file", &[("o.set", b"presolve = sometimes\n")], none.clone(), &["--options_file", "o.set", &afiro]);
    edge(&mut t, "bad int in file", &[("o.set", b"threads = x\n")], none.clone(), &["--options_file", "o.set", &afiro]);
    edge(&mut t, "line without =", &[("o.set", b"presolve off\n")], none.clone(), &["--options_file", "o.set", &afiro]);
    edge(&mut t, "empty options file", &[("o.set", b"")], outside(&["highs::parallel"]), &["--options_file", "o.set", &afiro]);
    edge(&mut t, "comments only", &[("o.set", b"# nothing\n\n   \n")], outside(&["highs::parallel"]), &["--options_file", "o.set", &afiro]);
    edge(
        &mut t,
        "log file in file then an error",
        &[("o.set", b"log_file = my.log\nbogus = 1\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "log file in file",
        &[("o.set", b"presolve = off\nthreads = 1\ntimeless_log = on\nlog_file = my.log\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "empty log file name",
        &[("o.set", b"presolve = off\nthreads = 1\ntimeless_log = on\nlog_file = \"\"\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "output off",
        &[("o.set", b"presolve = off\nthreads = 1\noutput_flag = false\nsolution_file = s.sol\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "console off",
        &[("o.set", b"presolve = off\nthreads = 1\ntimeless_log = on\nlog_to_console = false\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "githash off and dev level",
        &[("o.set", b"presolve = off\nthreads = 1\ntimeless_log = on\nlog_githash = false\nlog_dev_level = 2\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "timeless log off (milliseconds)",
        &[("o.set", b"presolve = off\nthreads = 1\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(
        &mut t,
        "file options in the options file",
        &[(
            "o.set",
            b"presolve = off\nthreads = 1\ntimeless_log = on\nsolution_file = s.sol\nwrite_solution_to_file = true\nwrite_solution_style = 1\nwrite_basis_file = b.bas\nwrite_model_file = m.mps\nwrite_model_to_file = true\n",
        )],
        none.clone(),
        &["--options_file", "o.set", &adlittle],
    );
    edge(
        &mut t,
        "solution printed to stdout",
        &[("o.set", b"presolve = off\nthreads = 1\ntimeless_log = on\nwrite_solution_to_file = true\nwrite_solution_style = 1\n")],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );

    // Each command-line option, valid and invalid
    let main_presolve_stub = outside(&["HPresolve main LP passes"]);
    for v in ["off", "on", "choose", "sometimes", "OFF"] {
        let a = if v == "on" || v == "choose" { main_presolve_stub.clone() } else { none.clone() };
        edge(&mut t, &format!("--presolve {v}"), &[base], a, &["--options_file", "o.set", "--presolve", v, &afiro]);
    }
    for v in ["simplex", "choose", "ipm", "ipx", "hipo", "pdlp", "qpasm", "bogus"] {
        let mut a = outside(&["(Phase 10)", "(Phase 12)", "(Phase 13)", "(Phase 14)"]);
        a.line_masks.push(H20_MASK);
        edge(&mut t, &format!("--solver {v}"), &[base], a, &["--options_file", "o.set", &format!("--solver={v}"), &afiro]);
    }
    for v in ["off", "on", "choose", "bogus"] {
        edge(&mut t, &format!("--parallel {v}"), &[base], outside(&["highs::parallel"]), &[
            "--options_file",
            "o.set",
            "--parallel",
            v,
            &afiro,
        ]);
    }
    for v in ["1", "0", "-1", "2", "x", "1.5", "+1", "true", "99999999999", "2147483648"] {
        edge(&mut t, &format!("--threads {v}"), &[base], outside(&["highs::parallel"]), &[
            "--options_file",
            "o.set",
            "--threads",
            v,
            &afiro,
        ]);
    }
    for v in ["on", "off", "choose", "bogus"] {
        edge(&mut t, &format!("--run_crossover {v}"), &[base], none.clone(), &["--options_file", "o.set", "--run_crossover", v, &afiro]);
    }
    for v in ["0", "1000", "-1", "abc", "inf", "-inf", "Infinity", "2.5", "1e3", "-0"] {
        edge(&mut t, &format!("--time_limit {v}"), &[base], none.clone(), &[
            "--options_file",
            "o.set",
            &format!("--time_limit={v}"),
            &adlittle,
        ]);
    }
    for v in ["0", "5", "-5", "x", "2147483647", "2147483648", "true"] {
        edge(&mut t, &format!("--random_seed {v}"), &[base], none.clone(), &["--options_file", "o.set", "--random_seed", v, &afiro]);
    }
    for v in ["on", "off", "bogus", "true"] {
        edge(&mut t, &format!("--ranging {v}"), &[base], none.clone(), &[
            "--options_file",
            "o.set",
            "--ranging",
            v,
            "--solution_file",
            "s.sol",
            &afiro,
        ]);
    }
    for style in ["-1", "0", "1", "2", "3", "4", "5"] {
        let o = format!("{BASE}write_solution_style = {style}\nranging = on\n");
        edge(&mut t, &format!("solution style {style}"), &[("o.set", o.as_bytes())], none.clone(), &[
            "--options_file",
            "o.set",
            "--solution_file",
            "s.sol",
            &adlittle,
        ]);
    }
    for f in ["m.mps", "m.lp", "m.xyz", "m.mps.gz"] {
        edge(&mut t, &format!("--write_model_file {f}"), &[base], none.clone(), &[
            "--options_file",
            "o.set",
            "--write_model_file",
            f,
            &adlittle,
        ]);
    }
    // H67: names that the LP writer replaces: a warning, and run returns it
    // without solving
    edge(&mut t, "write_model_file with silly names", &[base], none.clone(), &[
        "--options_file",
        "o.set",
        "--write_model_file",
        "m.lp",
        &inst("silly-names.mps"),
    ]);
    assert_eq!(
        edge(&mut t, "H67: write_model_file with names replaced", &[base, ("br.mps", BRACKET_NAMES_MPS)], none.clone(), &[
            "--options_file",
            "o.set",
            "--write_model_file",
            "m.lp",
            "--solution_file",
            "s.sol",
            "br.mps",
        ]),
        Some(1)
    );
    edge(&mut t, "names that the MPS writer keeps", &[base, ("br.mps", BRACKET_NAMES_MPS)], none.clone(), &[
        "--options_file",
        "o.set",
        "--write_model_file",
        "m.mps",
        "br.mps",
    ]);
    {
        let mut c = Case::new(&mut t, "read files: basis and solution, valid and not");
        c.file("o.set", BASE.as_bytes());
        c.file("junk.bas", b"this is not a basis\n");
        c.file("junk.sol", b"this is not a solution\n");
        c.run(&["--options_file", "o.set", "--solution_file", "s.sol", "--write_basis_file", "b.bas", &afiro]);
        c.run(&["--options_file", "o.set", "--read_basis_file", "b.bas", &afiro]);
        c.run(&["--options_file", "o.set", "--read_solution_file", "s.sol", &afiro]);
        c.run(&["--options_file", "o.set", "--read_basis_file", "b.bas", &adlittle]);
        c.run(&["--options_file", "o.set", "--read_basis_file", "junk.bas", &afiro]);
        c.run(&["--options_file", "o.set", "--read_solution_file", "junk.sol", &afiro]);
        c.run(&["--options_file", "o.set", "--read_solution_file", "nope.sol", &afiro]);
        c.run(&["--options_file", "o.set", "--read_basis_file", "nope.bas", &afiro]);
        c.run(&["--options_file", "o.set", "--read_basis_file", "b.bas", "--read_solution_file", "s.sol", &afiro]);
    }
    // Output to a directory that does not exist
    edge(&mut t, "outputs into a missing directory", &[base], none.clone(), &[
        "--options_file",
        "o.set",
        "--solution_file",
        "nodir/s.sol",
        "--write_basis_file",
        "nodir/b.bas",
        "--write_model_file",
        "nodir/m.mps",
        &afiro,
    ]);
    edge(&mut t, "log file in a missing directory", &[("o.set", format!("{BASE}log_file = nodir/x.log\n").as_bytes())], none.clone(), &[
        "--options_file",
        "o.set",
        &afiro,
    ]);

    // Models: infeasible, unbounded, empty, small; time limit 0
    let infeasible: (&str, &[u8]) = ("inf.lp", INFEASIBLE_LP);
    let unbounded: (&str, &[u8]) = ("unb.lp", UNBOUNDED_LP);
    for strategy in ["0", "1", "4"] {
        let o = format!("{BASE}simplex_strategy = {strategy}\n");
        let os: (&str, &[u8]) = ("o.set", o.as_bytes());
        edge(&mut t, &format!("infeasible LP, strategy {strategy}"), &[os, infeasible], none.clone(), &[
            "--options_file",
            "o.set",
            "--solution_file",
            "s.sol",
            "--write_basis_file",
            "b.bas",
            "inf.lp",
        ]);
        edge(&mut t, &format!("unbounded LP, strategy {strategy}"), &[os, unbounded], none.clone(), &[
            "--options_file",
            "o.set",
            "--solution_file",
            "s.sol",
            "--ranging",
            "on",
            "unb.lp",
        ]);
    }
    edge(&mut t, "woodinfe", &[base], none.clone(), &["--options_file", "o.set", &inst("woodinfe.mps")]);
    edge(&mut t, "empty LP", &[base, ("e.mps", EMPTY_MPS)], none.clone(), &["--options_file", "o.set", "--solution_file", "s.sol", "e.mps"]);
    edge(&mut t, "empty LP, presolve on", &[base, ("e.mps", EMPTY_MPS)], none.clone(), &[
        "--options_file",
        "o.set",
        "--presolve",
        "on",
        "--solution_file",
        "s.sol",
        "e.mps",
    ]);
    edge(&mut t, "small LP", &[base, ("small.lp", SMALL_LP)], none.clone(), &[
        "--options_file",
        "o.set",
        "--solution_file",
        "s.sol",
        "--ranging",
        "on",
        "small.lp",
    ]);
    edge(&mut t, "time limit 0", &[base], none.clone(), &["--options_file", "o.set", "--time_limit", "0", "--solution_file", "s.sol", &adlittle]);
    edge(&mut t, "time limit 0 in file", &[("o.set", format!("{BASE}time_limit = 0\n").as_bytes())], none.clone(), &[
        "--options_file",
        "o.set",
        &afiro,
    ]);
    edge(&mut t, "iteration limit", &[("o.set", format!("{BASE}simplex_iteration_limit = 5\n").as_bytes())], none.clone(), &[
        "--options_file",
        "o.set",
        "--solution_file",
        "s.sol",
        &adlittle,
    ]);
    edge(&mut t, "presolve on, LP", &[base], none.clone(), &["--options_file", "o.set", "--presolve", "on", &afiro]);
    edge(&mut t, "write_presolved_model_file", &[("o.set", format!("{BASE}write_presolved_model_file = p.mps\n").as_bytes())], none.clone(), &[
        "--options_file",
        "o.set",
        &afiro,
    ]);
    edge(
        &mut t,
        "write_presolved_model_file, empty LP",
        &[("o.set", format!("{BASE}write_presolved_model_file = p.mps\n").as_bytes()), ("e.mps", EMPTY_MPS)],
        none.clone(),
        &["--options_file", "o.set", "e.mps"],
    );
    // Upstream finds the infeasibility in the presolve component (Phase 9)
    edge(
        &mut t,
        "presolved model of inconsistent bounds",
        &[("o.set", format!("{BASE}write_presolved_model_file = p.mps\n").as_bytes()), ("bb.lp", INCONSISTENT_LP)],
        none.clone(),
        &["--options_file", "o.set", "bb.lp"],
    );
    // presolve() returns an error before its component
    let presolved: (&str, &[u8]) = ("o.set", b"presolve = off\nthreads = 1\ntimeless_log = on\nwrite_presolved_model_file = p.mps\n");
    assert_eq!(edge(&mut t, "presolved model, infinite cost", &[presolved, ("ic.mps", INFINITE_COST_MPS)], none.clone(), &["--options_file", "o.set", "ic.mps"]), Some(255));
    assert_eq!(edge(&mut t, "presolved model of a QP", &[presolved], none.clone(), &["--options_file", "o.set", &inst("qjh.mps")]), Some(255));
    edge(&mut t, "infinite cost", &[base, ("ic.mps", INFINITE_COST_MPS)], none.clone(), &["--options_file", "o.set", "--solution_file", "s.sol", "ic.mps"]);
    // A time limit of 0 is no limit for runPresolve: the component runs
    edge(
        &mut t,
        "presolved model at time limit 0",
        &[("o.set", format!("{BASE}write_presolved_model_file = p.mps\n").as_bytes())],
        none.clone(),
        &["--options_file", "o.set", "--time_limit", "0", &afiro],
    );
    // 1e-300 is below any elapsed time: the MPS reader already stops
    // ("Error loading file"), so presolve's own timeout is not reached
    edge(
        &mut t,
        "presolved model at time limit 1e-300 (the reader stops)",
        &[("o.set", format!("{BASE}write_presolved_model_file = p.mps\ntime_limit = 1e-300\n").as_bytes())],
        none.clone(),
        &["--options_file", "o.set", &afiro],
    );
    edge(&mut t, "time limit 1e-300 (the reader stops)", &[("o.set", format!("{BASE}time_limit = 1e-300\n").as_bytes())], none.clone(), &[
        "--options_file",
        "o.set",
        "--solution_file",
        "s.sol",
        &afiro,
    ]);
    edge(&mut t, "inconsistent bounds", &[base, ("bb.lp", INCONSISTENT_LP)], none.clone(), &["--options_file", "o.set", "bb.lp"]);
    // A MIP and a QP: the port stops at the solver's stub
    let mip_qp = outside(&["(Phase 9)", "(Phase 10)", "(Phase 11)", "(Phase 12)", "(Phase 14)"]);
    for m in ["flugpl.mps", "small_mip.mps", "qjh.mps", "qptestnw.lp"] {
        edge(&mut t, &format!("{m} (outside)"), &[base], mip_qp.clone(), &["--options_file", "o.set", &inst(m)]);
    }
    edge(&mut t, "MIP solve_relaxation", &[("o.set", format!("{BASE}solve_relaxation = true\n").as_bytes())], none.clone(), &[
        "--options_file",
        "o.set",
        "--solution_file",
        "s.sol",
        &inst("flugpl.mps"),
    ]);

    // Command lines that the 8f parser leaves to Phase 15 (exit 2)
    let cli = outside(&["CLI11:"]);
    for args in [
        &["-h"][..],
        &["--help"],
        &["--bogus", "afiro.mps"],
        &["-x"],
        &["--presolve"],
        &["a.mps", "b.mps"],
        &["--model_file", "a.mps", "b.mps"],
        &["--model_file", "a.mps", "--model_file", "a.mps"],
        &["--presolve", "off", "--presolve", "on", "a.mps"],
        &["--threads", "010", "a.mps"],
        &["--time_limit", "0.1", "a.mps"],
        &["--", "a.mps"],
        &["--presolve="],
        &["-v", "-v"],
        &["--presolve", "--solver", "simplex", "a.mps"],
        &["--version=1"],
        &["--notice", "--notice"],
        &["--threads", " 1", "a.mps"],
        &["--time_limit", "0x1p3", "a.mps"],
        &["--model_file", ""],
    ] {
        edge(&mut t, &format!("not ported: {args:?}"), &[("a.mps", &std::fs::read(&afiro).unwrap()), ("b.mps", &std::fs::read(&afiro).unwrap())], cli.clone(), args);
    }
    t.report("highs CLI edges");
}

// ---------------------------------------------------------------------
// Default threads

/// Removes the lines that depend on the number of threads: the scheduler
/// line (`log_dev_level` 1) and the option the port's side sets.
fn without_thread_lines(d: &[u8]) -> (Vec<u8>, u64) {
    let mut out = Vec::new();
    let mut removed = 0;
    for line in d.split_inclusive(|&c| c == b'\n') {
        if line.starts_with(b"Scheduler initialized: ") || line == b"Set option threads to 1\n" {
            removed += 1;
            continue;
        }
        out.extend_from_slice(line);
    }
    (out, removed)
}

/// The reference with its default `threads = 0` (as many workers as cores)
/// against the port with `--threads 1`: identical apart from the scheduler
/// line and the option line, for the serial strategies. The port itself
/// with the default stops at the scheduler (exit 3, Phase 15).
#[test]
fn highs_cli_default_threads_documented() {
    let b = bins();
    let mut t = Tally::default();
    let models = ["afiro.mps", "adlittle.mps", "blending.mps", "sctest.mps", "e226.mps", "bandm.mps"];
    t.models = models.len() as u64;
    let mut removed_total = 0;
    let mut ref_files = 0;
    for m in models {
        for strategy in [0, 1, 4] {
            let path = inst(m);
            let o = format!("presolve = off\ntimeless_log = on\nlog_dev_level = 1\nsimplex_strategy = {strategy}\n");
            let args = ["--options_file", "o.set", "--solution_file", "s.sol", "--write_basis_file", "b.bas", path.as_str()];
            // The reference with the default threads, the port with one
            let mut c = Case::new(&mut t, format!("default threads: {m}, strategy {strategy}"));
            c.file("o.set", o.as_bytes());
            let a: Vec<String> = args.iter().map(|s| s.to_string()).collect();
            let r = run_proc(&b.reference, &b.ref_lib, &c.side("ref"), &c.side("ref-io"), &a);
            let mut a1 = a.clone();
            a1.insert(0, "1".to_string());
            a1.insert(0, "--threads".to_string());
            let p = run_proc(&b.port, &b.ref_lib, &c.side("port"), &c.side("port-io"), &a1);
            c.t.processes += 1;
            assert_eq!(r.code, p.code, "{m}: exit codes");
            let (rs, k1) = without_thread_lines(&r.stdout);
            let (ps, k2) = without_thread_lines(&p.stdout);
            assert_eq!(k1, 1, "{m}: the reference's scheduler line");
            assert_eq!(k2, 2, "{m}: the port's scheduler and option lines");
            removed_total += k1 + k2;
            let (x, y) = masked(&rs, &ps);
            assert!(x == y, "{m} strategy {strategy}: stdout differs:{}", first_diff(&x, &y));
            let (rf, pf) = (files_in(&c.side("ref")), files_in(&c.side("port")));
            assert_eq!(rf.keys().collect::<Vec<_>>(), pf.keys().collect::<Vec<_>>(), "{m}: files");
            for (name, rb) in &rf {
                let (rb2, _) = without_thread_lines(rb);
                let (pb2, _) = without_thread_lines(&pf[name]);
                let (x, y) = masked(&rb2, &pb2);
                assert!(x == y, "{m} strategy {strategy}: {name} differs:{}", first_diff(&x, &y));
                if name != "o.set" {
                    ref_files += 1;
                }
            }
            c.t.compared += 1;
            *c.t.exit_codes.entry(r.code.unwrap()).or_insert(0) += 1;
            c.t.files = ref_files;
            // The scheduler line of the reference names the worker count
            let sched = String::from_utf8_lossy(&r.stdout).lines().find(|l| l.starts_with("Scheduler initialized")).unwrap_or("").to_string();
            *c.t.notes.entry(format!("the reference's line: {sched}")).or_insert(0) += 1;
            drop(c);
            // The port with the default: the scheduler stub
            let mut c = Case::new(&mut t, format!("default threads, port: {m}, strategy {strategy}")).allow(outside(&["highs::parallel"]));
            c.file("o.set", o.as_bytes());
            c.run(&args);
        }
    }
    eprintln!("    lines removed (scheduler line, and the port's \"Set option threads to 1\"): {removed_total}");
    t.report("highs CLI default threads (reference) against threads = 1 (port)");
}

/// The port's exit code of the last edge that left the ported domain with
/// a reason starting with `reason` (from the tally of such processes).
fn outside_exit(t: &Tally, reason: &str) -> Option<i32> {
    t.outside.keys().find_map(|k| {
        let rest = k.strip_prefix("exit ")?;
        let (code, why) = rest.split_once(": ")?;
        why.starts_with(reason).then(|| code.parse().unwrap())
    })
}

/// The mutation check of 8f (`tools/mutants.py`, P8-M525 on): what the
/// port does where it leaves the ported domain, which the edges above
/// allow without checking how.
#[test]
fn highs_cli_mutant_edges_match() {
    let mut t = Tally::default();
    // P8-M537: a command line that the CLI11 port does not take ends with
    // exit code 2 and its reason on standard error.
    edge(&mut t, "not ported: --help", &[], outside(&["CLI11:"]), &["--help"]);
    assert_eq!(outside_exit(&t, "not ported yet: CLI11: --help"), Some(2), "{:?}", t.outside);
    // H52, found by the mutation check: with these options the original
    // moves the dual LP back as the user's LP and unscales it with the
    // primal's scale factors, read out of range. The port notes that and
    // then stops in a panic at the first such read; that is exit code 4
    // with the note, not an internal error (it was 101 until this edge).
    let h52 = "simplex_dualize_strategy = 1\nsimplex_unscaled_solution_strategy = 2\npresolve = off\nsolver = simplex\nthreads = 1\ntimeless_log = on\n";
    let allow = Allow { outside: vec!["H52"], reference_hazard: Some("H52"), ..Allow::default() };
    edge(&mut t, "H52: dualize with the direct unscaled strategy", &[("o.set", h52.as_bytes())], allow, &["--options_file", "o.set", &inst("afiro.mps")]);
    assert_eq!(outside_exit(&t, "outside the ported domain: H52"), Some(4), "{:?}", t.outside);
    t.report("highs CLI mutant edges");
}
