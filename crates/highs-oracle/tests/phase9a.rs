//! Differential gate for LP presolve and postsolve. Timings are excluded.

use highs_oracle::dump::{dump_model, first_diff, Dump};
use highs_rust::embed;
use highs_rust::highs::Highs;
use highs_rust::lp_data::hconst::{HighsModelStatus, HighsPresolveStatus as Pre};
use highs_rust::lp_data::highs_status::HighsStatus as Call;
use highs_rust::presolve::icrash::{call_icrash, ICrashInfo, ICrashOptions, ICrashStrategy};
use highs_rust::util::highs_int::HighsInt;
use std::ffi::{c_char, c_void, CString};
use std::panic::AssertUnwindSafe;
use std::path::Path;

extern "C" {
    fn oracle9a_lp(
        path: *const c_char,
        limit: i64,
        rules: i64,
        flags: i32,
        rule_test: i32,
        size: *mut usize,
    ) -> *mut c_char;
    fn oracle9c_icrash(
        path: *const c_char,
        strategy: i64,
        iterations: i64,
        minor: i64,
        flags: i64,
        weight: f64,
        size: *mut usize,
    ) -> *mut c_char;
    fn free(ptr: *mut c_void);
}

fn setup(h: &mut Highs, limit: HighsInt, rules: HighsInt) {
    assert_eq!(h.set_option_value_bool("output_flag", false), Call::Ok);
    assert_eq!(h.set_option_value_int("threads", 1), Call::Ok);
    assert_eq!(h.set_option_value_string("solver", "simplex"), Call::Ok);
    assert_eq!(h.set_option_value_int("simplex_strategy", 1), Call::Ok);
    assert_eq!(h.set_option_value_string("presolve", "on"), Call::Ok);
    assert_eq!(
        h.set_option_value_int("presolve_reduction_limit", limit),
        Call::Ok
    );
    assert_eq!(h.set_option_value_int("presolve_rule_off", rules), Call::Ok);
    assert_eq!(
        h.set_option_value_bool("presolve_rule_logging", true),
        Call::Ok
    );
}

#[derive(Clone, Copy, Default)]
struct PresolveMode {
    choose: bool,
    nonbasis: bool,
    off: bool,
    relaxation: bool,
    basis_postsolve: bool,
    parallel_off: bool,
    rule_test: i32,
}

impl PresolveMode {
    fn configure(self, highs: &mut Highs) {
        if self.choose {
            assert_eq!(
                highs.set_option_value_string("presolve", "choose"),
                Call::Ok
            );
        }
        if self.off {
            assert_eq!(highs.set_option_value_string("presolve", "off"), Call::Ok);
        }
        if self.parallel_off {
            assert_eq!(highs.set_option_value_string("parallel", "off"), Call::Ok);
        }
        assert_eq!(
            highs.set_option_value_bool("solve_relaxation", self.relaxation),
            Call::Ok
        );
        assert_eq!(
            highs.set_option_value_int("presolve_rule_test", HighsInt::from(self.rule_test)),
            Call::Ok
        );
    }

    fn bits(self) -> i32 {
        i32::from(self.choose)
            | (i32::from(self.nonbasis) << 1)
            | (i32::from(self.off) << 2)
            | (i32::from(self.relaxation) << 3)
            | (i32::from(self.basis_postsolve) << 4)
            | (i32::from(self.parallel_off) << 5)
    }
}

fn snapshot_with_mode(path: &str, limit: HighsInt, rules: HighsInt, mode: PresolveMode) -> Vec<u8> {
    let mut o = Dump::default();
    let mut h = Highs::new();
    setup(&mut h, limit, rules);
    mode.configure(&mut h);
    if mode.nonbasis {
        assert_eq!(h.set_option_value_string("solver", "ipm"), Call::Ok);
        assert_eq!(h.set_option_value_string("run_crossover", "off"), Call::Ok);
    }
    assert_ne!(h.read_model(path), Call::Error);
    o.i("presolve", h.presolve() as i64);
    let status = *h.get_model_presolve_status();
    o.i("presolve_status", status as i64);
    for rule in &h.get_presolve_log().rule {
        o.i("rule_call", rule.call as i64);
        o.i("rule_col_removed", rule.col_removed as i64);
        o.i("rule_row_removed", rule.row_removed as i64);
    }
    if matches!(status, Pre::Reduced | Pre::ReducedToEmpty | Pre::NotReduced) {
        for reduction in h.get_presolve_reduction_trace() {
            o.vi("reduction", &reduction);
        }
        o.s.extend(dump_model(h.get_presolved_model()));
        o.vi("cols", h.get_presolve_orig_cols_index());
        o.vi("rows", h.get_presolve_orig_rows_index());
    }

    if status == Pre::Reduced {
        let mut reduced = Highs::new();
        setup(&mut reduced, limit, rules);
        assert_eq!(reduced.set_option_value_string("presolve", "off"), Call::Ok);
        assert_ne!(
            reduced.pass_model_lp(h.get_presolved_lp().clone()),
            Call::Error
        );
        reduced.run();
        if *reduced.get_model_status() == HighsModelStatus::Optimal {
            if mode.basis_postsolve {
                assert_eq!(h.set_option_value_string("solver", "simplex"), Call::Ok);
            }
            let call = if mode.nonbasis && !mode.basis_postsolve {
                h.postsolve(reduced.get_solution())
            } else {
                h.postsolve_with_basis(reduced.get_solution(), reduced.get_basis())
            };
            o.i("postsolve", call as i64);
            solved(&mut o, &h);
        }
    }

    if !mode.nonbasis {
        let mut run = Highs::new();
        setup(&mut run, limit, rules);
        mode.configure(&mut run);
        assert_ne!(run.pass_model_lp(h.get_lp().clone()), Call::Error);
        o.i("run", run.run() as i64);
        let data = run.get_run_data();
        o.i("presolved_model_num_col", data.presolved_model_num_col as i64);
        o.i("presolved_model_num_row", data.presolved_model_num_row as i64);
        o.i("presolved_model_num_nz", data.presolved_model_num_nz as i64);
        solved(&mut o, &run);
        if mode.parallel_off && *run.get_model_status() == HighsModelStatus::Optimal {
            // Re-solve after a bound edit: the port's node path would keep
            // its factor here.
            let lp = run.get_lp().clone();
            let x = run.get_solution().col_value.clone();
            let edit = (0..lp.num_col_ as usize)
                .find(|&j| lp.col_lower_[j] > f64::NEG_INFINITY && x[j] > lp.col_lower_[j] + 1.0);
            if let Some(j) = edit {
                o.i("edit_col", j as i64);
                let lower = lp.col_lower_[j];
                run.change_col_bounds(j as HighsInt, lower, 0.5 * (x[j] + lower));
                o.i("rerun", run.run() as i64);
                solved(&mut o, &run);
            }
        }
    }
    o.s
}

fn solved(o: &mut Dump, run: &Highs) {
    o.i("status", *run.get_model_status() as i64);
    o.i("pivots", run.get_info().simplex_iteration_count as i64);
    let s = run.get_solution();
    let b = run.get_basis();
    o.i("primal_valid", i64::from(s.value_valid));
    o.i("dual_valid", i64::from(s.dual_valid));
    o.i("basis_valid", i64::from(b.valid));
    if s.value_valid {
        o.d("objective", run.get_objective_value());
        o.vd("col_value", &s.col_value);
        o.vd("row_value", &s.row_value);
    }
    if s.dual_valid {
        o.vd("col_dual", &s.col_dual);
        o.vd("row_dual", &s.row_dual);
    }
    if b.valid {
        o.vi(
            "col_basis",
            &b.col_status.iter().map(|&s| s as i32).collect::<Vec<_>>(),
        );
        o.vi(
            "row_basis",
            &b.row_status.iter().map(|&s| s as i32).collect::<Vec<_>>(),
        );
    }
}

fn snapshots(
    path: &Path,
    limit: HighsInt,
    rules: HighsInt,
    choose: bool,
) -> (Vec<u8>, Result<Vec<u8>, String>) {
    snapshots_mode(
        path,
        limit,
        rules,
        PresolveMode {
            choose,
            ..PresolveMode::default()
        },
    )
}

fn snapshots_mode(
    path: &Path,
    limit: HighsInt,
    rules: HighsInt,
    mode: PresolveMode,
) -> (Vec<u8>, Result<Vec<u8>, String>) {
    let name = path.to_str().unwrap();
    let c_path = CString::new(name).unwrap();
    let cpp = unsafe {
        let mut size = 0;
        let ptr = oracle9a_lp(
            c_path.as_ptr(),
            limit as i64,
            rules as i64,
            mode.bits(),
            mode.rule_test,
            &mut size,
        );
        assert!(
            size > 0 && !ptr.is_null(),
            "reference could not read {name}"
        );
        let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        bytes
    };
    let rust = embed::guarded(AssertUnwindSafe(|| {
        snapshot_with_mode(name, limit, rules, mode)
    }))
    .map_err(|e| e.to_string());
    (cpp, rust)
}

fn compare(path: &Path, limit: HighsInt, rules: HighsInt) {
    let name = path.display();
    let (cpp, rust) = snapshots(path, limit, rules, false);
    let rust = rust.unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(
        cpp == rust,
        "{name} limit={limit} mask={rules}: {}{}",
        first_diff(&cpp, &rust),
        if cpp != rust {
            std::str::from_utf8(&cpp)
                .unwrap()
                .lines()
                .zip(std::str::from_utf8(&rust).unwrap().lines())
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
                .map(|(i, (a, b))| format!("\n  line {}: {a} versus {b}", i + 1))
                .collect::<String>()
        } else {
            String::new()
        }
    );
}

#[test]
fn nonbasis_equality_additions_match_pinned_cpp() {
    use highs_rust::lp_data::hconst::K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS;
    let dir = std::env::temp_dir().join(format!("highs-9a-row-add-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, body, rule_test, tag) in [
        (
            "sparsify",
            "Minimize\n obj: x + 3 y - 2 z + w\nSubject To\n a: x + y + z = 2\n b: 2 x + 2 y + 3 z + w <= 15\n c: x - y - z + w >= -7\nBounds\n -10 <= x <= 10\n -10 <= y <= 10\n -10 <= z <= 10\n -10 <= w <= 10\nEnd\n",
            0,
            4,
        ),
        (
            "parallel",
            "Minimize\n obj: x + 3 y - 2 z + w\nSubject To\n a: x + 2 y + 3 z = 4\n b: 2 x + 4 y + 6 z + w <= 15\n c: x - y + 2 z >= 1\nBounds\n -10 <= x <= 10\n -10 <= y <= 10\n -10 <= z <= 10\n -10 <= w <= 10\nEnd\n",
            K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS,
            3,
        ),
        (
            "parallel-reversed",
            "Minimize\n obj: x + 3 y - 2 z + w\nSubject To\n b: 2 x + 4 y + 6 z + w <= 15\n a: x + 2 y + 3 z = 4\n c: x - y + 2 z >= 1\nBounds\n -10 <= x <= 10\n -10 <= y <= 10\n -10 <= z <= 10\n -10 <= w <= 10\nEnd\n",
            K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS,
            3,
        ),
    ] {
        let file = dir.join(format!("{name}.lp"));
        std::fs::write(&file, body).unwrap();
        for (limit, basis_postsolve) in [(-1, false), (1, false), (-1, true), (1, true)] {
            let mode = PresolveMode {
                nonbasis: true,
                basis_postsolve,
                rule_test,
                ..PresolveMode::default()
            };
            let (cpp, rust) = snapshots_mode(&file, limit, 0, mode);
            let rust = rust.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                cpp == rust,
                "{name} cap={limit} basis={basis_postsolve}: {}",
                first_diff(&cpp, &rust)
            );
            let dump = std::str::from_utf8(&rust).unwrap();
            assert!(
                dump.lines().any(|line| line.starts_with("reduction[") && line.contains(&format!("]={tag},"))),
                "{name} did not reach reduction {tag}"
            );
            assert!(dump.contains("postsolve=0"), "{name} did not recover an optimal solution");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn singleton_and_empty_column_edges_match_pinned_cpp() {
    // Edges the generated LPs rarely reach: a zero-cost empty column with
    // bounds of equal size (the tie goes to the lower bound), and a
    // singleton row that moves a bound by less than the primal tolerance
    // but more than the tolerance over the coefficient. (Centring a
    // singleton row's crossed bounds needs row bounds that cross, which
    // neither file reader accepts.)
    let dir = std::env::temp_dir().join(format!("highs-9a-edges-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, body) in [
        (
            "empty-tie",
            "Minimize\n obj: x + 0 e\nSubject To\n a: x + y >= 1\n b: x - y <= 3\nBounds\n -2 <= e <= 2\n 0 <= x <= 4\n 0 <= y <= 4\nEnd\n",
        ),
        (
            "singleton-scaled",
            "Minimize\n obj: - x + y\nSubject To\n a: 4 x <= 7.9999998\n b: x + y >= 1\nBounds\n 0 <= x <= 2\n 0 <= y <= 3\nEnd\n",
        ),
    ] {
        let file = dir.join(format!("{name}.lp"));
        std::fs::write(&file, body).unwrap();
        // Without a basis, postsolve reports the fixed values as they are;
        // with one, the clean-up solve puts nonbasic columns at the bound
        // their status names.
        for (limit, nonbasis) in [(-1, false), (1, false), (-1, true), (1, true)] {
            let mode = PresolveMode { nonbasis, ..PresolveMode::default() };
            let (cpp, rust) = snapshots_mode(&file, limit, 0, mode);
            let rust = rust.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                cpp == rust,
                "{name} cap={limit} nonbasis={nonbasis}: {}",
                first_diff(&cpp, &rust)
            );
            if std::env::var("HIGHS_9A_SHOW_EDGES").is_ok() {
                eprintln!("--- {name} cap={limit} nonbasis={nonbasis}\n{}", String::from_utf8_lossy(&rust));
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lp_developer_rule_tests_match_pinned_cpp() {
    use highs_rust::lp_data::hconst::{
        K_PRESOLVE_RULE_AGGREGATOR, K_PRESOLVE_RULE_COL_STUFFING, K_PRESOLVE_RULE_ENUMERATION,
        K_PRESOLVE_RULE_PROBING,
    };
    let dir = std::env::temp_dir().join(format!("highs-9a-rule-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("stuffing.lp");
    std::fs::write(&file,
        "Minimize\n obj: - x - 2 y + 5 z\nSubject To\n a: x + y + z <= 5\nBounds\n 0 <= x <= 2\n 0 <= y <= 5\n 0 <= z <= 3\nEnd\n"
    ).unwrap();
    for rule_test in [
        K_PRESOLVE_RULE_COL_STUFFING,
        K_PRESOLVE_RULE_PROBING,
        K_PRESOLVE_RULE_ENUMERATION,
    ] {
        let mode = PresolveMode {
            rule_test,
            ..PresolveMode::default()
        };
        let (cpp, rust) = snapshots_mode(&file, -1, 0, mode);
        let rust = rust.unwrap_or_else(|e| panic!("rule {rule_test}: {e}"));
        assert!(cpp == rust, "rule {rule_test}: {}", first_diff(&cpp, &rust));
    }
    let file = dir.join("aggregate.lp");
    std::fs::write(&file,
        "Minimize\n obj: x + y\nSubject To\n a: x + y + z = 2\n b: 2 x + y + z >= 3\nBounds\n 0 <= x <= 5\n 0 <= y <= 5\n z free\nEnd\n"
    ).unwrap();
    let mode = PresolveMode {
        rule_test: K_PRESOLVE_RULE_AGGREGATOR,
        ..PresolveMode::default()
    };
    let (cpp, rust) = snapshots_mode(&file, -1, 0, mode);
    let rust = rust.unwrap();
    assert!(
        cpp == rust,
        "aggregation rule test: {}",
        first_diff(&cpp, &rust)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn node_reoptimization_limits_without_the_option_match_pinned_cpp() {
    // Every limit of the port's node reoptimization holds here (simplex,
    // presolve and parallel off, one thread, dual strategy, warm start,
    // no output) except the option itself, so these solves must still
    // follow the reference.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mode = PresolveMode { off: true, parallel_off: true, ..PresolveMode::default() };
    for name in ["afiro.mps", "adlittle.mps", "israel.mps", "stair.mps", "e226.mps", "bandm.mps"] {
        let (cpp, rust) = snapshots_mode(&dir.join(name), -1, 0, mode);
        let rust = rust.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(cpp == rust, "{name}: {}", first_diff(&cpp, &rust));
    }
}

#[test]
fn lp_relaxation_and_presolve_off_match_pinned_cpp() {
    let dir = std::env::temp_dir().join(format!("highs-9a-relaxation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lp = dir.join("off.lp");
    let mip = dir.join("relax.lp");
    let model = "Maximize\n obj: x\nSubject To\n a: 2 x + y <= 3\nBounds\n 0 <= x <= 2\n y = 0\n";
    std::fs::write(&lp, format!("{model}End\n")).unwrap();
    std::fs::write(&mip, format!("{model}Generals\n x\nEnd\n")).unwrap();
    for (file, mode) in [
        (
            &lp,
            PresolveMode {
                off: true,
                ..PresolveMode::default()
            },
        ),
        (
            &mip,
            PresolveMode {
                relaxation: true,
                ..PresolveMode::default()
            },
        ),
    ] {
        for limit in [-1, 0, 1] {
            let (cpp, rust) = snapshots_mode(file, limit, 0, mode);
            let rust = rust.unwrap();
            assert!(
                cpp == rust,
                "{} cap={limit}: {}",
                file.display(),
                first_diff(&cpp, &rust)
            );
            let dump = std::str::from_utf8(&rust).unwrap();
            assert!(dump.contains("objective=3ff8000000000000"));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lp_relaxation_removes_newly_empty_singleton_columns_in_order() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../upstream/HiGHS/check/instances/bound_implied.mps");
    let mode = PresolveMode { relaxation: true, ..PresolveMode::default() };
    let (cpp, rust) = snapshots_mode(&path, -1, 0, mode);
    let rust = rust.unwrap();
    assert!(cpp == rust, "{}", first_diff(&cpp, &rust));
}

#[test]
fn early_termination_preserves_published_presolve_counts() {
    let path = std::env::temp_dir().join(format!("highs-9a-terminal-{}.lp", std::process::id()));
    for model in [
        "Minimize\n obj: x + y + z\nSubject To\n a: y >= 3\n b: x + z <= 10\nBounds\n y = 2\nEnd\n",
        "Minimize\n obj: - x + z\nSubject To\n a: x + y = 0\nBounds\n x free\n y free\n z = 1\nEnd\n",
    ] {
        std::fs::write(&path, model).unwrap();
        let (cpp, rust) = snapshots(&path, -1, 0, false);
        let rust = rust.unwrap();
        assert!(cpp == rust, "{}", first_diff(&cpp, &rust));
        assert!(std::str::from_utf8(&rust).unwrap().contains("presolved_model_num_col=2\n"));
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "prints exact unlimited-presolve differences for the requested corpus"]
fn audit_unlimited_presolve_corpus() {
    let names = std::env::var("HIGHS_LP_CORPUS_LIST").expect("path to an LP filename list");
    let limit = std::env::var("HIGHS_LP_CORPUS_LIMIT").map_or(-1, |n| n.parse().unwrap());
    let rules = std::env::var("HIGHS_LP_CORPUS_RULE_OFF").map_or(0, |n| n.parse().unwrap());
    let choose = std::env::var("HIGHS_LP_CORPUS_MODE").is_ok_and(|mode| mode == "choose");
    let relaxation = std::env::var("HIGHS_LP_CORPUS_RELAXATION").is_ok_and(|value| value == "1");
    let nonbasis = std::env::var("HIGHS_LP_CORPUS_NONBASIS").is_ok_and(|value| value == "1");
    let basis_postsolve = std::env::var("HIGHS_LP_CORPUS_BASIS").is_ok_and(|value| value == "1");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut differences = 0;
    for name in std::fs::read_to_string(names).unwrap().lines() {
        let exercise = std::panic::catch_unwind(|| {
            let mode = PresolveMode {
                choose,
                relaxation,
                nonbasis,
                basis_postsolve,
                ..PresolveMode::default()
            };
            snapshots_mode(&dir.join(name), limit, rules, mode)
        });
        match exercise {
            Ok((cpp, Ok(rust))) if cpp == rust => println!("CORPUS\t{name}\texact"),
            Ok((cpp, Ok(rust))) => {
                differences += 1;
                if let Ok(directory) = std::env::var("HIGHS_LP_CORPUS_DUMP_DIR") {
                    let name = Path::new(name).file_name().unwrap().to_string_lossy();
                    std::fs::write(Path::new(&directory).join(format!("{name}.cpp")), &cpp).unwrap();
                    std::fs::write(Path::new(&directory).join(format!("{name}.rust")), &rust).unwrap();
                }
                let cpp = std::str::from_utf8(&cpp).unwrap();
                let rust = std::str::from_utf8(&rust).unwrap();
                let first = first_diff(cpp.as_bytes(), rust.as_bytes()).replace('\n', " ");
                let cpp_lines: Vec<_> = cpp.lines().collect();
                let rust_lines: Vec<_> = rust.lines().collect();
                let rule = cpp_lines
                    .iter()
                    .zip(&rust_lines)
                    .enumerate()
                    .find(|&(_, (a, b))| a != b)
                    .and_then(|(i, (a, _))| a.starts_with("rule_").then_some((i - 2) / 3));
                let sections = [
                    ("presolve", "rule_"),
                    ("reduced_model", "num_col"),
                    ("solution", "primal_valid"),
                ];
                for (section, prefix) in sections {
                    let a = cpp_lines.iter().position(|line| line.starts_with(prefix));
                    let b = rust_lines.iter().position(|line| line.starts_with(prefix));
                    if let (Some(a), Some(b)) = (a, b) {
                        if let Some((x, y)) = cpp_lines[a..]
                            .iter()
                            .zip(&rust_lines[b..])
                            .find(|&(x, y)| x != y)
                        {
                            println!(
                                "DIFF\t{name}\t{section}\t{}\t{}",
                                &x[..x.len().min(130)],
                                &y[..y.len().min(130)]
                            );
                        }
                    }
                }
                println!("CORPUS\t{name}\tdifferent\t{rule:?}\t{first}");
            }
            Ok((_, Err(error))) => {
                differences += 1;
                println!("CORPUS\t{name}\tboundary\t{error}");
            }
            Err(_) => {
                differences += 1;
                println!("CORPUS\t{name}\tharness_error");
            }
        }
    }
    assert_eq!(differences, 0, "LP corpus mismatches");
}

#[test]
fn late_lp_rules_match_pinned_cpp() {
    use highs_rust::lp_data::hconst::{
        K_PRESOLVE_RULE_AGGREGATOR, K_PRESOLVE_RULE_COL_STUFFING,
        K_PRESOLVE_RULE_DEPENDENT_EQUATIONS, K_PRESOLVE_RULE_DUAL_FIXING,
        K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION, K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS,
        K_PRESOLVE_RULE_ZERO_COST_SINGLETON,
    };
    let dir = std::env::temp_dir().join(format!("highs-9a-late-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, body, rule, limits, base_mask) in [
        (
            "parallel-rows",
            "Minimize\n obj: - x + 2 y + z\nSubject To\n a: x + y + z <= 9\n b: -2 x -2 y -2 z >= -12\n c: x - y + 2 z >= 1\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n",
            K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS,
            &[0, 1, -1][..],
            1 << K_PRESOLVE_RULE_DUAL_FIXING,
        ),
        (
            "parallel-columns",
            "Minimize\n obj: - x + 2 y + z\nSubject To\n a: x - 2 y + z <= 3\n b: - x + 2 y + 2 z >= 1\nBounds\n 0 <= x <= 4\n -2 <= y <= 2\n 0 <= z <= 4\nEnd\n",
            K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS,
            &[0, 1, -1][..],
            1 << K_PRESOLVE_RULE_DUAL_FIXING,
        ),
        (
            "dependent-equations",
            "Minimize\n obj: - x + 2 y - z + w\nSubject To\n a: x + y + 2 z + w = 3\n b: 2 x - y + 3 z + 4 w = 9\n c: 3 x + 5 z + 5 w = 12\nBounds\n -20 <= x <= 20\n -20 <= y <= 20\n -20 <= z <= 20\n -20 <= w <= 20\nEnd\n",
            K_PRESOLVE_RULE_DEPENDENT_EQUATIONS,
            &[-1][..],
            (1 << K_PRESOLVE_RULE_AGGREGATOR) | (1 << K_PRESOLVE_RULE_DUAL_FIXING),
        ),
        (
            "zero-cost-ranged.mps",
            "NAME sample\nROWS\n N obj\n G a\n L b\nCOLUMNS\n x obj 1 a 1\n x b 1\n s a -1\n y obj 2 a 1\n y b -1\nRHS\n rhs a 4 b 2\nRANGES\n rng a 2\nBOUNDS\n UP bnd x 10\n UP bnd s 2\n UP bnd y 10\nENDATA\n",
            K_PRESOLVE_RULE_ZERO_COST_SINGLETON,
            &[0, 1, -1][..],
            (1 << K_PRESOLVE_RULE_DUAL_FIXING)
                | (1 << K_PRESOLVE_RULE_COL_STUFFING)
                | (1 << K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION),
        ),
    ] {
        let file = dir.join(if name.ends_with(".mps") { name.to_owned() } else { format!("{name}.lp") });
        std::fs::write(&file, body).unwrap();
        for &limit in limits {
            compare(&file, limit, base_mask);
            compare(&file, limit, base_mask | (1 << rule));
        }
        let mut h = Highs::new();
        setup(&mut h, -1, base_mask);
        assert_ne!(h.read_model(file.to_str().unwrap()), Call::Error);
        h.presolve();
        let entry = &h.get_presolve_log().rule[rule as usize];
        assert!(entry.row_removed + entry.col_removed > 0, "{name}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn main_lp_rules_can_run_without_the_initial_sweep() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mask = 1 << highs_rust::lp_data::hconst::K_PRESOLVE_RULE_INITIAL_SWEEP;
    for (name, limits) in [
        ("afiro.mps", &[0, 1, -1][..]),
        ("blending.mps", &[0, 3, -1][..]),
        ("adlittle.mps", &[0, 3, -1][..]),
    ] {
        for &limit in limits {
            compare(&dir.join(name), limit, mask);
        }
    }
}

#[test]
fn each_lp_rule_mask_matches_pinned_cpp() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for model in ["afiro.mps", "adlittle.mps", "egout-ac.mps"] {
        for rule in 0..highs_rust::lp_data::hconst::K_PRESOLVE_RULE_COUNT {
            compare(&dir.join(model), -1, 1 << rule);
        }
    }
}

#[test]
fn unrestricted_parallel_reductions_match_pinned_cpp() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for (name, limits) in [
        ("egout-ac.mps", &[187, 188, -1][..]),
        ("shell.mps", &[-1][..]),
    ] {
        for &limit in limits {
            compare(&dir.join(name), limit, 0);
        }
    }
}

#[test]
fn initial_sweep_matches_pinned_cpp() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for name in [
        "adlittle.mps",
        "afiro.mps",
        "blending.mps",
        "25fv47.mps",
        "80bau3b.mps",
        "bandm.mps",
        "etamacro.mps",
    ] {
        compare(&root.join(name), 0, 0);
    }

    let temp = std::env::temp_dir().join(format!("highs-9a-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let cases = [
        // Fixed and empty columns, a redundant row, two singleton tightenings,
        // a negative coefficient, a free column, and a retained multi-entry row.
        "Minimize\n obj: 2 x - y + 3 f + z\nSubject To\n a: -2 x + f >= -7\n b: x + f >= 3\n c: x + 2 y <= 8\n d: f <= 3\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n f = 2\n z >= 1\nEnd\n",
        "Maximize\n obj: x - y + 5\nSubject To\n a: -2 x >= -6\n b: x + y <= 5\nBounds\n x free\n 0 <= y <= 5\nEnd\n",
        "Minimize\n obj: x\nSubject To\n a: x <= 0\nBounds\n x = 1\nEnd\n",
        "Minimize\n obj: x - y\nSubject To\n a: x + y <= 2\nBounds\n x = 1\n y = 1\nEnd\n",
        "Minimize\n obj: - z\nSubject To\n a: x + y <= 2\nEnd\n",
        "Minimize\n obj: -x + y\nSubject To\n a: x <= 1.00000001\n b: x >= 1\n c: x + y >= 1.5\nEnd\n",
    ];
    for (i, body) in cases.iter().enumerate() {
        let file = temp.join(format!("case-{i}.lp"));
        std::fs::write(&file, body).unwrap();
        compare(&file, 0, 0);
    }
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<u32>().unwrap());
    assert!(scale > 0);
    // Keep the pivot/basis test independent of benchmark LPs. The template
    // switches sense and the sign of a singleton coefficient and changes
    // which of two tightening rows supplies the active column bound.
    for seed in 0..4 * scale {
        let col_cost = 1 + seed % 9;
        let fixed = 1 + seed % 6;
        let side = 4 + seed % 13;
        let tightening = 1 + seed % 3;
        let sense = if seed % 2 == 0 {
            "Minimize"
        } else {
            "Maximize"
        };
        let single = if seed % 4 < 2 {
            format!("a: -2 x + f >= {}", fixed as i64 - 2 * side as i64)
        } else {
            format!("a: 2 x + f <= {}", fixed + 2 * side)
        };
        let text = format!(
            "{sense}\n obj: {col_cost} x - 2 y + {fixed} f + 3 z + 1\nSubject To\n {single}\n b: x >= {tightening}\n c: x + y >= 7\n d: x - y <= 80\nBounds\n 0 <= x <= 30\n 0 <= y <= 10\n f = {fixed}\n 1 <= z <= 4\nEnd\n"
        );
        let file = temp.join(format!("generated-{seed}.lp"));
        std::fs::write(&file, text).unwrap();
        compare(&file, 0, 0);
    }
    std::fs::remove_dir_all(&temp).unwrap();
}

#[test]
fn sweep_switches_and_empty_column_continuation_match() {
    let dir = std::env::temp_dir().join(format!("highs-9a-switches-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let switches = dir.join("switches.lp");
    std::fs::write(&switches,
        "Minimize\n obj: 2 x - y + 3 f + z\nSubject To\n a: -2 x + f >= -7\n b: x + f >= 3\n c: x + 2 y <= 8\n d: f <= 3\n e: x - y <= 100\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n f = 2\n z >= 1\nEnd\n"
    ).unwrap();
    for off in [1, 2, 4, 8, 16, 31] {
        compare(&switches, 0, off);
    }

    let rowless = dir.join("rowless.lp");
    std::fs::write(&rowless,
        "Maximize\n obj: x - 2 y + z\nSubject To\n a: x <= 3\n b: y >= 2\n c: z = 4\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n z free\nEnd\n"
    ).unwrap();
    for limit in [-1, 0, 1, 3, 4, 5, 6, 9] {
        compare(&rowless, limit, 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn icrash_numeric_trace_matches_pinned_cpp() {
    let dir = std::env::temp_dir().join(format!("highs-9c-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<i32>().unwrap());
    assert!(scale > 0);
    for i in 0..(2 * scale) {
        let sense = if i % 2 == 0 { "Minimize" } else { "Maximize" };
        let row_1 = (i % 7) - 2;
        let row_2 = (i % 11) - 4;
        let cost = (i % 13) - 7;
        for (kind, text) in [
            ("equality", format!(
                "{sense}\n obj: - x + {cost} y + z\nSubject To\n a: x + 2 y = {row_1}\n b: -2 x + y = {row_2}\nBounds\n -3 <= x <= 4\n -2 <= y <= 5\n -2 <= z <= -1\nEnd\n"
            )),
            // One equation: the penalty strategy then runs several
            // iterations, so its weight updates are compared too (the
            // two-equation LPs stop with a growing residual).
            ("single", format!(
                "Minimize\n obj: x + {} y\nSubject To\n a: x + y = {}\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\nEnd\n",
                1 + i % 3,
                1 + i % 4
            )),
        ] {
            let path = dir.join(format!("{kind}-{i}.lp"));
            std::fs::write(&path, text).unwrap();
            let name = path.to_str().unwrap();
            let c_name = CString::new(name).unwrap();
            let mut h = Highs::new();
            assert_eq!(h.set_option_value_bool("output_flag", false), Call::Ok);
            assert_ne!(h.read_model(name), Call::Error);
            for (strategy, flags) in [
                (ICrashStrategy::Penalty, 0),
                (ICrashStrategy::Admm, 0),
                (ICrashStrategy::Ica, 1),
                (ICrashStrategy::UpdatePenalty, 0),
                (ICrashStrategy::UpdateAdmm, 0),
                (ICrashStrategy::Penalty, 2),
                (ICrashStrategy::Penalty, 4),
                (ICrashStrategy::Penalty, 5),
            ] {
                let option_rc = h.get_options();
                let options = ICrashOptions {
                    dualize: flags & 1 != 0,
                    strategy,
                    starting_weight: if i % 2 == 0 { 0.001 } else { 0.7 },
                    // At scale 1 this gives 0 and 5 iterations, so the weight
                    // updates between iterations are compared too.
                    iterations: ((i * 5) % 8) as HighsInt,
                    approximate_minimization_iterations: (i % 4 + 1) as HighsInt,
                    exact: flags & 2 != 0,
                    breakpoints: flags & 4 != 0,
                    log_options: &option_rc.log_options,
                };
                let cpp = unsafe {
                    let mut size = 0;
                    let ptr = oracle9c_icrash(
                        c_name.as_ptr(),
                        strategy as i64,
                        options.iterations as i64,
                        options.approximate_minimization_iterations as i64,
                        flags,
                        options.starting_weight,
                        &mut size,
                    );
                    assert!(size > 0 && !ptr.is_null());
                    let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
                    free(ptr.cast());
                    bytes
                };
                let mut info = ICrashInfo::default();
                let mut dump = Dump::default();
                let status = call_icrash(h.get_lp(), &options, &mut info);
                dump.i("call", status as i64);
                if status == Call::Ok {
                    dump.i("iterations", i64::from(info.num_iterations));
                    dump.d("lp_objective", info.final_lp_objective);
                    dump.d("quadratic_objective", info.final_quadratic_objective);
                    dump.d("residual_norm_2", info.final_residual_norm_2);
                    dump.d("starting_weight", info.starting_weight);
                    dump.d("final_weight", info.final_weight);
                    dump.vd("point", &info.x_values);
                    for d in &info.details {
                        dump.i("num", i64::from(d.num));
                        dump.d("weight", d.weight);
                        dump.d("lambda_norm_2", d.lambda_norm_2);
                        dump.d("lp_objective", d.lp_objective);
                        dump.d("quadratic_objective", d.quadratic_objective);
                        dump.d("residual_norm_2", d.residual_norm_2);
                    }
                }
                assert!(
                    cpp == dump.s,
                    "{name} {strategy:?} flags={flags}: {}",
                    first_diff(&cpp, &dump.s)
                );
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn first_doubleton_reduction_matches_pinned_cpp() {
    let dir = std::env::temp_dir().join(format!("highs-9a-doubleton-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<i32>().unwrap());
    assert!(scale > 0);
    for seed in 0..(4 * scale) {
        let path = dir.join(format!("doubleton-{seed}.lp"));
        let sense = if seed % 2 == 0 {
            "Minimize"
        } else {
            "Maximize"
        };
        let coefficient = 1 + seed % 5;
        let x_cost = 1 + seed % 7;
        let rhs = 1 + seed % 9;
        let other_side = 3 + seed % 13;
        let extra_row = if seed % 3 == 0 {
            ""
        } else {
            " d: - y + z + w >= 2\n"
        };
        std::fs::write(&path, format!(
            "{sense}\n obj: - {x_cost} x + y + 0.1 z + w\nSubject To\n a: {coefficient} x - y = {rhs}\n b: x - z + w <= {other_side}\n c: 3 x + 2 w >= 4\n{extra_row}Bounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\n 0 <= w <= 10\nEnd\n"
        )).unwrap();
        compare(&path, 1, 0);
    }
    let cancellation = dir.join("cancellation.lp");
    std::fs::write(&cancellation,
        "Minimize\n obj: x + 3 y - z + w\nSubject To\n a: x - y = 2\n b: x - y + z + w >= 4\n c: 3 x + 2 w >= 8\n d: 2 y + z >= 3\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\n 0 <= w <= 10\nEnd\n"
    ).unwrap();
    compare(&cancellation, 1, 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn later_doubletons_on_netlib_match_pinned_cpp() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    // Include multiple stops past the initial sweep in each LP, so
    // equivalent final objectives cannot hide different presolve prefixes.
    for (name, caps) in [
        ("afiro.mps", &[3, 4][..]),
        ("etamacro.mps", &[127, 128, 130, 134][..]),
        ("25fv47.mps", &[42, 43, 45, 49][..]),
        ("bandm.mps", &[37, 38, 40, 44][..]),
        ("80bau3b.mps", &[753, 754, 756, 760][..]),
    ] {
        for &cap in caps {
            compare(&root.join(name), cap, 0);
        }
    }
}

#[test]
fn column_and_aggregation_prefixes_on_netlib_match() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for (name, cap) in [("adlittle.mps", 4), ("afiro.mps", 6), ("afiro.mps", 10)] {
        compare(&root.join(name), cap, 0);
    }
}

#[test]
fn interacting_doubletons_match_pinned_cpp() {
    let dir = std::env::temp_dir().join(format!("highs-9a-interacting-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<i32>().unwrap());
    assert!(scale > 0);
    for seed in 0..4 * scale {
        let coefficient = [1, 2, 4, 8][seed as usize % 4];
        let rhs = 1 + seed % 3;
        let second = 6 + seed % 4;
        let cost = 1 + seed % 7;
        let cancel = seed % 3 == 2;
        let tail = if cancel {
            format!(" d: - x + {coefficient} y + w <= 9\n")
        } else {
            " d: x + y + w <= 20\n".to_string()
        };
        let path = dir.join(format!("linked-{seed}.lp"));
        std::fs::write(&path, format!(
            "Minimize\n obj: - {cost} x + y + 2 z + w\nSubject To\n p: x + 3 w <= 19\n a: x - {coefficient} y = {rhs}\n b: 2 y + z = {second}\n c: x + z + w >= 3\n{tail}Bounds\n 0 <= x <= 12\n 0 <= y <= 10\n 0 <= z <= 10\n 0 <= w <= 10\nEnd\n"
        )).unwrap();
        compare(&path, 1, 0);
        compare(&path, if cancel { 3 } else { 2 }, 0);
    }

    let path = dir.join("chain-to-empty.lp");
    std::fs::write(&path,
        "Maximize\n obj: 2 x - y + z\nSubject To\n a: x - 3 y = 1\n b: y + z = 5\n c: x + z = 9\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n"
    ).unwrap();
    for cap in [-1, 1, 2, 3, 5] {
        compare(&path, cap, 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn single_equality_finishes_with_unlimited_presolve() {
    let dir = std::env::temp_dir().join(format!("highs-9a-equality-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("equality.lp");
    std::fs::write(&path,
        "Maximize\n obj: 3 x - 2 y\nSubject To\n a: 2 x - y = 10\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\nEnd\n"
    ).unwrap();
    for limit in [-1, 0, 1, 2, 3] {
        compare(&path, limit, 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn disjoint_equalities_finish_with_unlimited_presolve() {
    let dir = std::env::temp_dir().join(format!("highs-9a-disjoint-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("disjoint.lp");
    // Interleave names so the row scan order and CSC column scan order differ.
    std::fs::write(&path,
        "Minimize\n obj: - c + x + 3 a + z + 2 y - b\nSubject To\n a0: 2 y - z = 3\n a1: 3 x - c = 5\n a2: a + 2 b = 8\nBounds\n 0 <= a <= 10\n 0 <= b <= 10\n 0 <= c <= 10\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n"
    ).unwrap();
    for limit in [-1, 0, 1, 2, 3, 4, 5, 6, 10] {
        compare(&path, limit, 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn forcing_rows_and_singleton_worklist_match_pinned_cpp() {
    let dir = std::env::temp_dir().join(format!("highs-9a-forcing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<i32>().unwrap());
    assert!(scale > 0);
    for seed in 0..4 * scale {
        let sense = if seed % 2 == 0 {
            "Minimize"
        } else {
            "Maximize"
        };
        let a = 1 + seed % 7;
        let tight = if seed % 4 < 2 {
            format!(">= {}", 3 * a + 10)
        } else {
            format!("<= {}", -2 * a - 2)
        };
        let x_cost = 2 + seed % 11;
        let tail = match seed % 4 {
            0 => "",
            1 => " b: x - 2 y >= 6\n c: x + w <= 5\n",
            2 => " b: x + z - w = -2\n c: y + 3 u >= 7\n",
            _ => " b: x + z + w >= -7\n c: y + 3 w <= 10\n",
        };
        let extra = match seed % 4 {
            0 => ("", ""),
            1 => (" - w", " 0 <= w <= 10\n"),
            2 => (" + w - u", " -5 <= w <= 5\n 0 <= u <= 5\n"),
            _ => (" + w", " -10 <= w <= 10\n"),
        };
        let file = dir.join(format!("forcing-{seed}.lp"));
        let (extra_cost, extra_bounds) = extra;
        std::fs::write(&file, format!(
            "{sense}\n obj: {x_cost} x - 4 y + 2 z{extra_cost}\nSubject To\n a: {a} x - 2 y + 3 z {tight}\n{tail}Bounds\n -2 <= x <= 3\n -2 <= y <= 1\n 0 <= z <= 2\n{extra_bounds}End\n"
        )).unwrap();
        for limit in [-1, 0, 1, 4, 5, 6, 9] {
            compare(&file, limit, 0);
        }
    }

    let file = dir.join("ordered-prefix.lp");
    std::fs::write(&file,
        "Minimize\n obj: 2 y - x + z - p + q - r\nSubject To\n a: x + y + z >= 6\n b: x + p <= 5\n c: p + 2 q + 3 r >= 6\nBounds\n 0 <= x <= 2\n 0 <= y <= 2\n 0 <= z <= 2\n 0 <= p <= 5\n 0 <= q <= 6\n 0 <= r <= 7\nEnd\n"
    ).unwrap();
    for limit in [1, 5, 6] {
        compare(&file, limit, 0);
    }
    let file = dir.join("switches.lp");
    std::fs::write(&file,
        "Minimize\n obj: - x + y - z\nSubject To\n a: x + y + z >= 6\n b: z <= 3\nBounds\n 0 <= x <= 2\n 0 <= y <= 2\n 0 <= z <= 2\nEnd\n"
    ).unwrap();
    for mask in [1, 2, 4, 8, 16, 31] {
        compare(&file, -1, mask);
    }

    for (name, body) in [
        ("forcing-infeasible", "Minimize\n obj: x - y + z\nSubject To\n a: x + y + z >= 6\n b: x + y <= 3\nBounds\n 0 <= x <= 2\n 0 <= y <= 2\n 0 <= z <= 2\nEnd\n"),
        ("forcing-unbounded", "Minimize\n obj: x - y + z - w\nSubject To\n a: x + y + z >= 6\n b: x + w >= 1\nBounds\n 0 <= x <= 2\n 0 <= y <= 2\n 0 <= z <= 2\n w free\nEnd\n"),
        ("forcing-dynamism", "Minimize\n obj: x - y + z\nSubject To\n a: x + 4 y + z >= 11.99999999\nBounds\n 0 <= x <= 2\n 0 <= y <= 2\n 0 <= z <= 2\nEnd\n"),
    ] {
        let file = dir.join(format!("{name}.lp"));
        std::fs::write(&file, body).unwrap();
        for limit in [-1, 1, 99] {
            compare(&file, limit, 0);
        }
    }

    let mask = 1 << highs_rust::lp_data::hconst::K_PRESOLVE_RULE_FORCING_ROW;
    compare(&dir.join("forcing-dynamism.lp"), -1, mask);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn implied_primal_bounds_match_pinned_cpp() {
    let dir = std::env::temp_dir().join(format!("highs-9a-implied-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<i32>().unwrap());
    assert!(scale > 0);
    for seed in 0..4 * scale {
        let rhs = 1 + seed % 9;
        let upper = 10 + rhs;
        let lower = 20 - rhs;
        let obj = 1 + seed % 7;
        let rows = match seed % 4 {
            0 | 1 => format!(" a: x + y <= {rhs}\n b: x + z <= {upper}\n"),
            2 => format!(" a: x + y >= {lower}\n b: x - z >= -{rhs}\n"),
            _ => format!(" a: - x - y >= -{rhs}\n b: - x - z >= -{upper}\n"),
        };
        let x_bound = if seed % 4 == 1 {
            " x free"
        } else {
            " 0 <= x <= 10"
        };
        let path = dir.join(format!("implied-{seed}.lp"));
        std::fs::write(&path, format!(
            "Minimize\n obj: - {obj} x + y + z\nSubject To\n{rows}Bounds\n{x_bound}\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n"
        )).unwrap();
        compare(&path, 1, 0);
    }

    for (name, body) in [
        ("implied-infeasible", "Minimize\n obj: - x + y + z\nSubject To\n a: x + y <= 4\n b: x + z >= 15\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n"),
        ("implied-reset", "Minimize\n obj: - x + y + z - w\nSubject To\n a: x + y <= 8\n b: x + z <= 0\n c: y + w >= 18\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\n 0 <= w <= 10\nEnd\n"),
    ] {
        let path = dir.join(format!("{name}.lp"));
        std::fs::write(&path, body).unwrap();
        for limit in [-1, 1, 3, 5, 9] {
            compare(&path, limit, 0);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn implied_changed_row_order_matches_pinned_cpp() {
    use highs_rust::lp_data::hconst::{
        K_PRESOLVE_RULE_DUAL_FIXING, K_PRESOLVE_RULE_EMPTY_COL, K_PRESOLVE_RULE_FIXED_COL,
    };
    let dir = std::env::temp_dir().join(format!("highs-9a-changed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scale =
        std::env::var("HIGHS_ORACLE_SCALE").map_or(1, |value| value.parse::<i32>().unwrap());
    assert!(scale > 0);
    let mask = 1 << K_PRESOLVE_RULE_DUAL_FIXING;
    for seed in 0..2 * scale {
        let lo = 1 + seed % 5;
        let hi = 1 + (seed / 5) % 5;
        let cap = lo + hi;
        let path = dir.join(format!("changed-{seed}.lp"));
        // Column u is visited before x in row c, so b is queued before a.
        // A cap of one identifies the first removed row in the exported map.
        std::fs::write(&path, format!(
            "Minimize\n obj: - x - 2 y - 3 u - 4 v + z\nSubject To\n a: x + y <= {cap}\n b: u + v <= {}\n c: x + u + z <= {lo}\n d: y + v + z <= {hi}\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= u <= 10\n 0 <= v <= 10\n 0 <= z <= 10\nEnd\n",
            cap + 1
        )).unwrap();
        for limit in [1, 2] {
            compare(&path, limit, mask);
        }
    }

    let file = dir.join("column-prefix.lp");
    std::fs::write(&file,
        "Minimize\n obj: q + f - x + y + z\nSubject To\n a: x + y + f <= 5\n b: x + z <= 14\nBounds\n 0 <= q <= 3\n f = 1\n 0 <= x <= 10\n 0 <= y <= 10\n 0 <= z <= 10\nEnd\n"
    ).unwrap();
    for mask in [
        1 << K_PRESOLVE_RULE_EMPTY_COL,
        (1 << K_PRESOLVE_RULE_FIXED_COL) | (1 << K_PRESOLVE_RULE_EMPTY_COL),
    ] {
        compare(&file, 3, mask);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
