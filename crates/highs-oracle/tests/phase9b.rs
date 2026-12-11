//! Comparison of the hash tree operations used by MIP presolve.

use highs_oracle::ffi::oracle_highsint_bytes;
use highs_oracle::dump::{dump_model, first_diff, Dump};
use highs_rust::util::highs_hash::{CxxPair, HighsHashable};
use highs_rust::util::highs_hash_tree::HighsHashTree;
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_random::HighsRandom;

extern "C" {
    fn oracle9b_mip_snapshot(
        path: *const std::ffi::c_char,
        limit: i64,
        presolve: bool,
        size: *mut usize,
    ) -> *mut std::ffi::c_char;
    fn free(ptr: *mut std::ffi::c_void);
}

#[test]
fn published_mip_presolve_states_match_pinned_instances() {
    use highs_rust::embed::guarded;
    use highs_rust::highs::Highs;
    use highs_rust::lp_data::hconst::HighsPresolveStatus as Pre;
    use highs_rust::lp_data::highs_status::HighsStatus as Call;
    use highs_rust::lp_data::hstruct::HighsSolution;
    use std::{ffi::CString, panic::AssertUnwindSafe, path::Path};

    let instances = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for (name, enabled, limit) in [
        ("small_mip.mps", true, 0),
        ("small_mip.mps", true, 1),
        ("small_mip.mps", true, 2),
        ("small_mip.mps", true, 3),
        ("small_mip.mps", true, 5),
        ("small_mip.mps", true, -1),
        ("small_mip.mps", false, -1),
        ("flugpl.mps", false, -1),
        ("flugpl.mps", true, 5),
        ("flugpl.mps", true, -1),
        ("p0548.mps", true, 1),
        ("p0548.mps", true, 3),
        ("p0548.mps", true, 5),
        ("p0548.mps", true, 21),
        ("p0548.mps", true, 50),
        ("p0548.mps", true, 115),
        ("p0548.mps", true, 116),
        ("p0548.mps", true, 170),
        ("p0548.mps", true, 175),
        ("p0548.mps", true, 183),
        ("p0548.mps", true, 184),
        ("p0548.mps", true, 185),
        ("p0548.mps", true, 199),
        ("p0548.mps", true, 200),
        ("p0548.mps", true, 206),
        ("p0548.mps", true, 209),
        ("p0548.mps", true, 215),
        ("p0548.mps", true, 216),
        ("p0548.mps", true, 221),
        ("p0548.mps", true, 222),
        ("p0548.mps", true, -1),
        ("p0548.mps", false, -1),
        ("infeasible-mip0.mps", true, 1),
        ("infeasible-mip0.mps", true, 2),
        ("infeasible-mip0.mps", false, -1),
    ] {
        let path = instances.join(name);
        let path = path.to_str().unwrap();
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(highs.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(highs.set_option_value_int("presolve_reduction_limit", limit), Call::Ok);
        assert_eq!(highs.set_option_value_string("solver", "simplex"), Call::Ok);
        assert_eq!(highs.set_option_value_int("simplex_strategy", 1), Call::Ok);
        assert_eq!(highs.set_option_value_string("presolve", if enabled { "on" } else { "off" }), Call::Ok);
        assert_eq!(highs.set_option_value_bool("presolve_rule_logging", true), Call::Ok);
        assert_ne!(highs.read_model(path), Call::Error);
        let mut rust = Dump::default();
        let call = guarded(AssertUnwindSafe(|| highs.presolve()))
            .unwrap_or_else(|error| panic!("{name}, enabled={enabled}, limit={limit}: {error:?}"));
        rust.i("presolve", call as i64);
        let status = *highs.get_model_presolve_status();
        rust.i("presolve_status", status as i64);
        for rule in &highs.get_presolve_log().rule {
            rust.i("rule_call", rule.call as i64);
            rust.i("rule_col_removed", rule.col_removed as i64);
            rust.i("rule_row_removed", rule.row_removed as i64);
        }
        if matches!(status, Pre::Reduced | Pre::ReducedToEmpty | Pre::NotReduced) {
            if name == "p0548.mps" && limit == 50 {
                assert!(highs.get_presolve_reduction_trace().any(|trace|
                    trace.first() == Some(&2) && trace.get(1) == Some(&-1)));
            }
            for record in highs.get_presolve_reduction_trace() {
                rust.vi("reduction", &record);
            }
            rust.s.extend(dump_model(highs.get_presolved_model()));
            let lp = highs.get_presolved_lp();
            rust.vi("cols", &highs.get_presolve_orig_cols_index()[..lp.num_col_ as usize]);
            rust.vi("rows", &highs.get_presolve_orig_rows_index()[..lp.num_row_ as usize]);
        }
        if status == Pre::ReducedToEmpty {
            rust.i("postsolve", highs.postsolve(&HighsSolution::default()) as i64);
            rust.i("status", *highs.get_model_status() as i64);
            rust.i("pivots", highs.get_info().simplex_iteration_count as i64);
            let point = highs.get_solution();
            rust.i("primal_valid", i64::from(point.value_valid));
            rust.i("dual_valid", i64::from(point.dual_valid));
            rust.i("basis_valid", i64::from(highs.get_basis().valid));
            assert!(point.value_valid && !point.dual_valid && !highs.get_basis().valid);
            rust.d("objective", highs.get_objective_value());
            rust.vd("col_value", &point.col_value);
            rust.vd("row_value", &point.row_value);
        }
        let path = CString::new(path).unwrap();
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle9b_mip_snapshot(path.as_ptr(), i64::from(limit), enabled, &mut size);
            let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            bytes
        };
        assert!(reference == rust.s, "{name}, enabled={enabled}, limit={limit}: {}",
            first_diff(&reference, &rust.s));
    }
}

#[repr(C)]
struct Operation {
    kind: HighsInt,
    which: HighsInt,
    first: HighsInt,
    second: HighsInt,
    value: HighsInt,
}

#[test]
fn variable_bound_aggregation_matches_both_sides_and_postsolve() {
    use highs_rust::highs::Highs;
    use highs_rust::lp_data::hconst::{HighsVarType, K_PRESOLVE_RULE_COUNT, K_PRESOLVE_RULE_ENUMERATION};
    use highs_rust::lp_data::highs_lp::HighsLp;
    use highs_rust::lp_data::highs_status::HighsStatus;
    use highs_rust::lp_data::hstruct::HighsSolution;
    extern "C" {
        fn oracle9b_variable_bound_aggregation(upper: bool, size: *mut usize) -> *mut std::ffi::c_char;
    }

    for upper in [false, true] {
        let direction = if upper { 1.0 } else { -1.0 };
        let (lo, hi) = if upper { (f64::NEG_INFINITY, 10.0) } else { (0.0, f64::INFINITY) };
        let mut model = HighsLp::new();
        model.num_col_ = 3;
        model.num_row_ = 3;
        model.col_cost_ = vec![-direction, -5.0, -6.0];
        model.col_lower_ = vec![0.0, 0.0, 0.0];
        model.col_upper_ = vec![10.0, 1.0, 1.0];
        model.row_lower_ = vec![f64::NEG_INFINITY, lo, lo];
        model.row_upper_ = vec![1.0, hi, hi];
        model.integrality_ = vec![HighsVarType::Continuous, HighsVarType::Integer, HighsVarType::Integer];
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = vec![0, 2, 4, 6];
        model.a_matrix_.index_ = vec![1, 2, 1, 0, 2, 0];
        model.a_matrix_.value_ = vec![1.0, 1.0, direction * 3.25, 1.0, direction * 4.125, 1.0];
        let mut highs = Highs::new();
        let rules = ((1 << K_PRESOLVE_RULE_COUNT) - 1) ^ (1 << K_PRESOLVE_RULE_ENUMERATION);
        assert_eq!(highs.set_option_value_bool("output_flag", false), HighsStatus::Ok);
        assert_eq!(highs.set_option_value_bool("presolve_rule_logging", true), HighsStatus::Ok);
        assert_eq!(highs.set_option_value_int("threads", 1), HighsStatus::Ok);
        assert_eq!(highs.set_option_value_int("presolve_rule_off", rules), HighsStatus::Ok);
        assert_eq!(highs.set_option_value_string("solver", "simplex"), HighsStatus::Ok);
        assert_eq!(highs.set_option_value_string("presolve", "on"), HighsStatus::Ok);
        assert_eq!(highs.pass_model_lp(model), HighsStatus::Ok);
        let mut out = Dump::default();
        out.i("presolve", highs.presolve() as i64);
        out.i("presolve_status", *highs.get_model_presolve_status() as i64);
        for rule in &highs.get_presolve_log().rule {
            out.i("rule_call", rule.call as i64);
            out.i("rule_col_removed", rule.col_removed as i64);
            out.i("rule_row_removed", rule.row_removed as i64);
        }
        let lp = highs.get_presolved_lp();
        assert_eq!((lp.num_row_, lp.num_col_), (2, 3));
        for record in highs.get_presolve_reduction_trace() {
            out.vi("reduction", &record);
        }
        out.s.extend(dump_model(highs.get_presolved_model()));
        out.vi("cols", &highs.get_presolve_orig_cols_index()[..lp.num_col_ as usize]);
        out.vi("rows", &highs.get_presolve_orig_rows_index()[..lp.num_row_ as usize]);
        let point = HighsSolution { col_value: vec![if upper { 54.0 } else { 26.0 }, 1.0, 0.0], value_valid: true, ..HighsSolution::default() };
        out.i("postsolve", highs.postsolve(&point) as i64);
        out.i("status", *highs.get_model_status() as i64);
        out.i("pivots", highs.get_info().simplex_iteration_count as i64);
        let point = highs.get_solution();
        out.i("primal_valid", i64::from(point.value_valid));
        out.i("dual_valid", i64::from(point.dual_valid));
        out.i("basis_valid", i64::from(highs.get_basis().valid));
        out.d("objective", highs.get_objective_value());
        out.vd("col_value", &point.col_value);
        out.vd("row_value", &point.row_value);
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle9b_variable_bound_aggregation(upper, &mut size);
            let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            bytes
        };
        assert!(reference == out.s, "upper={upper}: {}", first_diff(&reference, &out.s));
    }
}

#[test]
fn fourier_motzkin_exports_projected_row_and_lifts_the_point() {
    use highs_rust::highs::Highs;
    use highs_rust::lp_data::hconst::{HighsVarType, K_PRESOLVE_RULE_COUNT, K_PRESOLVE_RULE_FOURIER_MOTZKIN};
    use highs_rust::lp_data::highs_lp::HighsLp;
    use highs_rust::lp_data::highs_status::HighsStatus;
    use highs_rust::lp_data::hstruct::HighsSolution;

    extern "C" {
        fn oracle9b_fourier_motzkin(size: *mut usize) -> *mut std::ffi::c_char;
    }
    let mut highs = Highs::new();
    let rules = ((1 << K_PRESOLVE_RULE_COUNT) - 1) ^ (1 << K_PRESOLVE_RULE_FOURIER_MOTZKIN);
    assert_eq!(highs.set_option_value_bool("output_flag", false), HighsStatus::Ok);
    assert_eq!(highs.set_option_value_bool("presolve_rule_logging", true), HighsStatus::Ok);
    assert_eq!(highs.set_option_value_int("threads", 1), HighsStatus::Ok);
    assert_eq!(highs.set_option_value_int("presolve_reduction_limit", 1), HighsStatus::Ok);
    assert_eq!(highs.set_option_value_int("presolve_rule_off", rules), HighsStatus::Ok);
    assert_eq!(highs.set_option_value_string("solver", "simplex"), HighsStatus::Ok);
    assert_eq!(highs.set_option_value_string("presolve", "on"), HighsStatus::Ok);
    let mut model = HighsLp::new();
    model.num_col_ = 3;
    model.num_row_ = 2;
    model.col_cost_ = vec![0.0, -3.0, -2.0];
    model.col_lower_ = vec![f64::NEG_INFINITY, 0.0, 0.0];
    model.col_upper_ = vec![f64::INFINITY, 1.0, 1.0];
    model.row_lower_ = vec![f64::NEG_INFINITY, 2.25];
    model.row_upper_ = vec![4.75, f64::INFINITY];
    model.integrality_ = vec![HighsVarType::Continuous, HighsVarType::Integer, HighsVarType::Integer];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 2, 3, 4];
    model.a_matrix_.index_ = vec![0, 1, 0, 1];
    model.a_matrix_.value_ = vec![1.0, 1.0, 2.5, -1.0];
    assert_eq!(highs.pass_model_lp(model), HighsStatus::Ok);
    let mut out = Dump::default();
    out.i("presolve", highs.presolve() as i64);
    out.i("presolve_status", *highs.get_model_presolve_status() as i64);
    for rule in &highs.get_presolve_log().rule {
        out.i("rule_call", rule.call as i64);
        out.i("rule_col_removed", rule.col_removed as i64);
        out.i("rule_row_removed", rule.row_removed as i64);
    }
    let lp = highs.get_presolved_lp();
    assert_eq!((lp.num_row_, lp.num_col_), (1, 2));
    for record in highs.get_presolve_reduction_trace() {
        out.vi("reduction", &record);
    }
    out.s.extend(dump_model(highs.get_presolved_model()));
    out.vi("cols", &highs.get_presolve_orig_cols_index()[..lp.num_col_ as usize]);
    out.vi("rows", &highs.get_presolve_orig_rows_index()[..lp.num_row_ as usize]);
    let point = HighsSolution { col_value: vec![1.0, 0.0], value_valid: true, ..HighsSolution::default() };
    out.i("postsolve", highs.postsolve(&point) as i64);
    out.i("status", *highs.get_model_status() as i64);
    out.i("pivots", highs.get_info().simplex_iteration_count as i64);
    let point = highs.get_solution();
    out.i("primal_valid", i64::from(point.value_valid));
    out.i("dual_valid", i64::from(point.dual_valid));
    out.i("basis_valid", i64::from(highs.get_basis().valid));
    out.d("objective", highs.get_objective_value());
    out.vd("col_value", &point.col_value);
    out.vd("row_value", &point.row_value);
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle9b_fourier_motzkin(&mut size);
        let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        bytes
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

extern "C" {
    fn phase9b_hash_tree(
        ops: *const Operation,
        len: usize,
        pair_keys: bool,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

fn compare<K: HighsHashable + Eq + Clone>(
    pair_keys: bool,
    make_key: impl Fn(&Operation) -> K,
    dump_key: impl Fn(&K, &mut Vec<u64>),
) {
    assert_eq!(
        unsafe { oracle_highsint_bytes() } as usize,
        std::mem::size_of::<HighsInt>()
    );
    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x8910);
    for trial in 0..6 * scale {
        let mut order: Vec<_> = (0..116).collect();
        random.shuffle(&mut order);
        let mut ops = Vec::new();
        let make_op = |kind, which, first, value| Operation {
            kind,
            which,
            first: first - 50,
            second: (first * 11) % 17,
            value,
        };
        // Build both trees across all four size classes and the branch split.
        for &i in &order {
            ops.push(make_op(0, 0, i, 10 * i + 1));
            if (trial % 4 == 1 && i % 2 == 0) || (trial % 4 != 1 && i % 3 == 0) {
                ops.push(make_op(0, 1, i, 10 * i + 2));
            }
        }
        // Shrink in a different order with duplicate insertions and updates.
        random.shuffle(&mut order);
        for &i in &order {
            if i % 2 == 0 {
                ops.push(make_op(2, 0, i, 10 * i + 3));
            }
            ops.push(make_op(3, 1, i, 1 - i));
            ops.push(make_op(1, 0, i, 0));
        }
        ops.push(make_op(5, 0, 17, 0));
        ops.push(make_op(4, 1, 17, 0));

        let mut trees = [
            HighsHashTree::<K, HighsInt>::default(),
            HighsHashTree::default(),
        ];
        let mut rust = Vec::new();
        let mut offsets = Vec::new();
        for op in &ops {
            let [t0, t1] = &mut trees;
            let (tree, other) = if op.which == 0 { (t0, t1) } else { (t1, t0) };
            let key = make_key(op);
            offsets.push(rust.len());
            match op.kind {
                0 => rust.push(u64::from(tree.insert(key.clone(), op.value))),
                1 => tree.erase(&key),
                2 => {
                    let (p, added) = tree.insert_or_get(key.clone(), op.value);
                    rust.push(u64::from(added));
                    if !added {
                        *p = op.value;
                    }
                }
                3 => {
                    let p = tree.find_mut(&key);
                    rust.push(u64::from(p.is_some()));
                    if let Some(p) = p {
                        *p = op.value;
                    }
                }
                4 => tree.clear(),
                5 => tree.clone_from(other),
                _ => unreachable!(),
            }
            rust.push(u64::from(tree.is_empty()));
            let value = tree.find(&key);
            rust.push(u64::from(tree.contains(&key)));
            if let Some(&v) = value {
                rust.push(v as u64);
            }
            let common = tree.find_common(other);
            rust.push(u64::from(common.is_some()));
            if let Some((key, &value)) = common {
                dump_key(key, &mut rust);
                rust.push(value as u64);
            }
            let next = rust.len();
            rust.push(0);
            tree.for_each(|k, &v| {
                rust[next] += 1;
                dump_key(k, &mut rust);
                rust.push(v as u64);
                false
            });
            tree.for_each(|k, &v| {
                dump_key(k, &mut rust);
                rust.push(v as u64);
                v % 3 == 0
            });
        }
        let mut cpp = vec![0; rust.len()];
        // Each stream has valid tree selectors and fixed-size inputs.
        let len = unsafe {
            phase9b_hash_tree(
                ops.as_ptr(),
                ops.len(),
                pair_keys,
                cpp.as_mut_ptr(),
                cpp.len(),
            )
        };
        assert_eq!(len, rust.len(), "trial {trial}");
        if let Some(i) = rust.iter().zip(&cpp).position(|(r, c)| r != c) {
            let step = offsets.partition_point(|&offset| offset <= i) - 1;
            panic!(
                "trial {trial} step {step}, word {i}: Rust {} C++ {}",
                rust[i], cpp[i]
            );
        }
    }
}

#[test]
fn integer_hash_tree_matches_presolver_order() {
    compare(false, |op| op.first, |key, trace| trace.push(*key as u64));
}

#[test]
fn pair_hash_tree_matches_probing_order() {
    compare(
        true,
        |op| CxxPair::new(op.first, op.second),
        |key, trace| trace.extend([key.first as u64, key.second as u64]),
    );
}

#[repr(C)]
struct CppSubstitution {
    subst: HighsInt,
    stay: HighsInt,
    scale: f64,
    offset: f64,
}

extern "C" {
    fn phase9b_postsolve_substitutions(
        reductions: *const CppSubstitution,
        nreductions: usize,
        values: *mut f64,
        ncols: HighsInt,
    );
}

#[test]
fn postsolve_reverses_rowless_doubletons_in_order() {
    use highs_rust::mip::highs_domain_change::HighsSubstitution;
    use highs_rust::presolve::highs_postsolve_stack::undo_conflict_graph_substitutions;

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x2981);
    for trial in 0..16 * scale {
        let mut rust = [0.0; 8];
        rust[7] = if trial % 2 == 0 { 0.0 } else { 1.0 };
        let mut reductions = Vec::new();
        let mut expected = rust;
        for substcol in (0..7).rev() {
            let staycol = substcol + 1 + random.integer_sup(7 - substcol);
            let scale = if trial % 4 == 0 { -1.0 } else { 1.0 };
            let offset = if scale == -1.0 { 1.0 } else { 0.0 };
            expected[substcol as usize] = offset + scale * expected[staycol as usize];
            reductions.push(HighsSubstitution {
                substcol,
                staycol,
                scale,
                offset,
            });
        }
        reductions.reverse();
        let mut cpp = rust;
        let cpp_reductions: Vec<_> = reductions
            .iter()
            .map(|r| CppSubstitution {
                subst: r.substcol,
                stay: r.staycol,
                scale: r.scale,
                offset: r.offset,
            })
            .collect();
        // The chain refers only to valid columns in the original coordinates.
        unsafe {
            phase9b_postsolve_substitutions(
                cpp_reductions.as_ptr(),
                cpp_reductions.len(),
                cpp.as_mut_ptr(),
                cpp.len() as HighsInt,
            )
        };
        undo_conflict_graph_substitutions(&reductions, &mut rust);
        assert_eq!(
            rust.map(f64::to_bits),
            cpp.map(f64::to_bits),
            "trial {trial}"
        );
        assert_eq!(rust, expected, "integer recovery trial {trial}");
    }
}

extern "C" {
    fn phase9b_mip_prefix(kind: i32, limit: HighsInt, out: *mut u64, capacity: usize) -> usize;
    fn phase9b_compact_maps(out: *mut u64, capacity: usize) -> usize;
}

#[test]
fn postsolve_maps_keep_original_ids_and_row_types_across_compactions() {
    use highs_rust::presolve::highs_postsolve_stack::{OrigRowType, PostsolveIndexMaps};

    let mut maps = PostsolveIndexMaps::new(6, 8);
    maps.set_row_type(2, OrigRowType::Cut);
    maps.set_row_type(4, OrigRowType::Appended);
    let mut expected = [0; 80];
    // The pinned shim emits the complete transcript into this bounded array.
    let n = unsafe { phase9b_compact_maps(expected.as_mut_ptr(), expected.len()) };
    let mut tape: Vec<u64> = Vec::new();
    for (r, c) in [
        (&[0, -1, 1, -1, 2, 3][..], &[0, 1, -1, 2, -1, 3, 4, 5][..]),
        (&[-1, 0, 1, -1][..], &[-1, 0, 1, -1, 2, 3][..]),
    ] {
        maps.compress(r, c);
        tape.extend(maps.rows().iter().chain(maps.columns()).map(|&i| i as u64));
        tape.extend((0..maps.rows().len()).map(|i| maps.row_type(i as HighsInt) as u64));
        tape.extend(
            (0..maps.columns().len())
                .map(|i| u64::from(maps.is_col_linearly_transformable(i as HighsInt))),
        );
    }
    assert_eq!(tape, &expected[..n]);
}

#[test]
fn public_mip_presolve_prefix_compacts_and_lifts_mixed_domains() {
    use highs_rust::highs::Highs;
    use highs_rust::lp_data::hconst::{
        HighsModelStatus, HighsPresolveStatus as Pre, HighsVarType, ObjSense,
    };
    use highs_rust::lp_data::highs_lp::HighsLp;
    use highs_rust::lp_data::highs_status::HighsStatus as Call;
    use highs_rust::lp_data::hstruct::HighsSolution;

    for kind in 0..11 {
        let scaling_only = (8..=9).contains(&kind);
        let mut model = HighsLp::new();
        model.num_col_ = 3;
        model.num_row_ = 2;
        model.sense_ = if kind == 1 {
            ObjSense::Maximize
        } else {
            ObjSense::Minimize
        };
        model.offset_ = 0.25;
        model.col_cost_ = vec![2.0, -3.0, 0.5];
        model.col_lower_ = vec![if kind == 2 { 0.1 } else { 0.01 }, -10.0, 4.0];
        model.col_upper_ = vec![if kind == 2 { 0.2 } else { 5.99 }, 10.0, 4.0];
        model.integrality_ = vec![
            HighsVarType::Integer,
            HighsVarType::Continuous,
            HighsVarType::Integer,
        ];
        model.row_lower_ = vec![-f64::INFINITY, -2.0];
        model.row_upper_ = vec![-4.1, 6.0];
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = vec![0, 1, 2, 2];
        model.a_matrix_.index_ = vec![0, 1];
        model.a_matrix_.value_ = vec![-2.0, 2.0];
        if kind == 3 {
            model.col_lower_ = vec![0.0, 0.0, 4.0];
            model.col_upper_ = vec![1.0, 0.25, 4.0];
            model.row_upper_[0] = -1.5;
            model.a_matrix_.start_ = vec![0, 1, 3, 3];
            model.a_matrix_.index_ = vec![0, 0, 1];
            model.a_matrix_.value_ = vec![-2.0, 1.0, 2.0];
        }
        if kind == 4 {
            // An untouched integer column with fractional bounds: a
            // reduction limit of one publishes its rounded domain.
            model.num_col_ = 4;
            model.col_cost_.push(0.0);
            model.col_lower_.push(0.4);
            model.col_upper_.push(7.6);
            model.integrality_.push(HighsVarType::Integer);
            model.a_matrix_.start_.push(2);
        }
        if (5..=7).contains(&kind) {
            model.num_col_ = 2;
            model.num_row_ = 1;
            model.col_cost_ = vec![1.0, 2.0];
            model.col_lower_ = vec![0.0, 0.0];
            model.col_upper_ = vec![5.0, 5.0];
            model.integrality_.truncate(2);
            if kind != 5 {
                model.integrality_[1] = HighsVarType::Integer;
            }
            model.row_lower_ = vec![if kind == 7 { 3.0 } else { 8.0 }];
            model.row_upper_ = model.row_lower_.clone();
            model.set_matrix_dimensions();
            model.a_matrix_.start_ = vec![0, 1, 2];
            model.a_matrix_.index_ = vec![0, 0];
            model.a_matrix_.value_ = vec![2.0, if kind == 5 { 3.0 } else { 4.0 }];
        }
        if scaling_only {
            model.num_col_ = 4;
            model.col_cost_ = vec![0.0; 4];
            model.col_lower_ = vec![0.0; 4];
            model.col_upper_ = vec![5.0; 4];
            model.integrality_ = vec![
                HighsVarType::Integer,
                HighsVarType::Continuous,
                HighsVarType::Continuous,
                HighsVarType::Continuous,
            ];
            model.row_lower_ = vec![-2.0, -10.0];
            model.row_upper_ = vec![f64::INFINITY, 6.0];
            model.set_matrix_dimensions();
            model.a_matrix_.start_ = vec![0, 1, 3, 5, 6];
            model.a_matrix_.index_ = vec![0, 1, 0, 0, 1, 1];
            model.a_matrix_.value_ = vec![
                if kind == 9 { 2e-9 } else { 1.0 },
                4.0, 8.0, 1.0, 0.25, 2.0,
            ];
        }
        if kind == 10 {
            model.col_cost_ = vec![1.0; 3];
            model.col_lower_ = vec![0.0; 3];
            model.col_upper_ = vec![20.0; 3];
            model.integrality_ = vec![
                HighsVarType::Integer,
                HighsVarType::Integer,
                HighsVarType::Continuous,
            ];
            model.row_lower_ = vec![f64::NEG_INFINITY; 2];
            model.row_upper_ = vec![5.2, 1.0];
            model.a_matrix_.start_ = vec![0, 1, 2, 3];
            model.a_matrix_.index_ = vec![0, 0, 1];
            model.a_matrix_.value_ = vec![2.0, 4.0, 1.0];
        }
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(highs.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(
            highs.set_option_value_string("presolve", if scaling_only { "off" } else { "on" }),
            Call::Ok
        );
        assert_ne!(highs.pass_model_lp(model.clone()), Call::Error);
        let limits: &[HighsInt] = if kind == 10 { &[1] } else { &[1, -1] };
        for &limit in limits {
            assert_eq!(
                highs.set_option_value_int("presolve_reduction_limit", limit),
                Call::Ok
            );
            let mut reference = [0; 512];
            // The pinned presolver runs the same model and publishes a complete transcript.
            let n =
                unsafe { phase9b_mip_prefix(kind, limit, reference.as_mut_ptr(), reference.len()) };
            let mut rust = vec![highs.presolve() as i64 as u64];
            let status = *highs.get_model_presolve_status();
            rust.push(status as u64);
            assert_eq!(
                status,
                if kind == 2 || kind == 7 {
                    Pre::Infeasible
                } else if limit == 1 || scaling_only {
                    Pre::Reduced
                } else {
                    Pre::ReducedToEmpty
                }
            );
            if matches!(status, Pre::Reduced | Pre::ReducedToEmpty) {
                let lp = highs.get_presolved_lp();
                rust.extend([lp.num_col_ as u64, lp.num_row_ as u64, lp.offset_.to_bits()]);
                for v in [
                    &lp.col_cost_,
                    &lp.col_lower_,
                    &lp.col_upper_,
                    &lp.row_lower_,
                    &lp.row_upper_,
                    &lp.a_matrix_.value_,
                ] {
                    rust.push(v.len() as u64);
                    rust.extend(v.iter().map(|&x| x.to_bits()));
                }
                for v in [
                    &lp.a_matrix_.start_[..],
                    &lp.a_matrix_.index_[..],
                    highs.get_presolve_orig_cols_index(),
                    highs.get_presolve_orig_rows_index(),
                ] {
                    rust.push(v.len() as u64);
                    rust.extend(v.iter().map(|&x| x as u64));
                }
                rust.extend(lp.integrality_.iter().map(|&v| v as u64));
                if kind == 10 {
                    assert_eq!(lp.a_matrix_.value_, [1.0, 2.0]);
                    assert_eq!(lp.row_upper_, [2.0]);
                    assert_eq!(lp.col_upper_, [2.0, 1.0]);
                }
                if scaling_only {
                    let scaled = HighsSolution {
                        value_valid: true,
                        col_value: vec![1.0, 1.0, 0.125, 0.25],
                        ..HighsSolution::default()
                    };
                    rust.push(highs.postsolve(&scaled) as i64 as u64);
                    let solution = highs.get_solution();
                    assert!(solution.value_valid);
                    assert_eq!(solution.col_value, [1.0, 1.0, 1.0, 0.5]);
                    rust.push(u64::from(solution.value_valid));
                    rust.extend(
                        solution.col_value.iter()
                            .chain(&solution.row_value)
                            .map(|&x| x.to_bits()),
                    );
                } else if status == Pre::ReducedToEmpty {
                    rust.push(highs.postsolve(&HighsSolution::default()) as i64 as u64);
                    rust.push(*highs.get_model_status() as u64);
                    let solution = highs.get_solution();
                    assert!(solution.value_valid);
                    assert_eq!(
                        solution.col_value,
                        match kind {
                            1 => vec![5.0, -1.0, 4.0],
                            3 => vec![1.0, 0.25, 4.0],
                            4 => vec![3.0, 3.0, 4.0, 1.0],
                            5 | 6 => vec![4.0, 0.0],
                            _ => vec![3.0, 3.0, 4.0],
                        }
                    );
                    rust.push(u64::from(solution.value_valid));
                    rust.extend(
                        solution
                            .col_value
                            .iter()
                            .chain(&solution.row_value)
                            .map(|&x| x.to_bits()),
                    );
                    rust.push(highs.get_info().objective_function_value.to_bits());
                    assert_eq!(
                        highs.get_info().objective_function_value,
                        match kind {
                            1 => 15.25,
                            3 => 3.5,
                            5 | 6 => 4.25,
                            _ => -0.75,
                        }
                    );
                    let mut cold = Highs::new();
                    assert_eq!(cold.set_option_value_bool("output_flag", false), Call::Ok);
                    assert_eq!(cold.set_option_value_int("threads", 1), Call::Ok);
                    assert_eq!(cold.set_option_value_string("presolve", "on"), Call::Ok);
                    assert_ne!(cold.pass_model_lp(model.clone()), Call::Error);
                    let call = cold.run();
                    assert_eq!(call, Call::Ok);
                    assert_eq!(*cold.get_model_status(), HighsModelStatus::Optimal);
                    let point = cold.get_solution();
                    let info = cold.get_info();
                    rust.extend([
                        call as i64 as u64,
                        *cold.get_model_status() as u64,
                        u64::from(point.value_valid),
                    ]);
                    rust.extend(
                        point
                            .col_value
                            .iter()
                            .chain(&point.row_value)
                            .map(|&x| x.to_bits()),
                    );
                    rust.extend([
                        info.objective_function_value.to_bits(),
                        info.mip_dual_bound.to_bits(),
                        info.mip_gap.to_bits(),
                        info.mip_node_count as u64,
                        info.simplex_iteration_count as u64,
                    ]);
                    // The whole info record, the dual and basis flags.
                    rust.extend([
                        info.valid as i64 as u64,
                        info.simplex_iteration_count as i64 as u64,
                        info.ipm_iteration_count as i64 as u64,
                        info.crossover_iteration_count as i64 as u64,
                        info.pdlp_iteration_count as i64 as u64,
                        info.qp_iteration_count as i64 as u64,
                        info.primal_solution_status as i64 as u64,
                        info.dual_solution_status as i64 as u64,
                        info.basis_validity as i64 as u64,
                        info.centring_status as i64 as u64,
                        info.mip_node_count as i64 as u64,
                        info.num_primal_infeasibilities as i64 as u64,
                        info.num_semi_infeasibilities as i64 as u64,
                        info.num_dual_infeasibilities as i64 as u64,
                        info.num_relative_primal_infeasibilities as i64 as u64,
                        info.num_relative_dual_infeasibilities as i64 as u64,
                        info.num_primal_residual_errors as i64 as u64,
                        info.num_dual_residual_errors as i64 as u64,
                        info.num_relative_primal_residual_errors as i64 as u64,
                        info.num_relative_dual_residual_errors as i64 as u64,
                        info.num_complementarity_violations as i64 as u64,
                    ]);
                    rust.extend([
                        info.objective_function_value.to_bits(),
                        info.mip_dual_bound.to_bits(),
                        info.mip_gap.to_bits(),
                        info.max_integrality_violation.to_bits(),
                        info.max_primal_infeasibility.to_bits(),
                        info.sum_primal_infeasibilities.to_bits(),
                        info.max_semi_infeasibility.to_bits(),
                        info.sum_semi_infeasibilities.to_bits(),
                        info.max_dual_infeasibility.to_bits(),
                        info.sum_dual_infeasibilities.to_bits(),
                        info.max_relative_primal_infeasibility.to_bits(),
                        info.max_relative_dual_infeasibility.to_bits(),
                        info.max_primal_residual_error.to_bits(),
                        info.max_dual_residual_error.to_bits(),
                        info.max_relative_primal_residual_error.to_bits(),
                        info.max_relative_dual_residual_error.to_bits(),
                        info.max_complementarity_violation.to_bits(),
                        info.primal_dual_objective_error.to_bits(),
                        // (primal_dual_integral integrates the gap over
                        // wall-clock time)
                    ]);
                    rust.push(u64::from(point.dual_valid));
                    rust.push(u64::from(cold.get_basis().valid));
                }
            }
            assert_eq!(
                rust,
                &reference[..n],
                "kind {kind}, reduction limit {limit}"
            );
        }
    }
}

/// The MIP routes are admitted only where they reproduce the reference
/// completely; elsewhere they must report the missing port.
#[test]
fn mip_routes_outside_the_admitted_domain_report_not_ported() {
    use highs_rust::embed::{guarded, Outside};
    use highs_rust::highs::Highs;
    use highs_rust::lp_data::highs_status::HighsStatus as Call;
    use std::panic::AssertUnwindSafe;
    let instances =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let not_ported = |result: Result<Call, Outside>, what: &str| match result {
        Err(Outside::NotPorted(text)) => assert!(text.contains(what), "{text}"),
        other => panic!("expected not ported ({what}), got {other:?}"),
    };
    // Presolve off can transform continuous columns, as for flugpl.
    // With no column transforms egout publishes the original model.
    use highs_rust::lp_data::hconst::HighsPresolveStatus as Pre;
    for (model, status) in [("flugpl.mps", Pre::Reduced), ("egout.mps", Pre::NotReduced)] {
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(highs.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(highs.set_option_value_string("presolve", "off"), Call::Ok);
        assert_ne!(highs.read_model(instances.join(model).to_str().unwrap()), Call::Error);
        assert_eq!(guarded(AssertUnwindSafe(|| highs.presolve())).ok(), Some(Call::Ok));
        assert_eq!(*highs.get_model_presolve_status(), status);
    }
    // A MIP that presolve reduces to empty: the cold route reproduces the
    // reference's results but not its MIP report, so it needs output off.
    let mut model = highs_rust::lp_data::highs_lp::HighsLp::default();
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.offset_ = 0.25;
    model.col_cost_ = vec![2.0, -3.0];
    model.col_lower_ = vec![0.01, -10.0];
    model.col_upper_ = vec![5.99, 10.0];
    model.integrality_ = vec![
        highs_rust::lp_data::hconst::HighsVarType::Integer,
        highs_rust::lp_data::hconst::HighsVarType::Continuous,
    ];
    model.row_lower_ = vec![f64::NEG_INFINITY];
    model.row_upper_ = vec![-4.1];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 1];
    model.a_matrix_.index_ = vec![0];
    model.a_matrix_.value_ = vec![-2.0];
    for (output, file) in [(true, ""), (false, "mip-improving.sol")] {
        let mut cold = Highs::new();
        assert_eq!(cold.set_option_value_bool("output_flag", output), Call::Ok);
        assert_eq!(cold.set_option_value_bool("log_to_console", false), Call::Ok);
        assert_eq!(cold.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(cold.set_option_value_string("mip_improving_solution_file", file), Call::Ok);
        assert_ne!(cold.pass_model_lp(model.clone()), Call::Error);
        not_ported(guarded(AssertUnwindSafe(|| cold.run())), "HighsMipSolver (Phase 11)");
    }
    let mut cold = Highs::new();
    assert_eq!(cold.set_option_value_bool("output_flag", false), Call::Ok);
    assert_eq!(cold.set_option_value_int("threads", 1), Call::Ok);
    assert_ne!(cold.pass_model_lp(model), Call::Error);
    assert_eq!(guarded(AssertUnwindSafe(|| cold.run())).ok(), Some(Call::Ok));
    // A MIP presolve the port cannot complete (here a developer rule test)
    // reports the remaining passes as not ported.
    let mut highs = Highs::new();
    assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
    assert_eq!(highs.set_option_value_int("threads", 1), Call::Ok);
    assert_eq!(highs.set_option_value_int("presolve_rule_test", 1), Call::Ok);
    assert_ne!(highs.read_model(instances.join("egout.mps").to_str().unwrap()), Call::Error);
    not_ported(guarded(AssertUnwindSafe(|| highs.presolve())), "remaining passes");
    // The MIP passes do not print the reference's developer summaries, so
    // the public MIP presolve refuses developer logging unless the serial
    // backend is enabled.
    for serial in [false, true] {
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("log_to_console", false), Call::Ok);
        assert_eq!(highs.set_option_value_int("log_dev_level", 1), Call::Ok);
        assert_eq!(highs.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(highs.set_option_value_bool("rust_serial_mip", serial), Call::Ok);
        assert_ne!(highs.read_model(instances.join("egout.mps").to_str().unwrap()), Call::Error);
        let result = guarded(AssertUnwindSafe(|| highs.presolve()));
        if serial {
            assert_eq!(result.ok(), Some(Call::Ok));
        } else {
            not_ported(result, "developer log");
        }
    }
    // A MIP that presolve reduces to empty, started from a feasible
    // solution: the start is handled by the serial backend only.
    for serial in [false, true] {
        let mut empty = Highs::new();
        assert_eq!(empty.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(empty.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(empty.set_option_value_string("mip_lp_solver", "simplex"), Call::Ok);
        assert_eq!(empty.set_option_value_double("mip_rel_gap", 0.0), Call::Ok);
        assert_eq!(empty.set_option_value_double("mip_abs_gap", 0.0), Call::Ok);
        assert_eq!(empty.set_option_value_bool("rust_serial_mip", serial), Call::Ok);
        let mut lp = highs_rust::lp_data::highs_lp::HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![1.0, 1.0];
        lp.col_lower_ = vec![0.0; 2];
        lp.col_upper_ = vec![3.0; 2];
        lp.integrality_ = vec![highs_rust::lp_data::hconst::HighsVarType::Integer; 2];
        lp.row_lower_ = vec![1.0];
        lp.row_upper_ = vec![2.0];
        lp.set_matrix_dimensions();
        lp.a_matrix_.start_ = vec![0, 1, 1];
        lp.a_matrix_.index_ = vec![0];
        lp.a_matrix_.value_ = vec![1.0];
        assert_ne!(empty.pass_model_lp(lp), Call::Error);
        let mut start = highs_rust::lp_data::hstruct::HighsSolution::default();
        start.col_value = vec![2.0, 1.0];
        assert_ne!(empty.set_solution(&start), Call::Error);
        let result = guarded(AssertUnwindSafe(|| empty.run()));
        if serial {
            assert_eq!(result.ok(), Some(Call::Ok));
        } else {
            not_ported(result, "HighsMipSolver (Phase 11)");
        }
    }
    // A MIP the root closures prove (presolve off): without the opt-in it
    // reports "not ported" like any other MIP that is not reduced to empty.
    for serial in [false, true] {
        let mut root = Highs::new();
        assert_eq!(root.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(root.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(root.set_option_value_string("presolve", "off"), Call::Ok);
        assert_eq!(root.set_option_value_string("mip_lp_solver", "simplex"), Call::Ok);
        assert_eq!(root.set_option_value_bool("rust_serial_mip", serial), Call::Ok);
        let mut knapsack = highs_rust::lp_data::highs_lp::HighsLp::default();
        knapsack.num_col_ = 2;
        knapsack.num_row_ = 1;
        knapsack.col_cost_ = vec![-3.0, -5.0];
        knapsack.col_lower_ = vec![0.0; 2];
        knapsack.col_upper_ = vec![1.0; 2];
        knapsack.integrality_ = vec![highs_rust::lp_data::hconst::HighsVarType::Integer; 2];
        knapsack.row_lower_ = vec![f64::NEG_INFINITY];
        knapsack.row_upper_ = vec![1.75];
        knapsack.set_matrix_dimensions();
        knapsack.a_matrix_.start_ = vec![0, 1, 2];
        knapsack.a_matrix_.index_ = vec![0, 0];
        knapsack.a_matrix_.value_ = vec![1.0, 1.0];
        assert_ne!(root.pass_model_lp(knapsack), Call::Error);
        let result = guarded(AssertUnwindSafe(|| root.run()));
        if serial {
            assert_eq!(result.ok(), Some(Call::Ok));
        } else {
            not_ported(result, "HighsMipSolver (Phase 11)");
        }
    }
    // A MIP that needs a search: options alone (no gap, no improving
    // solutions saved) do not select the serial backend, which does not
    // replay the reference's tree; the port-only option does.
    for serial in [false, true] {
        let mut search = Highs::new();
        assert_eq!(search.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(search.set_option_value_int("threads", 1), Call::Ok);
        assert_eq!(search.set_option_value_double("mip_rel_gap", 0.0), Call::Ok);
        assert_eq!(search.set_option_value_double("mip_abs_gap", 0.0), Call::Ok);
        assert_eq!(search.set_option_value_bool("rust_serial_mip", serial), Call::Ok);
        let mut current = !serial;
        assert_eq!(search.get_bool_option_values("rust_serial_mip", Some(&mut current), None), Call::Ok);
        assert_eq!(current, serial);
        assert_ne!(search.read_model(instances.join("flugpl.mps").to_str().unwrap()), Call::Error);
        let result = guarded(AssertUnwindSafe(|| search.run()));
        if serial {
            assert_eq!(result.ok(), Some(Call::Ok));
            assert_eq!(
                *search.get_model_status(),
                highs_rust::lp_data::hconst::HighsModelStatus::Optimal
            );
        } else {
            not_ported(result, "HighsMipSolver (Phase 11)");
        }
    }
}
