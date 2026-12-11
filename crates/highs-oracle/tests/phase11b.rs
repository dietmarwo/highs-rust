//! Oracle replay of the mutable simplex relaxation before live separation.

use highs_oracle::dump::{dump_model, first_diff, Dump};
use highs_rust::highs::Highs;
use highs_rust::lp_data::hconst::{HighsVarType, ObjSense, K_HIGHS_I_INF};
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_status::HighsStatus as Call;
use highs_rust::mip::highs_analytic_center::PendingAnalyticCenter;
use highs_rust::mip::highs_clique_table::HighsCliqueTable;
use highs_rust::mip::highs_clique_table::CliqueVar;
use highs_rust::mip::highs_cut_pool::HighsCutPool;
use highs_rust::mip::highs_domain::{BoundHistory, Reason};
use highs_rust::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use highs_rust::mip::highs_implications::HighsImplications;
use highs_rust::mip::highs_lp_relaxation::{DualProof, HighsLpRelaxation, LpCuts, LpResolveModel, LpRow};
use highs_rust::mip::highs_node_queue::OpenNode;
use highs_rust::mip::highs_pseudocost::HighsPseudocost;
use highs_rust::mip::highs_search::SearchPath;
use highs_rust::util::highs_int::HighsInt;
use std::ffi::{c_char, c_void, CString};
use std::path::Path;

extern "C" {
    fn oracle11b_relaxation(path: *const c_char, size: *mut usize) -> *mut c_char;
    fn oracle11b_resolve(path: *const c_char, size: *mut usize) -> *mut c_char;
    fn oracle11b_root_proof(maximize: i32, infeasible: i32, presolve: i32, trivial: i32, limit: i32, size: *mut usize) -> *mut c_char;
    fn oracle11b_formulation_and_proof(path: *const c_char, size: *mut usize) -> *mut c_char;
    fn oracle11b_search_path(mode: i32, size: *mut usize) -> *mut c_char;
    fn oracle11b_probing(path: *const c_char, dual_fixes: i32, size: *mut usize) -> *mut c_char;
    fn oracle11b_cut_pool(path: *const c_char, size: *mut usize) -> *mut c_char;
    fn free(ptr: *mut c_void);
}

#[test]
fn local_continuous_fixings_do_not_leak_into_a_sibling_lp() {
    use highs_rust::mip::highs_lp_relaxation::LpStatus;

    let mut model = HighsLp::new();
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.col_cost_ = vec![0.0, -1.0];
    model.col_lower_ = vec![0.0, 0.0];
    model.col_upper_ = vec![1.0, 4.0];
    model.row_lower_ = vec![0.0];
    model.row_upper_ = vec![0.0];
    model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 2];
    model.a_matrix_.index_ = vec![0, 0];
    model.a_matrix_.value_ = vec![-4.0, 1.0];

    let options = highs_rust::lp_data::highs_options::HighsOptions::default();
    let global = BoundHistory::new(model.col_lower_.clone(), model.col_upper_.clone(),
        &model.integrality_, options.mip_feasibility_tolerance).with_model_rows(&model, options.small_matrix_value);
    let indices = LpResolveModel::new(&model, &global);
    let cliques = HighsCliqueTable::new(2);
    let mut lp = HighsLpRelaxation::new(model.clone(), &model.col_lower_, &model.col_upper_, &options, false).unwrap();
    let mut local = BoundHistory::from_global_domain(&global);

    for (boundtype, value) in [(HighsBoundType::Upper, 0.0), (HighsBoundType::Lower, 1.0)] {
        local.change_bound(HighsDomainChange { column: 0, boundtype, boundval: value }, Reason::branching());
        local.propagate_model_rows(&cliques, None);
        assert_eq!((local.bounds().0[1], local.bounds().1[1]), (4.0 * value, 4.0 * value));
        assert_eq!(lp.resolve(&indices, &mut local, &cliques, None, || f64::INFINITY,
            K_HIGHS_I_INF, f64::INFINITY, |_, _| {}), LpStatus::Optimal);
        assert_eq!(lp.solver().get_solution().col_value, vec![value, 4.0 * value]);
        assert_eq!((lp.solver().get_lp().col_lower_[1], lp.solver().get_lp().col_upper_[1]), (0.0, 4.0));
        local.backtrack();
        assert_eq!(lp.flush_domain(&mut local, false), Call::Ok);
    }
}

#[test]
fn improving_limit_matches_reference_in_lattice_and_continuous_objectives() {
    use highs_rust::mip::highs_objective_function::HighsObjectiveFunction;
    extern "C" {
        fn oracle11b_improving_limit(integer: bool, incumbent: f64, offset: f64,
                                     absolute: f64, relative: f64) -> f64;
    }
    let options = highs_rust::lp_data::highs_options::HighsOptions::default();
    for integer in [false, true] {
        for offset in [-50.0, 0.0, 6.25] {
            let mut model = HighsLp::new();
            model.num_col_ = 2;
            model.offset_ = offset;
            model.col_cost_ = vec![2.5, 5.0];
            model.col_lower_ = vec![0.0, 0.0];
            model.col_upper_ = vec![4.0, 4.0];
            model.integrality_ = vec![
                HighsVarType::Integer,
                if integer { HighsVarType::Integer } else { HighsVarType::Continuous },
            ];
            let mut objective = HighsObjectiveFunction::new(&model);
            objective.check_integrality(options.small_matrix_value);
            for incumbent in [-1.0e20, -50.0, 0.0, 50.0, 1.0e20] {
                for (absolute, relative) in [(0.0, 0.0), (3.0, 0.0), (0.0, 0.11), (3.0, 0.2)] {
                    let expected = unsafe { oracle11b_improving_limit(integer, incumbent, offset, absolute, relative) };
                    let actual = objective.improving_limit(
                        incumbent, absolute, relative,
                        options.mip_feasibility_tolerance, options.small_matrix_value,
                    );
                    assert_eq!(expected.to_bits(), actual.to_bits());
                }
            }
        }
    }
}

#[test]
fn feasibility_jump_matches_reference_points_and_effort() {
    use highs_rust::mip::highs_feasibility_jump::{feasibility_jump, FeasibilityJumpResult};
    extern "C" {
        fn oracle11b_feasibility_jump(path: *const c_char, seed: i32, mode: i32, size: *mut usize) -> *mut c_char;
    }
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut found = [0; 3];
    for name in ["small_mip.mps", "flugpl.mps", "p0548.mps"] {
        let file = directory.join(name);
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(highs.read_model(file.to_str().unwrap()), Call::Ok);
        let path = CString::new(file.to_str().unwrap()).unwrap();
        for (mode, count) in found.iter_mut().enumerate() {
            let mut model = highs.get_lp().clone();
            model.sense_ = if mode == 2 { ObjSense::Maximize } else { ObjSense::Minimize };
            if mode == 0 {
                model.col_cost_.fill(0.0);
            }
            let start = (mode == 2).then(|| vec![1.0; model.num_col_ as usize]);
            for seed in [0, 17] {
                let mut options = (*highs.get_options()).clone();
                options.random_seed = seed;
                let result = feasibility_jump(&model, &options, start.as_deref(), || false);
                let mut out = Dump::default();
                if let FeasibilityJumpResult::Feasible { point, effort } = result {
                    out.i("effort", effort as i64);
                    out.vd("point", &point);
                    *count += 1;
                }
                let mut size = 0;
                let reference = unsafe {
                    let ptr = oracle11b_feasibility_jump(path.as_ptr(), seed as i32, mode as i32, &mut size);
                    let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
                    free(ptr.cast());
                    data
                };
                assert!(reference == out.s, "{name}, seed={seed}, mode={mode}: {}", first_diff(&reference, &out.s));
            }
        }
    }
    assert!(found.iter().all(|&count| (1..6).contains(&count)), "{found:?}");
}

#[test]
fn serial_cut_pool_matches_duplicates_selection_aging_and_slot_reuse() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances/p0548.mps");
    let mut highs = Highs::new();
    assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
    assert_eq!(highs.read_model(path.to_str().unwrap()), Call::Ok);
    let model = highs.get_lp();
    let mut pool = HighsCutPool::new(model.num_col_, 7, 4);
    let mut out = Dump::default();
    let add = |pool: &mut HighsCutPool, out: &mut Dump, mut columns: Vec<_>, mut values: Vec<_>, rhs, integral, conflict| {
        let cut = pool.add_cut(model.num_row_, model.num_nz(), &mut columns, &mut values, rhs, integral, true, conflict);
        out.i("added", cut.unwrap_or(-1) as i64);
        out.vi("sorted_indices", &columns);
        out.vd("sorted_values", &values);
        if let Some(cut) = cut {
            out.i("columns_linked", i64::from(pool.matrix().columns_linked(cut)));
            out.i("integral", i64::from(pool.row_is_integral(cut)));
        }
    };
    add(&mut pool, &mut out, vec![2, 0, 1], vec![1.0, 1.0, 1.0], 1.0, true, false);
    add(&mut pool, &mut out, vec![1, 2, 0], vec![2.0, 2.0, 2.0], 2.0, true, false);
    add(&mut pool, &mut out, vec![0, 1, 2], vec![1.0, 2.0, 1.0], 2.0, true, false);
    add(&mut pool, &mut out, vec![9, 8], vec![1.0, 1.0], 1.0, true, false);
    add(&mut pool, &mut out, vec![0, 5, 6], vec![-3.0, 5.0, 1.0], 1.0, true, true);
    add(&mut pool, &mut out, vec![7, 3], vec![1.0, 1.0], 1.25, false, false);
    add(&mut pool, &mut out, vec![8, 2], vec![1.5, 2.0], 1.5, false, false);
    let separate = |pool: &mut HighsCutPool, out: &mut Dump, value, release| {
        let point = vec![value; model.num_col_ as usize];
        let result = pool.separate(&point, &model.col_lower_, &model.col_upper_, highs.get_options().mip_feasibility_tolerance);
        let cuts = result.as_lp_cuts();
        out.vi("selected", cuts.index);
        out.vi("matrix_start", cuts.starts);
        out.vi("matrix_index", cuts.columns);
        out.vd("matrix_value", cuts.values);
        out.vd("upper", cuts.upper);
        out.i("cuts", pool.len() as i64);
        out.i("available", pool.available() as i64);
        if release {
            if let Some(&cut) = cuts.index.first() {
                pool.remove_from_lp(cut);
            }
        }
    };
    separate(&mut pool, &mut out, 0.8, true);
    separate(&mut pool, &mut out, 0.9, false);
    separate(&mut pool, &mut out, 0.0, false);
    for _ in 0..10 {
        pool.age();
    }
    out.i("after_aging", pool.len() as i64);
    add(&mut pool, &mut out, vec![6, 3], vec![1.0, 1.0], 1.0, true, false);
    separate(&mut pool, &mut out, 0.7, false);
    let path = CString::new(path.to_str().unwrap()).unwrap();
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_cut_pool(path.as_ptr(), &mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn two_sided_probing_matches_reference() {
    let instances = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let names = ["small_mip.mps", "flugpl.mps", "p0548.mps"];
    for (name, dual_fixes) in names.into_iter().flat_map(|name| [(name, false), (name, true)]) {
        let path = instances.join(name);
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(highs.read_model(path.to_str().unwrap()), Call::Ok);
        let model = highs.get_lp();
        let options = highs.get_options();
        let mut domain = BoundHistory::new(
            model.col_lower_.clone(), model.col_upper_.clone(), &model.integrality_, options.mip_feasibility_tolerance,
        ).with_model_rows(model, options.small_matrix_value);
        let mut cliques = HighsCliqueTable::new(model.num_col_ as usize);
        cliques.set_max_entries_from_nonzeros(model.num_nz());
        let mut implications = HighsImplications::new(model.num_col_ as usize, model.num_row_ as usize);
        let mut pseudocost = HighsPseudocost::new(model.num_col_ as usize, options.mip_pscost_minreliable);
        domain.propagate_model_rows(&cliques, Some(&implications));
        cliques.extract_model_cliques(model, &mut domain, &mut implications, true, options.small_matrix_value);
        domain.propagate_model_rows(&cliques, Some(&implications));
        cliques.cleanup_fixed(&mut domain, Some(&implications));
        if dual_fixes {
            domain.prepare_dual_fix_probing();
        }
        let mut out = Dump::default();
        let mut count = 0;
        for col in 0..model.num_col_ {
            if count == 10 || domain.infeasible() {
                break;
            }
            if !domain.is_binary(col) {
                continue;
            }
            for _ in 0..2 {
                let reductions = implications.probe(col, &mut domain, &mut cliques, &mut pseudocost, model.num_nz(), dual_fixes);
                out.i("column", col as i64);
                out.i("ran", i64::from(reductions.is_some()));
                out.i("reductions", reductions.unwrap_or(0) as i64);
                out.i("n_cliques", cliques.num_cliques() as i64);
                out.i("n_implications", implications.num_implications() as i64);
                out.d("down", pseudocost.avg_inferences(col as usize, false));
                out.d("up", pseudocost.avg_inferences(col as usize, true));
                out.vd("lower", domain.bounds().0);
                out.vd("upper", domain.bounds().1);
                for substitution in implications.substitutions() {
                    out.i("subst", substitution.substcol as i64);
                    out.i("stay", substitution.staycol as i64);
                    out.d("offset", substitution.offset);
                    out.d("scale", substitution.scale);
                }
            }
            count += 1;
        }
        let path = CString::new(path.to_str().unwrap()).unwrap();
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle11b_probing(path.as_ptr(), i32::from(dual_fixes), &mut size);
            let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            data
        };
        assert!(out.s == reference, "{name}, dual fixing {dual_fixes}: {}", first_diff(&reference, &out.s));
    }
}

#[test]
fn serial_branch_sibling_and_compressed_domain_match_reference() {
    compare_serial_search_path(0);
}

#[test]
fn serial_node_relaxation_and_pseudocost_match_reference() {
    compare_serial_search_path(1);
}

#[test]
fn strong_branching_trial_lp_iterate_matches_reference() {
    compare_serial_search_path(2);
}

#[test]
fn reliable_serial_dive_matches_reference_order_and_work_limit() {
    compare_serial_search_path(3);
}

#[test]
fn serial_frontier_restores_stashed_siblings_in_reference_queue_order() {
    compare_serial_search_path(4);
}

#[test]
fn reliable_depth_first_search_matches_the_reference_subtree_proof() {
    compare_serial_search_path(5);
}

#[test]
fn plunge_defers_sibling_in_reference_frontier_order() {
    compare_serial_search_path(7);
}

#[test]
fn strong_branch_selection_matches_reference_trial_work_and_child() {
    compare_serial_search_path(6);
}

#[test]
fn serial_frontier_matches_reference_worker_until_tree_exhaustion() {
    compare_serial_search_path(8);
}

fn compare_serial_search_path(mode: i32) {
    use highs_rust::mip::highs_node_queue::HighsNodeQueue;
    use highs_rust::mip::highs_search::NodeLimits;

    let evaluate = mode != 0;
    let mut model = HighsLp::new();
    model.num_col_ = 3;
    model.num_row_ = 1;
    model.col_cost_ = vec![1.0, 2.0, 0.0];
    model.col_lower_ = vec![0.0; 3];
    model.col_upper_ = vec![4.0; 3];
    model.row_lower_ = vec![if evaluate { 3.0 } else { 1.0 }];
    model.row_upper_ = vec![if evaluate { 10.0 } else { f64::INFINITY }];
    model.integrality_ = vec![HighsVarType::Integer; 3];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 2, 2];
    model.a_matrix_.index_ = vec![0, 0];
    model.a_matrix_.value_ = vec![if evaluate { 2.0 } else { 1.0 }; 2];
    if mode == 6 {
        model.num_col_ = 5;
        model.num_row_ = 2;
        model.col_cost_ = vec![1.0, 2.0, 3.0, 4.0, 0.125];
        model.col_lower_ = vec![0.0; 5];
        model.col_upper_ = vec![4.0; 5];
        model.row_lower_ = vec![3.0, 3.0];
        model.row_upper_ = vec![10.0, 10.0];
        model.integrality_ = vec![HighsVarType::Integer; 5];
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = vec![0, 1, 2, 3, 4, 4];
        model.a_matrix_.index_ = vec![0, 0, 1, 1];
        model.a_matrix_.value_ = vec![2.0; 4];
    }
    let columns = model.num_col_ as usize;
    let options = highs_rust::lp_data::highs_options::HighsOptions::default();
    let domain = BoundHistory::new(
        model.col_lower_.clone(),
        model.col_upper_.clone(),
        &model.integrality_,
        options.mip_feasibility_tolerance,
    )
    .with_model_rows(&model, options.small_matrix_value);
    let mut relaxation =
        HighsLpRelaxation::new(model.clone(), &model.col_lower_, &model.col_upper_, &options, false)
            .ok()
            .expect("simplex relaxation");
    let cliques = HighsCliqueTable::new(columns);
    let mut path = SearchPath::new(&domain);
    path.install(
        &OpenNode {
            changes: vec![HighsDomainChange { column: model.num_col_ - 1, boundtype: HighsBoundType::Lower, boundval: 1.0 }],
            branchings: vec![0],
            lower_bound: 0.0,
            estimate: 0.0,
            depth: 4,
        },
        &cliques, None, false,
    );
    let mut out = Dump::default();
    let save = |path: &SearchPath<'_>, out: &mut Dump| {
        let (lo, hi) = path.domain.bounds();
        out.i("depth", path.depth() as i64);
        out.vd("lower", lo);
        out.vd("upper", hi);
        let (changes, branches) = path.domain.reduced_stack();
        for change in changes {
            out.i("column", change.column as i64);
            out.i("side", change.boundtype as i64);
            out.d("bound", change.boundval);
        }
        out.vi("branchings", &branches);
    };
    let mut branch = HighsDomainChange { column: 0, boundtype: HighsBoundType::Upper, boundval: 1.0 };
    if mode == 7 {
        let indices = LpResolveModel::new(&model, &domain);
        path.open_child(branch, 1.5, &cliques, None);
        path.cutoff_node();
        let mut deferred = Vec::new();
        let continues = path.backtrack_plunge(
            &mut relaxation, &indices, &cliques, None,
            NodeLimits { lp: f64::INFINITY, cutoff: f64::INFINITY, optimality: 1.5, heuristic: false },
            &mut deferred, |_, _| {},
        );
        assert!(!continues);
        assert_eq!(deferred.len(), 1);
        out.i("continues", i64::from(continues));
        out.i("open nodes", deferred.len() as i64);
        let mut queue = HighsNodeQueue::new(3);
        for (node, count) in deferred {
            out.i("count weight", i64::from(count));
            out.i("stashed depth", node.depth as i64);
            out.d("stashed lower bound", node.lower_bound);
            queue.insert(node);
        }
        let (_, node) = queue.pop_best_bound().unwrap();
        path.install(&node, &cliques, None, false);
        save(&path, &mut out);
    } else if evaluate {
        let model_indices = LpResolveModel::new(&model, &domain);
        let mut cuts = HighsCutPool::new(model.num_col_, options.mip_pool_age_limit, options.mip_pool_soft_limit);
        let mut pseudocost = HighsPseudocost::new(columns, options.mip_pscost_minreliable);
        if mode == 5 || mode == 8 {
            use highs_rust::mip::highs_objective_function::HighsObjectiveFunction;
            use highs_rust::mip::highs_search::SerialSearchStop;
            let mut objective = HighsObjectiveFunction::new(&model);
            objective.check_integrality(options.small_matrix_value);
            pseudocost.set_min_reliable(0);
            pseudocost.add_observation(0, 0.5, 2.0);
            pseudocost.add_observation(0, -0.5, 0.25);
            let mut limits = NodeLimits { lp: f64::INFINITY, cutoff: f64::INFINITY,
                optimality: f64::INFINITY, heuristic: true };
            let mut incumbent = Vec::new();
            let mut upper = f64::INFINITY;
            let propose = |point: &[f64], value: f64, limits: &mut NodeLimits| {
                    if value < upper && model_indices.check_solution(point, options.mip_feasibility_tolerance) {
                        upper = value;
                        incumbent = point.to_vec();
                        let cutoff = objective.improving_limit(
                            value, 0.0, 0.0, options.mip_feasibility_tolerance, options.small_matrix_value,
                        );
                        limits.cutoff = cutoff;
                        limits.optimality = cutoff;
                        limits.lp = objective.lp_objective_limit(cutoff, options.mip_feasibility_tolerance);
                    }
            };
            let nodes = if mode == 5 {
                path.solve_depth_first_reliably(
                    &mut relaxation, &model_indices, &cliques, None, &mut cuts, &HighsNodeQueue::new(3),
                    &mut pseudocost, || f64::INFINITY, 16, 16, &mut limits, &[], options.small_matrix_value,
                    |_, _| {}, propose,
                ).unwrap()
            } else {
                let mut queue = HighsNodeQueue::new(3);
                queue.insert(path.stash());
                path = SearchPath::new(&domain);
                let limited = path.run_serial_frontier(
                    &mut relaxation, &model_indices, &cliques, None, &mut cuts, &mut queue,
                    &mut pseudocost, || f64::INFINITY, 0, 16, &mut limits, &[], options.small_matrix_value,
                    None, |_, _| {}, |_, _, _| panic!("zero node limit"),
                ).unwrap();
                assert_eq!(limited.stop, SerialSearchStop::NodeLimit);
                assert_eq!(limited.nodes, 0);
                assert_eq!(queue.active_len(), 1);
                let solved = path.run_serial_frontier(
                    &mut relaxation, &model_indices, &cliques, None, &mut cuts, &mut queue,
                    &mut pseudocost, || f64::INFINITY, 16, 16, &mut limits, &[], options.small_matrix_value,
                    None, |_, _| {}, propose,
                ).unwrap();
                assert_eq!(solved.stop, SerialSearchStop::Exhausted);
                out.i("leaves", solved.leaves);
                out.d("frontier bound", solved.lower_bound);
                solved.nodes
            };
            assert!(nodes > 1 && path.nodes.is_empty());
            assert_eq!(upper, 2.0);
            out.i("nodes", nodes);
            out.i("pivots", relaxation.simplex_iterations as i64);
            out.i("frontier remains", i64::from(!path.nodes.is_empty()));
            out.vd("incumbent", &incumbent);
            out.d("upper bound", upper);
        } else if mode == 3 || mode == 4 {
            pseudocost.set_min_reliable(0);
            pseudocost.add_observation(0, 0.5, 2.0);
            pseudocost.add_observation(0, -0.5, 0.25);
            let mut limits = NodeLimits { lp: f64::INFINITY, cutoff: f64::INFINITY,
                optimality: f64::INFINITY, heuristic: true };
            let (result, nodes) = path.dive_reliable(
                &mut relaxation, &model_indices, &cliques, None, &mut cuts, &HighsNodeQueue::new(3),
                &mut pseudocost, || f64::INFINITY, 2, &mut limits, &[], options.small_matrix_value,
                |_| {}, |_, _, _| panic!("fractional relaxation"),
            ).unwrap();
            out.i("result", result as i64);
            out.i("nodes", nodes);
            out.i("pivots", relaxation.simplex_iterations as i64);
            out.vd("point", &relaxation.solver().get_solution().col_value);
            save(&path, &mut out);
            if mode == 4 {
                let stashed = path.stash_open_nodes(
                    &mut relaxation, &model_indices, &cliques, None, limits.cutoff, |_, _| {},
                ).unwrap();
                assert!(stashed.len() > 1);
                out.i("open", stashed.len() as i64);
                let mut queue = HighsNodeQueue::new(3);
                for (node, count_weight) in stashed {
                    out.i("count weight", i64::from(count_weight));
                    out.i("stashed depth", node.depth as i64);
                    queue.insert(node);
                }
                out.d("queue lower bound", queue.best_lower_bound());
                while let Some((_, node)) = queue.pop_best() {
                    out.d("node lower bound", node.lower_bound);
                    out.d("node estimate", node.estimate);
                    path.install(&node, &cliques, None, false);
                    save(&path, &mut out);
                    path.cutoff_node();
                    assert!(!path.backtrack(&mut relaxation, &cliques, None, limits.cutoff, false, |_, _| {}));
                }
            }
        } else {
        for visit in 0..if mode == 2 || mode == 6 { 1 } else { 2 } {
            if visit == 1 {
                pseudocost.set_min_reliable(0);
                pseudocost.add_observation(0, 0.5, 2.0);
                pseudocost.add_observation(0, -0.5, 0.25);
                let result = path.branch_reliable(
                    &relaxation, &HighsNodeQueue::new(3), &mut pseudocost, &cliques, None,
                    &[], options.small_matrix_value, true,
                ).expect("reliable pseudocost branch");
                out.i("branch", result as i64);
            }
            let result = path.evaluate_relaxation(
                &mut relaxation, &model_indices, &cliques, None, &mut cuts, &mut pseudocost,
                || f64::INFINITY,
                NodeLimits { lp: f64::INFINITY, cutoff: f64::INFINITY, optimality: f64::INFINITY, heuristic: true },
                |_| {}, |_, _, _| panic!("fractional relaxation"),
            ).unwrap();
            let node = path.nodes.last().unwrap();
            out.i("result", result as i64);
            out.d("lower_bound", node.lower_bound);
            out.d("estimate", node.estimate);
            out.i("pivots", relaxation.simplex_iterations as i64);
            out.vd("point", &relaxation.solver().get_solution().col_value);
            out.d("inferences", pseudocost.avg_inferences(0, false));
            save(&path, &mut out);
        }
        if mode == 6 {
            use highs_rust::mip::highs_objective_function::HighsObjectiveFunction;
            let mut objective = HighsObjectiveFunction::new(&model);
            objective.check_integrality(options.small_matrix_value);
            let mut limits = NodeLimits { lp: f64::INFINITY, cutoff: f64::INFINITY,
                optimality: f64::INFINITY, heuristic: true };
            let mut incumbent = Vec::new();
            let mut upper = f64::INFINITY;
            let (result, trial_pivots) = path.branch_with_strong_trials(
                &mut relaxation, &model_indices, &cliques, None, &mut cuts, &HighsNodeQueue::new(columns),
                &mut pseudocost, || f64::INFINITY, 25000, &mut limits, &[], options.small_matrix_value,
                |_| {}, |point, value, limits| {
                    if value < upper && model_indices.check_solution(point, options.mip_feasibility_tolerance) {
                        upper = value;
                        incumbent = point.to_vec();
                        let cutoff = objective.improving_limit(
                            value, 0.0, 0.0, options.mip_feasibility_tolerance, options.small_matrix_value,
                        );
                        limits.cutoff = cutoff;
                        limits.optimality = cutoff;
                        limits.lp = objective.lp_objective_limit(cutoff, options.mip_feasibility_tolerance);
                    }
                },
            ).unwrap();
            assert!(trial_pivots > 0);
            out.i("branch", result as i64);
            out.i("trial pivots", trial_pivots as i64);
            out.i("total pivots", relaxation.simplex_iterations as i64);
            out.vd("incumbent", &incumbent);
            out.d("up cost", pseudocost.pseudocost(0, 1.5, true));
            out.d("down cost", pseudocost.pseudocost(0, 1.5, false));
            out.d("child lower bound", path.nodes.last().unwrap().lower_bound);
            out.vd("point", &relaxation.solver().get_solution().col_value);
            save(&path, &mut out);
        } else if mode == 2 {
            let directions = [(HighsBoundType::Upper, 1.0), (HighsBoundType::Lower, 2.0), (HighsBoundType::Lower, 5.0)];
            let trials = directions.map(|(boundtype, boundval)| HighsDomainChange { column: 0, boundtype, boundval });
            let samples = path.sample_strong_branches(
                &mut relaxation, &model_indices, &cliques, None, &trials,
                || f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY,
            ).unwrap();
            for sample in samples {
                out.i("trial inferences", sample.inferences as i64);
                out.i("trial status", sample.status as i64);
                out.d("trial objective", sample.objective);
                out.vd("trial point", &sample.point);
                out.i("trial pivots", sample.simplex_iterations as i64);
            }
            out.i("restored pivots", relaxation.simplex_iterations as i64);
            out.vd("restored point", &relaxation.solver().get_solution().col_value);
            save(&path, &mut out);
        } else {
            path.cutoff_node();
            let sibling = path.backtrack(&mut relaxation, &cliques, None, f64::INFINITY, true, |_, _| {});
            out.i("sibling", i64::from(sibling));
            save(&path, &mut out);
        }
        }
    } else {
        save(&path, &mut out);
        path.open_child(branch, 1.5, &cliques, None);
        branch.boundval = 0.0;
        path.domain.change_bound(branch, Reason::unspecified());
        path.domain.propagate_model_rows(&cliques, None);
        save(&path, &mut out);
        for _ in 0..2 {
            path.cutoff_node();
            let sibling = path.backtrack(&mut relaxation, &cliques, None, f64::INFINITY, false, |_, _| {});
            out.i("sibling", i64::from(sibling));
            save(&path, &mut out);
        }
    }
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_search_path(mode, &mut size);
        assert!(size > 0);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn formulation_cliques_and_lp_dual_proofs_match_reference() {
    let instances =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for name in ["small_mip.mps", "flugpl.mps", "p0548.mps"] {
        let instance = instances.join(name);
        let path = instance.to_str().unwrap();
        let mut reader = Highs::new();
        assert_eq!(reader.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(reader.read_model(path), Call::Ok);
        let lp = reader.get_lp();
        let options = reader.get_options();
        let epsilon = options.small_matrix_value;
        let make_domain = || BoundHistory::new(
            lp.col_lower_.clone(), lp.col_upper_.clone(), &lp.integrality_,
            options.mip_feasibility_tolerance,
        );
        let mut global = make_domain().with_model_rows(lp, epsilon);
        let mut local = make_domain();
        let mut relaxation =
            HighsLpRelaxation::new(lp.clone(), &lp.col_lower_, &lp.col_upper_, &options, false)
                .ok()
                .expect("simplex relaxation");
        let mut out = Dump::default();
        let mut dump_proof = |proof: Option<DualProof>| {
            out.i("proof", i64::from(proof.is_some()));
            if let Some(proof) = proof {
                out.vi("columns", &proof.columns);
                out.vd("values", &proof.values);
                out.d("rhs", proof.rhs);
            }
        };
        relaxation.run(f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY);
        dump_proof(relaxation.objective_dual_proof(&global, -5.0, epsilon));
        for col in 0..lp.num_col_ {
            local.change_bound(
                HighsDomainChange {
                    column: col,
                    boundtype: HighsBoundType::Upper,
                    boundval: lp.col_lower_[col as usize],
                },
                Reason::unspecified(),
            );
        }
        assert_ne!(relaxation.flush_domain(&mut local, true), Call::Error);
        let result = relaxation.run(f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY);
        let infeasibility = relaxation.infeasibility_dual_proof(&global, epsilon);
        if infeasibility.is_some() {
            assert_eq!(result.model_status, highs_rust::lp_data::hconst::HighsModelStatus::Infeasible);
        }
        dump_proof(infeasibility);
        let mut cliques = HighsCliqueTable::new(lp.num_col_ as usize);
        cliques.set_max_entries_from_nonzeros(lp.num_nz());
        let mut implications = HighsImplications::new(lp.num_col_ as usize, lp.num_row_ as usize);
        global.propagate_model_rows(&cliques, Some(&implications));
        cliques.extract_model_cliques(lp, &mut global, &mut implications, true, epsilon);
        global.propagate_model_rows(&cliques, Some(&implications));
        cliques.cleanup_fixed(&mut global, Some(&implications));
        let (lo, hi) = global.bounds();
        out.i("infeasible", i64::from(global.infeasible()));
        out.vd("lower", lo);
        out.vd("upper", hi);
        out.i("cliques", cliques.num_cliques() as i64);
        out.i("entries", cliques.num_entries() as i64);
        for col in 0..lp.num_col_ {
            for val in [false, true] {
                out.i("literal_count", cliques.num_literal_cliques(CliqueVar { col, val }) as i64);
            }
        }
        for substitution in cliques.substitutions() {
            out.i("substitute", substitution.substcol as i64);
            out.i("replacement", substitution.replace.col as i64);
            out.i("value", i64::from(substitution.replace.val));
        }
        let path = CString::new(path).unwrap();
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle11b_formulation_and_proof(path.as_ptr(), &mut size);
            assert!(size > 0);
            let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            data
        };
        assert!(reference == out.s, "{name}: {}", first_diff(&reference, &out.s));
    }
}

#[test]
fn live_entry_point_reports_root_proof_in_both_objective_senses() {
    for (maximize, infeasible, presolve, trivial, limit) in [false, true].into_iter().flat_map(|maximize| {
        [(maximize, false, false, 0, 0), (maximize, true, false, 0, 0), (maximize, true, true, 0, 0),
            (maximize, false, false, 1, 0), (maximize, false, false, 2, 0),
            (maximize, false, false, 0, 1), (maximize, false, false, 0, 2),
            (maximize, false, false, 0, 3), (maximize, false, false, 0, 4),
            (maximize, false, false, 0, 5), (maximize, false, false, 0, 6),
            (maximize, true, false, 0, 4), (maximize, false, false, 3, 0), (maximize, false, false, 4, 0)]
    }) {
        let mut highs = Highs::new();
        assert_eq!(highs.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(highs.set_option_value_int("threads", 1), Call::Ok);
        // The root closures run only with the serial backend enabled: on
        // other models they do not yet match the reference.
        assert_eq!(highs.set_option_value_bool("rust_serial_mip", true), Call::Ok);
        assert_eq!(highs.set_option_value_string("presolve", if presolve { "on" } else { "off" }), Call::Ok);
        assert_eq!(highs.set_option_value_string("mip_lp_solver", "simplex"), Call::Ok);
        match limit {
            1 | 5 | 6 => assert_eq!(highs.set_option_value_int("mip_max_nodes", 0), Call::Ok),
            2 => assert_eq!(highs.set_option_value_int("mip_max_leaves", 0), Call::Ok),
            3 => assert_eq!(highs.set_option_value_double("time_limit", 0.0), Call::Ok),
            _ => {}
        }
        let mut lp = HighsLp::new();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = if maximize { vec![3.0, 5.0] } else { vec![-3.0, -5.0] };
        lp.sense_ = if maximize { ObjSense::Maximize } else { ObjSense::Minimize };
        lp.offset_ = 13.0;
        lp.col_lower_ = vec![0.0; 2];
        lp.col_upper_ = vec![1.0; 2];
        lp.row_lower_ = vec![f64::NEG_INFINITY];
        lp.row_upper_ = vec![1.75];
        lp.integrality_ = vec![HighsVarType::Integer; 2];
        lp.set_matrix_dimensions();
        lp.a_matrix_.start_ = vec![0, 1, 2];
        lp.a_matrix_.index_ = vec![0, 0];
        lp.a_matrix_.value_ = vec![1.0, 1.0];
        if trivial != 0 {
            assert_eq!(highs.set_option_value_bool("mip_heuristic_run_feasibility_jump", false), Call::Ok);
            lp.row_lower_ = vec![1.0];
            lp.row_upper_ = vec![f64::INFINITY];
            if trivial == 2 {
                lp.col_cost_ = vec![0.0, 0.0];
            }
            if trivial >= 3 {
                assert_eq!(highs.set_option_value_bool("mip_detect_symmetry", false), Call::Ok);
                assert_eq!(highs.set_option_value_bool("mip_root_presolve_only", true), Call::Ok);
                assert_eq!(highs.set_option_value_bool("mip_find_analytic_centre", false), Call::Ok);
                assert_eq!(highs.set_option_value_int("random_seed", 17), Call::Ok);
                lp.num_row_ = 2;
                let cost = if trivial == 3 { 1.0 } else { 10.0 };
                lp.col_cost_ = vec![if maximize { cost } else { -cost }, 0.0];
                lp.col_upper_ = vec![1.0, 2.0];
                lp.row_lower_ = vec![f64::NEG_INFINITY, -1.0];
                lp.row_upper_ = vec![0.0, 1.05];
                lp.integrality_[1] = HighsVarType::Continuous;
                lp.set_matrix_dimensions();
                lp.a_matrix_.start_ = vec![0, 2, 4];
                lp.a_matrix_.index_ = vec![0, 1, 0, 1];
                lp.a_matrix_.value_ = vec![2.0, 1.0, -1.0, 1.0];
            }
        }
        if infeasible {
            lp.num_row_ = 2;
            lp.row_lower_.push(2.0);
            lp.row_upper_.push(f64::INFINITY);
            lp.set_matrix_dimensions();
            lp.a_matrix_.start_ = vec![0, 2, 4];
            lp.a_matrix_.index_ = vec![0, 1, 0, 1];
            lp.a_matrix_.value_ = vec![1.0; 4];
        }
        assert_eq!(highs.pass_model_lp(lp), Call::Ok);
        let callback = std::rc::Rc::new(std::cell::RefCell::new(Dump::default()));
        if limit >= 4 {
            use highs_rust::lp_data::hconst::K_CALLBACK_MIP_INTERRUPT;
            let dump = callback.clone();
            assert_eq!(highs.set_callback(Some(std::rc::Rc::new(move |kind, message, data, input| {
                let mut dump = dump.borrow_mut();
                dump.i("callback type", i64::from(kind));
                dump.i("check limits", i64::from(message == b"MIP check limits"));
                dump.i("callback time valid", i64::from(data.running_time.is_finite() && data.running_time >= 0.0));
                dump.i("callback nodes", data.mip_node_count);
                dump.i("callback lp iterations", data.mip_total_lp_iterations);
                dump.d("callback objective", data.objective_function_value);
                dump.d("callback primal bound", data.mip_primal_bound);
                dump.d("callback dual bound", data.mip_dual_bound);
                dump.d("callback gap", data.mip_gap);
                input.user_interrupt = limit != 6;
            }))), Call::Ok);
            assert_eq!(highs.start_callback(K_CALLBACK_MIP_INTERRUPT), Call::Ok);
        }
        let status = highs.run();
        let mut out = Dump::default();
        out.s.extend_from_slice(&callback.borrow().s);
        out.i("call", status as i64);
        out.i("status", *highs.get_model_status() as i64);
        let info = highs.get_info();
        out.i("nodes", info.mip_node_count);
        out.i("pivots", info.simplex_iteration_count as i64);
        out.d("objective", info.objective_function_value);
        out.d("bound", info.mip_dual_bound);
        out.i("gap_nan", i64::from(info.mip_gap.is_nan()));
        if !info.mip_gap.is_nan() {
            out.d("gap", info.mip_gap);
        }
        out.i("has_point", i64::from(highs.get_solution().value_valid));
        out.vd("column_value", &highs.get_solution().col_value);
        out.vd("row_value", &highs.get_solution().row_value);
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle11b_root_proof(i32::from(maximize), i32::from(infeasible), i32::from(presolve), trivial, limit, &mut size);
            assert!(size > 0);
            let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            data
        };
        assert!(reference == out.s, "maximize={maximize}, infeasible={infeasible}, presolve={presolve}, trivial={trivial}, limit={limit}: {}", first_diff(&reference, &out.s));
    }
}

#[test]
fn serial_resolve_and_analytic_center_match_reference() {
    let instances =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for name in ["small_mip.mps", "flugpl.mps", "p0548.mps"] {
        let instance = instances.join(name);
        let path = instance.to_str().unwrap();
        let mut reader = Highs::new();
        assert_eq!(reader.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(reader.read_model(path), Call::Ok);
        let mut lp = reader.get_lp().clone();
        lp.offset_ = 13.0;
        let options = reader.get_options();
        let mut domain = BoundHistory::new(
            lp.col_lower_.clone(),
            lp.col_upper_.clone(),
            &lp.integrality_,
            options.mip_feasibility_tolerance,
        )
        .with_model_rows(&lp, options.small_matrix_value);
        let cliques = HighsCliqueTable::new(lp.num_col_ as usize);
        let mut relaxation =
            HighsLpRelaxation::new(lp.clone(), &lp.col_lower_, &lp.col_upper_, &options, true)
                .ok()
                .expect("simplex relaxation");
        let model = LpResolveModel::new(&lp, &domain);
        let center = PendingAnalyticCenter::start(&lp);
        let status = relaxation.resolve(
            &model, &mut domain, &cliques, None, || f64::INFINITY, K_HIGHS_I_INF,
            f64::INFINITY, |_, _| {},
        );
        let tolerance = options.mip_feasibility_tolerance;
        let mut pseudocost = HighsPseudocost::new(lp.num_col_ as usize, options.mip_pscost_minreliable);
        for col in 0..lp.num_col_ as usize {
            pseudocost.add_observation(col, 0.25, 1.0 + col as f64);
            pseudocost.add_observation(col, -0.75, 2.0 + col as f64);
        }
        let estimate = relaxation.best_estimate(&model, &pseudocost, tolerance);
        let degeneracy = relaxation.degeneracy(&domain);
        let center = center.finish(f64::INFINITY, None);
        center.apply_fixings(&lp, &mut domain, &cliques, None, true);
        let mut out = Dump::default();
        out.i("status", status as i64);
        out.d("objective", relaxation.objective);
        out.d("average_iterations", relaxation.average_iterations);
        out.d("best_estimate", estimate);
        out.d("lp_degeneracy", degeneracy);
        for &(col, value) in &relaxation.fractional {
            out.i("fractional_column", col as i64);
            out.d("fractional_value", value);
        }
        out.i("center_status", center.status as i64);
        out.vd("center", &center.values);
        let (lower, upper) = domain.bounds();
        out.vd("domain_lower", lower);
        out.vd("domain_upper", upper);
        let path = CString::new(path).unwrap();
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle11b_resolve(path.as_ptr(), &mut size);
            assert!(size > 0);
            let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            data
        };
        assert!(reference == out.s, "{name}: {}", first_diff(&reference, &out.s));
    }
}

#[test]
fn simplex_relaxation_replays_bounds_cuts_and_iteration_limits() {
    let instances =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for model in ["small_mip.mps", "flugpl.mps", "p0548.mps"] {
        let path = instances.join(model);
        let path = path.to_str().unwrap();
        let mut reader = Highs::new();
        assert_eq!(reader.set_option_value_bool("output_flag", false), Call::Ok);
        assert_eq!(reader.read_model(path), Call::Ok);
        let mut lp = reader.get_lp().clone();
        lp.offset_ = 13.0;
        let mut domain = BoundHistory::new(
            lp.col_lower_.clone(),
            lp.col_upper_.clone(),
            &lp.integrality_,
            reader.get_options().mip_feasibility_tolerance,
        );
        let mut relaxation = HighsLpRelaxation::new(
            lp.clone(),
            &lp.col_lower_,
            &lp.col_upper_,
            &reader.get_options(),
            true,
        )
        .ok()
        .expect("simplex relaxation");
        let mut out = Dump::default();
        let solve = |relaxation: &mut HighsLpRelaxation, limit, out: &mut Dump| {
            let result = relaxation.run(f64::INFINITY, limit, f64::INFINITY);
            let solver = relaxation.solver();
            out.i("call", result.call_status as i64);
            out.i("status", result.model_status as i64);
            out.i(
                "iterations",
                solver.get_info().simplex_iteration_count as i64,
            );
            out.i("basis_valid", i64::from(solver.get_basis().valid));
            out.d("objective", solver.get_objective_value());
            let point = solver.get_solution();
            out.i("point_valid", i64::from(point.value_valid));
            out.i("dual_valid", i64::from(point.dual_valid));
            if point.value_valid {
                out.vd("column_value", &point.col_value);
                out.vd("row_value", &point.row_value);
            }
            if point.dual_valid {
                out.vd("column_dual", &point.col_dual);
                out.vd("row_dual", &point.row_dual);
            }
            out.s.extend(dump_model(solver.get_model()));
        };
        solve(&mut relaxation, K_HIGHS_I_INF, &mut out);
        relaxation.finish_root_presolve();
        if lp.col_upper_[0] > lp.col_lower_[0] {
            domain.change_bound(
                HighsDomainChange {
                    column: 0,
                    boundtype: HighsBoundType::Upper,
                    boundval: lp.col_lower_[0],
                },
                Reason::unspecified(),
            );
            assert_eq!(relaxation.flush_domain(&mut domain, true), Call::Ok);
            assert!(domain.changed_cols().is_empty());
            solve(&mut relaxation, 0, &mut out);
            solve(&mut relaxation, K_HIGHS_I_INF, &mut out);
        }
        assert_eq!(
            relaxation.add_cuts(LpCuts {
                pool: &[0, 0],
                index: &[3, 5],
                lower: &[f64::NEG_INFINITY; 2],
                upper: &[4.0, lp.col_upper_[1] + 1.0],
                starts: &[0, 2, 3],
                columns: &[0, 1, 1],
                values: &[1.0, 1.0, 1.0],
            }),
            Call::Ok
        );
        solve(&mut relaxation, K_HIGHS_I_INF, &mut out);
        assert_eq!(
            relaxation.rows()[lp.num_row_ as usize..],
            [
                LpRow::Cut { pool: 0, index: 3 },
                LpRow::Cut { pool: 0, index: 5 }
            ]
        );
        assert_eq!(relaxation.remove_cuts(vec![lp.num_row_ + 1]), Call::Ok);
        assert_eq!(
            relaxation.rows()[lp.num_row_ as usize..],
            [LpRow::Cut { pool: 0, index: 3 }]
        );
        solve(&mut relaxation, K_HIGHS_I_INF, &mut out);
        let path = CString::new(path).unwrap();
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle11b_relaxation(path.as_ptr(), &mut size);
            assert!(size > 0);
            let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            data
        };
        assert!(
            reference == out.s,
            "{model}: {}",
            first_diff(&reference, &out.s)
        );
    }
}

#[test]
fn serial_root_replays_cut_pool_insertion_resolve_and_aging() {
    compare_serial_root_cut_replay(false);
}

#[test]
fn lifted_binary_cover_matches_reference_through_root_resolve() {
    compare_serial_root_cut_replay(true);
}

fn compare_serial_root_cut_replay(generate: bool) {
    use highs_rust::mip::highs_lp_aggregator::HighsLpAggregator;
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    use highs_rust::mip::highs_transformed_lp::HighsTransformedLp;
    extern "C" {
        fn oracle11b_root_cuts(generate: bool, size: *mut usize) -> *mut c_char;
    }

    let mut model = HighsLp::new();
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.col_cost_ = vec![-3.0, -5.0];
    model.col_lower_ = vec![0.0, 0.0];
    model.col_upper_ = vec![1.0, 1.0];
    model.row_lower_ = vec![f64::NEG_INFINITY];
    model.row_upper_ = vec![3.0];
    model.integrality_ = vec![HighsVarType::Integer; 2];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 2];
    model.a_matrix_.index_ = vec![0, 0];
    model.a_matrix_.value_ = vec![2.0, 2.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_lp_age_limit = 1;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    let mut out = Dump::default();
    let dump = |root: &RootRelaxation<'_>, out: &mut Dump| {
        out.i("status", root.lp.status as i64);
        out.d("objective", root.lp.objective);
        out.i("pivots", root.lp.simplex_iterations as i64);
        out.vd("point", &root.lp.solver().get_solution().col_value);
        out.i("cuts", root.cuts.len() as i64);
        out.i("available", root.cuts.available() as i64);
        out.i("rows", root.lp.rows().len() as i64);
        for row in 0..root.lp.rows().len() {
            let (lo, hi) = root.lp.slack_bounds(row as _, &root.domain, &root.cuts).unwrap();
            out.d("slack_lower", lo);
            out.d("slack_upper", hi);
        }
        let mut aggregate = HighsLpAggregator::new(&root.lp);
        aggregate.add_row(0, 0.5);
        aggregate.add_row(0, -0.5);
        if root.lp.rows().len() > 1 {
            aggregate.add_row(root.lp.rows().len() as highs_rust::util::highs_int::HighsInt - 1, 0.25);
        }
        let (lo, hi) = root.domain.bounds();
        let (columns, values) = aggregate.aggregation(lo, hi, options.small_matrix_value, true);
        out.vi("aggregation_cols", &columns);
        out.vd("aggregation_values", &values);
        let mut transformed = HighsTransformedLp::from_simple_bounds(
            &root.lp, &root.domain, &root.cuts, &root.implications, options.small_matrix_value,
        ).unwrap();
        for positive in [false, true] {
            let last_slack = root.lp.solver().get_lp().num_col_ + root.lp.rows().len() as highs_rust::util::highs_int::HighsInt - 1;
            let result = transformed.transform(vec![0, 1, last_slack], vec![3.0, -2.0, -1.0], 1.25, positive, false);
            out.i("transform", i64::from(result.is_some()));
            if let Some(result) = result {
                out.vi("transformed_columns", &result.columns);
                out.vd("transformed_values", &result.coefficients);
                out.vd("transformed_upper", &result.upper);
                out.vd("transformed_point", &result.point);
                out.d("transformed_rhs", result.rhs);
                out.i("integers_positive", i64::from(result.integers_positive));
                let reversed = transformed.untransform(&result.columns, &result.coefficients, result.rhs, false);
                out.i("untransform", i64::from(reversed.is_some()));
                let (columns, values, rhs) = reversed.unwrap();
                out.vi("restored_columns", &columns);
                out.vd("restored_values", &values);
                out.d("restored_rhs", rhs);
            }
        }
    };
    root.evaluate(|| f64::INFINITY, |_, _| {});
    dump(&root, &mut out);
    for finalize in [false, true] {
        if finalize {
            let added = if generate {
                root.separate_aggregate(vec![0, 1], vec![2.0, 2.0], 3.0, options.small_matrix_value)
            } else {
                root.accept_cut(vec![0, 1], vec![2.0, 2.0], 2.0, options.small_matrix_value)
            };
            out.i("finalized", i64::from(added.is_some()));
        } else {
            root.cuts.add_cut(model.num_row_, model.num_nz(), &mut [0, 1], &mut [1.0, 2.0], 2.0, false, false, false).unwrap();
        }
        out.i("selected", root.resolve_pool_cuts(|| f64::INFINITY, f64::INFINITY, |_, _| {}).unwrap() as i64);
        dump(&root, &mut out);
    }
    for _ in 0..4 {
        assert_eq!(root.lp.age_active_cuts(&mut root.cuts, options.mip_feasibility_tolerance, true), Call::Ok);
    }
    dump(&root, &mut out);
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_root_cuts(generate, &mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn root_probed_and_cached_implication_cuts_match_reference() {
    use highs_rust::mip::highs_implications::Implication;
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    extern "C" {
        fn oracle11b_implication_cut(cached: i32, size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.col_cost_ = vec![-1.0, -1.0];
    model.col_lower_ = vec![0.0, 0.0];
    model.col_upper_ = vec![1.0, 2.0];
    model.row_lower_ = vec![f64::NEG_INFINITY];
    model.row_upper_ = vec![3.0];
    model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 2];
    model.a_matrix_.index_ = vec![0, 0];
    model.a_matrix_.value_ = vec![2.0, 1.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    for cached in [true, false] {
        let mut root = RootRelaxation::new(&model, &options).unwrap();
        root.evaluate(|| f64::INFINITY, |_, _| {});
        if cached {
            root.implications.add_implication(
                CliqueVar { col: 0, val: true }, 1, Implication { lb: f64::NEG_INFINITY, ub: 1.0 },
            );
            assert_eq!(root.separate_cached_implications(), 1);
            assert_eq!(root.separate_cached_implications(), 0);
        } else {
            assert_eq!(root.separate_implications(), 1);
            assert_eq!(root.separate_implications(), 0);
        }
        let mut out = Dump::default();
        out.i("implications", root.implications.num_implications() as i64);
        out.d("down inferences", root.pseudocost.avg_inferences(0, false));
        out.d("up inferences", root.pseudocost.avg_inferences(0, true));
        let (lower, upper) = root.domain.bounds();
        out.vd("lower", lower);
        out.vd("upper", upper);
        out.i("count", root.cuts.len() as i64);
        for index in 0..root.cuts.len() {
            let (columns, values, rhs) = root.cuts.row(index);
            out.vi("columns", columns);
            out.vd("coefficients", values);
            out.d("rhs", rhs);
            out.i("integral", i64::from(root.cuts.row_is_integral(index)));
        }
        let mut size = 0;
        let reference = unsafe {
            let ptr = oracle11b_implication_cut(i32::from(cached), &mut size);
            let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
            free(ptr.cast());
            data
        };
        assert!(reference == out.s, "cached={cached} {}", first_diff(&reference, &out.s));
    }
}

#[test]
fn violated_cliques_match_reference_order_extension_and_subsumption() {
    use highs_rust::mip::highs_cut_pool::HighsCutPool;
    extern "C" {
        fn oracle11b_clique_separation(size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 5;
    model.col_cost_ = vec![0.0; 5];
    model.col_lower_ = vec![0.0; 5];
    model.col_upper_ = vec![1.0; 5];
    model.integrality_ = vec![HighsVarType::Integer; 5];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0; 6];
    let domain = BoundHistory::new(vec![0.0; 5], vec![1.0; 5], &model.integrality_, 1e-6);
    let mut table = HighsCliqueTable::new(5);
    let mut pool = HighsCutPool::new(5, 30, 10_000);
    for first in 0..3 {
        for second in first + 1..5 {
            table.do_add_clique(&[
                CliqueVar { col: first, val: first != 0 },
                CliqueVar { col: second, val: true },
            ], false, K_HIGHS_I_INF);
        }
    }
    let mut out = Dump::default();
    for point in [[0.65, 0.34, 0.34, 0.0, 0.0], [0.2, 0.6, 0.5, 0.0, 0.0], [0.2, 0.6, 0.5, 0.0, 0.0]] {
        table.separate_cliques(&model, &[0, 1, 2, 3, 4], &point, &domain, &mut pool, 0);
        out.i("entries", table.num_entries() as i64);
        out.i("queries", table.neighbourhood_queries());
        out.i("cuts", pool.len() as i64);
        for index in 0..pool.len() {
            let (columns, values, rhs) = pool.row(index);
            out.vi("columns", columns);
            out.vd("coefficients", values);
            out.d("rhs", rhs);
            out.i("integral", i64::from(pool.row_is_integral(index)));
        }
    }
    assert!(pool.len() > 0);
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_clique_separation(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn root_inference_fixes_a_literal_and_resolves_in_reference_order() {
    compare_root_inference_resolve(0);
}

#[test]
fn tableau_separation_matches_reference_basis_aggregation() {
    compare_root_inference_resolve(1);
}

#[test]
fn serial_root_round_matches_reference_on_general_integer_bound() {
    compare_root_inference_resolve(2);
}

#[test]
fn serial_root_continues_separation_at_a_round_boundary() {
    compare_root_inference_resolve(3);
}

#[test]
fn network_path_elimination_matches_reference() {
    compare_root_inference_resolve(4);
}

fn compare_root_inference_resolve(mode: i32) {
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    use highs_rust::mip::highs_node_queue::HighsNodeQueue;
    extern "C" {
        fn oracle11b_root_inference_resolve(tableau: i32, size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 2;
    model.num_row_ = 2;
    model.col_cost_ = vec![-1.0, 0.0];
    model.col_lower_ = vec![0.0, 0.0];
    model.col_upper_ = if mode >= 2 { vec![4.0, 8.0] } else { vec![1.0, 2.0] };
    model.row_lower_ = vec![f64::NEG_INFINITY, -1.0];
    model.row_upper_ = vec![0.0, if mode >= 2 { 8.5 } else { 2.5 }];
    model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 2, 4];
    model.a_matrix_.index_ = vec![0, 1, 0, 1];
    model.a_matrix_.value_ = vec![2.0, 1.0, -1.0, 1.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    root.evaluate(|| f64::INFINITY, |_, _| {});
    let mut out = Dump::default();
    out.d("initial objective", root.lp.objective);
    out.i("initial pivots", root.lp.simplex_iterations as i64);
    let mut separated_pivots = 0;
    let changes = if mode == 1 {
        root.separate_tableau(&HighsNodeQueue::new(model.num_col_ as usize), root.lp.simplex_iterations)
    } else if mode == 4 {
        root.separate_network_paths(&HighsNodeQueue::new(model.num_col_ as usize))
    } else if mode == 3 {
        let queue = HighsNodeQueue::new(model.num_col_ as usize);
        let mut state = root.root_separation_state(false, 0);
        root.continue_root_separation(&mut state, &queue, || f64::INFINITY, f64::INFINITY, 1, |_, _| {}).unwrap();
        assert_eq!(state.rounds, 1);
        root.continue_root_separation(&mut state, &queue, || f64::INFINITY, f64::INFINITY, 4, |_, _| {}).unwrap();
        separated_pivots = state.lp_iterations;
        state.rounds as usize
    } else {
        let changes = root.separate_root_round(
            &HighsNodeQueue::new(model.num_col_ as usize), root.lp.simplex_iterations,
            || f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY, |_, _| {},
        ).unwrap();
        if mode == 0 {
            assert_eq!(root.domain.fixed_value(0), Some(0.0));
        }
        changes
    };
    assert!(changes > 0);
    out.i("changes", changes as i64);
    if mode == 3 {
        out.i("separation pivots", separated_pivots as i64);
    }
    out.i("status", root.lp.status as i64);
    out.d("objective", root.lp.objective);
    out.i("pivots", root.lp.simplex_iterations as i64);
    out.vd("point", &root.lp.solver().get_solution().col_value);
    let (lower, upper) = root.domain.bounds();
    out.vd("lower", lower);
    out.vd("upper", upper);
    out.i("cuts", root.cuts.len() as i64);
    for index in 0..root.cuts.len() {
        let (columns, values, rhs) = root.cuts.row(index);
        out.vi("columns", columns);
        out.vd("coefficients", values);
        out.d("rhs", rhs);
        out.i("integral", i64::from(root.cuts.row_is_integral(index)));
    }
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_root_inference_resolve(mode, &mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn modk_cuts_match_reference_on_integral_and_scaled_rows() {
    use highs_rust::lp_data::highs_options::HighsOptions;
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    use highs_rust::mip::highs_node_queue::HighsNodeQueue;
    extern "C" {
        fn oracle11b_modk_separation(n: HighsInt, scaled: bool, size: *mut usize) -> *mut c_char;
    }
    for n in [3, 4, 6, 8] {
        for scaled in [false, true] {
            let coefficient = if scaled { 0.5 } else { 1.0 };
            let mut model = HighsLp::new();
            model.num_col_ = n;
            model.num_row_ = n;
            model.col_cost_ = vec![1.0; n as usize];
            model.col_lower_ = vec![0.0; n as usize];
            model.col_upper_ = vec![1.0; n as usize];
            model.row_lower_ = vec![coefficient; n as usize];
            model.row_upper_ = vec![n as f64 * coefficient; n as usize];
            model.integrality_ = vec![HighsVarType::Integer; n as usize];
            model.set_matrix_dimensions();
            model.a_matrix_.start_ = vec![0];
            for col in 0..n {
                for row in 0..n {
                    if row != col {
                        model.a_matrix_.index_.push(row);
                        model.a_matrix_.value_.push(coefficient);
                    }
                }
                model.a_matrix_.start_.push(model.a_matrix_.index_.len() as _);
            }
            let mut options = HighsOptions::default();
            options.mip_find_analytic_centre = false;
            options.mip_root_presolve_only = true;
            let mut root = RootRelaxation::new(&model, &options).unwrap();
            let status = root.evaluate(|| f64::INFINITY, |_, _| {});
            assert_eq!(status, highs_rust::mip::highs_lp_relaxation::LpStatus::Optimal);
            let cuts = root.separate_modk(&HighsNodeQueue::new(n as usize));
            let mut out = Dump::default();
            out.vd("point", &root.lp.solver().get_solution().col_value);
            out.i("cuts", cuts as i64);
            for index in 0..root.cuts.len() {
                let (columns, values, rhs) = root.cuts.row(index);
                out.vi("columns", columns);
                out.vd("coefficients", values);
                out.d("rhs", rhs);
                out.i("integral", i64::from(root.cuts.row_is_integral(index)));
                for mask in 0..1_u32 << n {
                    if mask.count_ones() < 2 {
                        continue;
                    }
                    let activity: f64 = columns.iter().zip(values).filter_map(|(&c, &a)| {
                        (mask & (1 << c) != 0).then_some(a)
                    }).sum();
                    assert!(activity <= rhs + 1e-9);
                }
            }
            let mut size = 0;
            let reference = unsafe {
                let ptr = oracle11b_modk_separation(n, scaled, &mut size);
                let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
                free(ptr.cast());
                data
            };
            assert!(reference == out.s, "n={n}, scaled={scaled}\n{}", first_diff(&reference, &out.s));
            assert!(cuts > 0, "n={n}, scaled={scaled}");
        }
    }
}

#[test]
fn machine_schedule_separator_matches_reference_cut_order() {
    use highs_rust::lp_data::highs_options::HighsOptions;
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    extern "C" {
        fn oracle11b_machine_separation(size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 6;
    model.num_row_ = 6;
    model.col_cost_ = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    model.col_lower_ = vec![0.0; 6];
    model.col_upper_ = vec![10.0, 10.0, 10.0, 1.0, 1.0, 1.0];
    model.row_lower_ = vec![2.0, -9.0, 3.0, -9.0, 3.0, -8.0];
    model.row_upper_ = vec![f64::INFINITY; 6];
    model.integrality_ = [vec![HighsVarType::Continuous; 3], vec![HighsVarType::Integer; 3]].concat();
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 4, 8, 12, 14, 16, 18];
    model.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 4, 5, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5];
    model.a_matrix_.value_ = vec![1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 10.0, -10.0, 10.0, -10.0, 10.0, -10.0];
    let mut options = HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    root.evaluate(|| f64::INFINITY, |_, _| {});
    let mut out = Dump::default();
    let count = root.separate_machine_schedule();
    assert!(count > 0);
    out.vd("point", &root.lp.solver().get_solution().col_value);
    out.i("cuts", count as i64);
    for cut in 0..root.cuts.len() {
        let (columns, values, rhs) = root.cuts.row(cut);
        out.vi("columns", columns);
        out.vd("coefficients", values);
        out.d("rhs", rhs);
        let range = LpResolveModel::new(&model, &root.domain);
        for a in 0..=6 {
            for b in 0..=6 {
                for c in 0..=6 {
                    for mask in 0..8 {
                        let point = [f64::from(a), f64::from(b), f64::from(c),
                            f64::from(mask & 1), f64::from((mask >> 1) & 1), f64::from(mask >> 2)];
                        if range.check_solution(&point, 1e-8) {
                            let lhs: f64 = columns.iter().zip(values).map(|(&col, &a)| point[col as usize] * a).sum();
                            assert!(lhs <= rhs + 1e-8);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(root.separate_machine_schedule(), 0);
    out.i("cuts after another call", root.cuts.len() as i64);
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_machine_separation(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn root_reduced_costs_match_reference_thresholds_and_propagation() {
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    extern "C" {
        fn oracle11b_root_reduced_costs(size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 5;
    model.num_row_ = 1;
    model.col_cost_ = vec![5.0, -3.0, 0.0, 0.5, 10.0];
    model.col_lower_ = vec![0.0, -3.0, 0.0, 0.0, 0.0];
    model.col_upper_ = vec![4.0, 3.0, 1.0, f64::INFINITY, 2.0];
    model.row_lower_ = vec![1.0];
    model.row_upper_ = vec![1.0];
    model.integrality_ = vec![HighsVarType::Integer; 5];
    model.integrality_[4] = HighsVarType::Continuous;
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 0, 0, 1, 1, 2];
    model.a_matrix_.index_ = vec![0, 0];
    model.a_matrix_.value_ = vec![1.0, 1.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    root.evaluate(|| f64::INFINITY, |_, _| {});
    let upper_limit = root.lower_bound + 8.0;
    let mut out = Dump::default();
    let global = BoundHistory::new(model.col_lower_.clone(), model.col_upper_.clone(),
        &model.integrality_, options.mip_feasibility_tolerance).with_model_rows(&model, options.small_matrix_value);
    for gap in [0.001, 2.0, 8.0, 20.0, 100.0] {
        let mut local = BoundHistory::from_global_domain(&global);
        highs_rust::mip::highs_redcost_fixing::propagate_node_reduced_costs(
            &[0, 1, 2, 3], &mut local, &global, &root.lp, &root.cliques,
            Some(&root.implications), root.lower_bound + gap, options.small_matrix_value,
            |_, _, _| panic!("fixture has no binary reduced-cost implication"),
        );
        let (lower, upper) = local.bounds();
        out.vd("local lower", lower);
        out.vd("local upper", upper);
        out.vi("local changed", local.changed_cols());
    }
    out.vd("initial dual", &root.lp.solver().get_solution().col_dual);
    root.record_root_reduced_costs();
    root.record_root_reduced_costs();
    out.vd("root dual", &root.lp.solver().get_solution().col_dual);
    let bounds = root.lurking_bounds();
    out.i("latent bounds", bounds.len() as i64);
    for (threshold, change) in bounds {
        out.d("threshold", threshold);
        out.i("column", change.column as i64);
        out.i("lower", i64::from(change.boundtype == HighsBoundType::Lower));
        out.d("bound", change.boundval);
    }
    root.propagate_root_reduced_costs(upper_limit);
    let (lower, upper) = root.domain.bounds();
    out.vd("lower", lower);
    out.vd("upper", upper);
    out.i("changed", root.domain.changed_cols().len() as i64);
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_root_reduced_costs(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn randomized_rounding_matches_reference_incumbent() {
    compare_root_rounding(0);
}

#[test]
fn synchronized_ipx_centre_drives_reference_primal_rounding() {
    compare_root_rounding(1);
}

#[test]
fn zi_rounding_matches_reference_incumbent() {
    compare_root_rounding(2);
}

#[test]
fn feasibility_pump_matches_reference_candidate_and_work() {
    compare_root_rounding(3);
}

fn compare_root_rounding(mode: i32) {
    use highs_rust::mip::highs_mip_solver_data::{RootRelaxation, RoundingOutcome};
    extern "C" {
        fn oracle11b_random_rounding(mixed: i32, seed: HighsInt, mode: i32, size: *mut usize) -> *mut c_char;
    }
    let central = mode == 1;
    for mixed in [false, true] {
        let mut model = HighsLp::new();
        model.num_col_ = if mixed { 3 } else { 2 };
        model.num_row_ = 1;
        model.col_cost_ = vec![-3.0, -2.0];
        model.col_lower_ = vec![0.0; model.num_col_ as usize];
        model.col_upper_ = vec![1.0; model.num_col_ as usize];
        model.row_lower_ = vec![0.2];
        model.row_upper_ = vec![if central { 1.25 } else { 1.5 }];
        model.integrality_ = vec![HighsVarType::Integer; 2];
        if mixed {
            model.col_cost_.push(1.0);
            model.integrality_.push(HighsVarType::Continuous);
        }
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = (0..=model.num_col_).collect();
        model.a_matrix_.index_ = vec![0; model.num_col_ as usize];
        model.a_matrix_.value_ = if mixed { vec![1.0, 1.0, 0.5] } else { vec![1.0, 1.0] };
        for seed in [1, 17] {
            let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
            options.mip_root_presolve_only = true;
            options.mip_find_analytic_centre = central;
            options.random_seed = seed;
            let mut root = RootRelaxation::new(&model, &options).unwrap();
            root.evaluate(|| f64::INFINITY, |_, _| {});
            let mut out = Dump::default();
            out.vd("root point", &root.lp.solver().get_solution().col_value);
            let result = if central {
                let centre = root.finish_analytic_center(f64::INFINITY, None).unwrap();
                out.i("centre status", centre.status as i64);
                out.vd("centre point", &centre.values);
                root.central_rounding(&centre, &options, || f64::INFINITY).unwrap().outcome
            } else if mode == 2 {
                root.zi_round_current_point()
            } else if mode == 3 {
                let result = root.feasibility_pump(&options, || f64::INFINITY).unwrap();
                out.i("pump pivots", result.simplex_iterations as i64);
                result.outcome
            } else {
                let result = root.randomized_rounding(&options, f64::INFINITY).unwrap();
                assert_eq!(result.simplex_iterations, u64::from(mixed));
                result.outcome
            };
            let RoundingOutcome::Candidate { point, objective } = result else {
                panic!("expected a feasible rounded point")
            };
            out.vd("candidate", &point);
            out.d("objective", objective);
            let mut size = 0;
            let reference = unsafe {
                let ptr = oracle11b_random_rounding(i32::from(mixed), seed, mode, &mut size);
                let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
                free(ptr.cast());
                data
            };
            assert!(reference == out.s, "mixed={mixed}, seed={seed}, mode={mode}: {}", first_diff(&reference, &out.s));
        }
    }
}

#[test]
fn lifted_mixed_binary_cover_matches_the_reference_cut() {
    compare_mixed_integer_cover(1);
}

#[test]
fn lifted_mixed_integer_cover_matches_the_reference_cut() {
    compare_mixed_integer_cover(2);
}

fn compare_mixed_integer_cover(cover_type: i32) {
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    extern "C" {
        fn oracle11b_typed_integer_cut(cover_type: i32, size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 3;
    model.num_row_ = 1;
    model.col_cost_ = vec![-3.0, -1.0, 1.0];
    model.col_lower_ = vec![0.0; 3];
    model.col_upper_ = vec![f64::from(cover_type), 1.0, 2.0];
    model.row_lower_ = vec![f64::NEG_INFINITY];
    model.row_upper_ = vec![5.0];
    model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Integer, HighsVarType::Continuous];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 2, 3];
    model.a_matrix_.index_ = vec![0, 0, 0];
    model.a_matrix_.value_ = vec![4.0, 3.0, -1.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    root.lp.run(f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY);
    let accepted = root.separate_aggregate(
        vec![0, 1, 2], vec![4.0, 3.0, -1.0], 5.0, options.small_matrix_value,
    );
    let mut out = Dump::default();
    out.i("accepted", i64::from(accepted.is_some()));
    out.i("count", root.cuts.len() as i64);
    let cut = accepted.expect("violated mixed-integer cut");
    let (columns, values, rhs) = root.cuts.row(cut);
    out.vi("columns", columns);
    out.vd("coefficients", values);
    out.d("rhs", rhs);
    out.i("integral", i64::from(root.cuts.row_is_integral(cut)));
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_typed_integer_cut(cover_type, &mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn unbounded_integer_aggregate_generates_reference_cut() {
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    extern "C" {
        fn oracle11b_typed_integer_cut(mixed_binary: i32, size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.col_cost_ = vec![1.0, 10.0];
    model.col_lower_ = vec![0.0, 0.0];
    model.col_upper_ = vec![f64::INFINITY, 1.0];
    model.row_lower_ = vec![3.0];
    model.row_upper_ = vec![10.0];
    model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 1, 2];
    model.a_matrix_.index_ = vec![0, 0];
    model.a_matrix_.value_ = vec![2.0, 1.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    root.lp.run(f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY);
    let accepted = root.separate_aggregate(
        vec![0, 1, 2], vec![-2.0, -1.0, 1.0], 0.0, options.small_matrix_value,
    );
    let mut out = Dump::default();
    out.i("accepted", i64::from(accepted.is_some()));
    out.i("count", root.cuts.len() as i64);
    let index = accepted.expect("violated c-MIR cut");
    let (columns, values, rhs) = root.cuts.row(index);
    out.vi("columns", columns);
    out.vd("coefficients", values);
    out.d("rhs", rhs);
    out.i("integral", i64::from(root.cuts.row_is_integral(index)));
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_typed_integer_cut(0, &mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn trivial_pre_root_incumbents_match_reference() {
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    extern "C" {
        fn oracle11b_trivial_heuristics(size: *mut usize) -> *mut c_char;
    }

    let mut out = Dump::default();
    for fixture in 0..4 {
        let mut model = HighsLp::new();
        model.num_col_ = 2;
        model.num_row_ = 1;
        model.col_cost_ = match fixture {
            0 => vec![1.0, 2.0],
            1 => vec![-2.0, 1.0],
            _ => vec![2.0, -1.0],
        };
        model.col_lower_ = vec![-2.0, -1.0];
        model.col_upper_ = vec![3.0, 4.0];
        model.row_lower_ = vec![f64::NEG_INFINITY];
        model.row_upper_ = vec![if fixture == 0 { 99.0 } else { -1.0 }];
        model.integrality_ = vec![HighsVarType::Integer, if fixture == 3 { HighsVarType::Continuous } else { HighsVarType::Integer }];
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = vec![0, 1, 2];
        model.a_matrix_.index_ = vec![0, 0];
        model.a_matrix_.value_ = vec![1.0, -1.0];
        let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
        options.mip_find_analytic_centre = false;
        let root = RootRelaxation::new(&model, &options).unwrap();
        let mut bound = f64::INFINITY;
        let mut incumbent = Vec::new();
        let status = root.trivial_heuristics(|_, point, value| {
            if value < bound {
                bound = value;
                incumbent = point.to_vec();
            }
        });
        out.i("status", status as i64);
        out.d("bound", bound);
        out.vd("incumbent", &incumbent);
    }
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_trivial_heuristics(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn transformed_aggregates_use_and_restore_variable_bounds() {
    use highs_rust::mip::highs_implications::VarBound;
    use highs_rust::mip::highs_mip_solver_data::RootRelaxation;
    use highs_rust::mip::highs_node_queue::HighsNodeQueue;
    use highs_rust::mip::highs_transformed_lp::HighsTransformedLp;
    extern "C" {
        fn oracle11b_variable_bound_transform(size: *mut usize) -> *mut c_char;
    }
    let mut model = HighsLp::new();
    model.num_col_ = 2;
    model.num_row_ = 2;
    model.col_cost_ = vec![0.0, 1.0];
    model.col_lower_ = vec![0.0, 0.0];
    model.col_upper_ = vec![1.0, 10.0];
    model.row_lower_ = vec![1.0, 0.0];
    model.row_upper_ = vec![1.0, f64::INFINITY];
    model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 2, 3];
    model.a_matrix_.index_ = vec![0, 1, 1];
    model.a_matrix_.value_ = vec![2.0, -4.0, 1.0];
    let mut options = highs_rust::lp_data::highs_options::HighsOptions::default();
    options.mip_root_presolve_only = true;
    options.mip_find_analytic_centre = false;
    let mut root = RootRelaxation::new(&model, &options).unwrap();
    root.implications.add_vlb(1, 0, VarBound { coef: 4.0, constant: 0.0, origin: -1 }, 0.0, false, options.mip_feasibility_tolerance);
    root.lp.run(f64::INFINITY, K_HIGHS_I_INF, f64::INFINITY);
    let mut transform = HighsTransformedLp::from_variable_bounds(
        &root.lp, &root.domain, &root.cuts, &root.implications, &HighsNodeQueue::new(2), options.small_matrix_value,
    ).unwrap();
    let mut out = Dump::default();
    for same in [false, true] {
        for coefficient in [-3.0, 3.0] {
            let result = transform.transform(vec![0, 1], vec![-1.0, coefficient], 2.0, true, same).unwrap();
            out.i("transform", 1);
            out.vi("columns", &result.columns);
            out.vd("coefficients", &result.coefficients);
            out.vd("upper", &result.upper);
            out.vd("point", &result.point);
            out.d("rhs", result.rhs);
            let (columns, values, rhs) = transform.untransform(&result.columns, &result.coefficients, result.rhs, false).unwrap();
            out.i("restore", 1);
            out.vi("restored_columns", &columns);
            out.vd("restored_values", &values);
            out.d("restored_rhs", rhs);
        }
    }
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_variable_bound_transform(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn cut_transformation_variable_bound_selection_matches_reference() {
    use highs_rust::lp_data::hstruct::HighsSolution;
    use highs_rust::mip::highs_implications::VarBound;
    use highs_rust::mip::highs_node_queue::HighsNodeQueue;
    extern "C" {
        fn oracle11b_variable_bound_selection(size: *mut usize) -> *mut c_char;
    }

    let options = highs_rust::lp_data::highs_options::HighsOptions::default();
    let tolerance = options.mip_feasibility_tolerance;
    let integrality = [HighsVarType::Integer, HighsVarType::Integer, HighsVarType::Continuous];
    let mut domain = BoundHistory::new(vec![0.0; 3], vec![1.0, 1.0, 10.0], &integrality, tolerance);
    let mut implications = HighsImplications::new(3, 0);
    let mut queue = HighsNodeQueue::new(3);
    for (column, ucoef, uconst, lcoef, lconst) in [(0, 4.0, 6.0, 4.0, 0.0), (1, -4.0, 10.0, -4.0, 4.0)] {
        implications.add_vub(2, column, VarBound { coef: ucoef, constant: uconst, origin: -1 }, 10.0, false, tolerance);
        implications.add_vlb(2, column, VarBound { coef: lcoef, constant: lconst, origin: -1 }, 0.0, false, tolerance);
    }
    let mut out = Dump::default();
    for fixture in 0..4 {
        if fixture == 2 {
            queue.insert(OpenNode {
                changes: vec![HighsDomainChange { column: 1, boundtype: HighsBoundType::Lower, boundval: 1.0 }],
                branchings: vec![0],
                lower_bound: 0.0,
                estimate: 1.0,
                depth: 1,
            });
        }
        if fixture == 3 {
            domain.change_bound(HighsDomainChange { column: 0, boundtype: HighsBoundType::Lower, boundval: 1.0 }, Reason::branching());
        }
        for upper in [false, true] {
            let point = HighsSolution {
                col_value: vec![0.5, 0.5, if upper { 6.0 } else { 3.0 }],
                col_dual: vec![1.0, if fixture == 0 { 1.0 } else { -2.0 }, 0.0],
                ..HighsSolution::default()
            };
            let mut base = if upper { 10.0 } else { 0.0 };
            let best = implications.best_variable_bound(2, upper, &point, &mut base, &domain, &queue);
            out.i("selected", best.map_or(-1, |(col, _)| col) as i64);
            out.d("bound", base);
            if let Some((_, bound)) = best {
                out.d("coefficient", bound.coef);
                out.d("constant", bound.constant);
            }
        }
    }
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_variable_bound_selection(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}

#[test]
fn complemented_mir_cuts_the_fractional_point_and_preserves_integer_points() {
    use highs_rust::mip::highs_cmir::generate_cmir;
    use highs_rust::mip::highs_transformed_lp::TransformedRow;

    let cut_value = |coefficients: &[f64], point: &[f64]| -> f64 {
        coefficients.iter().zip(point).map(|(a, x)| a * x).sum()
    };
    for mixed in [false, true] {
        let row = TransformedRow {
            columns: if mixed { vec![0, 1, 2] } else { vec![0, 1] },
            coefficients: if mixed { vec![2.0, 2.0, -3.0] } else { vec![2.0, 2.0] },
            upper: if mixed { vec![1.0, 1.0, 2.0] } else { vec![1.0, 1.0] },
            point: if mixed { vec![1.0, 0.5, 0.0] } else { vec![1.0, 0.5] },
            rhs: 3.0,
            integers_positive: true,
        };
        let integral = if mixed { &vec![true, true, false] } else { &vec![true, true] };
        let cut = generate_cmir(&row, integral, 1e-6, 1.0, 1e-6, false).unwrap();
        assert!(cut_value(&cut.coefficients, &row.point) > cut.rhs + 1e-6);
        for x in [0.0, 1.0] {
            for y in [0.0, 1.0] {
                if mixed {
                    let min = ((2.0 * (x + y) - 3.0) / 3.0_f64).max(0.0);
                    for z in [min, 2.0] {
                        assert!(cut_value(&cut.coefficients, &[x, y, z]) <= cut.rhs + 1e-6);
                    }
                } else if x + y <= 1.0 {
                    assert!(cut_value(&cut.coefficients, &[x, y]) <= cut.rhs + 1e-6);
                }
            }
        }
        let feasible = TransformedRow { point: vec![0.0; row.point.len()], ..row };
        assert!(generate_cmir(&feasible, integral, 1e-6, 1.0, 1e-6, false).is_none());
    }
}

#[test]
fn watched_conflicts_propagate_through_sibling_and_reused_slot() {
    use highs_rust::mip::highs_conflict_pool::HighsConflictPool;
    extern "C" { fn oracle11b_conflict_propagation(size: *mut usize) -> *mut c_char; }
    let integrality = [HighsVarType::Integer; 3];
    let mut domain = BoundHistory::new(vec![0.0; 3], vec![1.0; 3], &integrality, 1e-6);
    let cliques = HighsCliqueTable::new(3);
    let mut pool = HighsConflictPool::new(5, 20);
    let literal = |column| HighsDomainChange { column, boundtype: HighsBoundType::Lower, boundval: 1.0 };
    let mut out = Dump::default();
    let mut snapshot = |domain: &mut BoundHistory<'_>, pool: &mut HighsConflictPool| {
        domain.propagate_serial_conflicts(pool, 1, &cliques, None);
        out.vd("lower", domain.bounds().0);
        out.vd("upper", domain.bounds().1);
        out.i("infeasible", i64::from(domain.infeasible()));
        for reason in domain.reasons() {
            out.i("reason", reason.kind as i64);
            out.i("index", reason.index as i64);
        }
    };
    pool.add_conflict_from_other_pool(&[literal(0), literal(1), literal(2)],
        |pool, event| domain.notify_serial_conflict(pool, event));
    domain.change_bound(literal(0), Reason::branching());
    snapshot(&mut domain, &mut pool);
    domain.change_bound(literal(1), Reason::branching());
    snapshot(&mut domain, &mut pool);
    assert_eq!(domain.bounds().1[2], 0.0);
    domain.backtrack();
    domain.change_bound(literal(2), Reason::branching());
    snapshot(&mut domain, &mut pool);
    assert_eq!(domain.bounds().1[1], 0.0);
    domain.backtrack();
    domain.backtrack();
    pool.remove_conflict(0, |pool, event| domain.notify_serial_conflict(pool, event));
    pool.add_conflict_from_other_pool(&[HighsDomainChange { column: 0, boundtype: HighsBoundType::Upper, boundval: 0.0 }, literal(2)],
        |pool, event| domain.notify_serial_conflict(pool, event));
    domain.change_bound(literal(2), Reason::branching());
    snapshot(&mut domain, &mut pool);
    assert_eq!(domain.bounds().0[0], 1.0);
    domain.backtrack();
    pool.remove_conflict(0, |pool, event| domain.notify_serial_conflict(pool, event));
    let global = domain.clone();
    domain.change_bound(literal(0), Reason::branching());
    domain.change_bound(literal(1), Reason::branching());
    let proof = DualProof { columns: vec![0, 1, 2], values: vec![4.0, 2.0, 2.0], rhs: 5.0 };
    let queue = highs_rust::mip::highs_node_queue::HighsNodeQueue::new(3);
    let frontier = domain.explain_dual_conflict(&global, &proof, &queue, 1e-9).unwrap();
    pool.add_conflict_cut(&domain, &frontier, |_, _| {});
    out.i("learned conflicts", pool.num_conflicts() as i64);
    for &(start, end) in pool.ranges() {
        if start < 0 {
            continue;
        }
        for literal in &pool.entries()[start as usize..end as usize] {
            out.i("column", literal.column as i64);
            out.i("lower side", i64::from(literal.boundtype == HighsBoundType::Lower));
            out.d("bound", literal.boundval);
        }
    }
    let mut size = 0;
    let reference = unsafe {
        let ptr = oracle11b_conflict_propagation(&mut size);
        let data = std::slice::from_raw_parts(ptr.cast::<u8>(), size).to_vec();
        free(ptr.cast());
        data
    };
    assert!(reference == out.s, "{}", first_diff(&reference, &out.s));
}
