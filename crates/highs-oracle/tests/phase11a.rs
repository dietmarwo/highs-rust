//! Differential operation programs for the Phase 11a MIP data structures.

use highs_oracle::ffi::oracle_highsint_bytes;
use highs_rust::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use highs_rust::mip::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use highs_rust::mip::highs_node_queue::{HighsNodeQueue, OpenNode};
use highs_rust::util::highs_cdouble::HighsCDouble;
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_random::HighsRandom;

#[derive(Clone, Copy)]
#[repr(C)]
struct QueueOperation {
    kind: i32,
    column: HighsInt,
    depth: HighsInt,
    marker: HighsInt,
    a: f64,
    b: f64,
}

extern "C" {
    fn phase11a_node_queue(
        ops: *const QueueOperation,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
    fn phase11a_objective(kind: i32, out: *mut u64, capacity: usize) -> usize;
    fn phase11a_queue_domain(out: *mut u64, capacity: usize) -> usize;
}

#[test]
fn objective_packing_lattice_and_relaxation_cutoff_match_cpp() {
    use highs_rust::lp_data::hconst::HighsVarType::{Continuous, ImplicitInteger, Integer};
    use highs_rust::lp_data::highs_lp::HighsLp;
    use highs_rust::mip::highs_objective_function::HighsObjectiveFunction;
    for kind in 0..4 {
        let mut model = HighsLp::new();
        model.num_col_ = 8;
        model.col_cost_ = if kind == 0 {
            vec![0.0; 8]
        } else {
            vec![3.0, 1.5, 0.0, -0.5, 0.25, 0.0, -0.75, 4.0]
        };
        if kind == 1 {
            model.col_cost_[2] = 2.0;
        }
        if kind == 2 {
            model.col_cost_[6] = 2.0_f64.sqrt();
        }
        model.col_lower_ = vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        model.col_upper_ = vec![7.0, 1.0, 2.0, 1.0, 4.0, 1.0, 3.0, 1.0];
        model.integrality_ = vec![Integer, Integer, Continuous, Integer, ImplicitInteger, Continuous, Integer, Integer];
        let mut objective = HighsObjectiveFunction::new(&model);
        objective.check_integrality(1e-9);
        let mut rust = vec![objective.binary_count() as u64, objective.integral_scale().to_bits()];
        rust.extend(objective.columns().iter().map(|&col| col as u64));
        rust.extend(objective.costs().iter().map(|value| value.to_bits()));
        for cutoff in [4.0, -0.75, 1e11, f64::INFINITY] {
            rust.push(objective.lp_objective_limit(cutoff, 1e-6).to_bits());
        }
        let mut reference = [0; 32];
        let size = unsafe { phase11a_objective(kind, reference.as_mut_ptr(), reference.len()) };
        assert_eq!(rust, reference[..size], "kind={kind}");
    }
}

#[test]
fn queue_common_bounds_and_global_pruning_match_cpp() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_clique_table::HighsCliqueTable;
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};
    use HighsBoundType::{Lower, Upper};

    let mut queue = HighsNodeQueue::new(2);
    for (lower, upper, depth) in [(1.0, 5.0, 2), (2.0, 4.0, 3)] {
        queue.insert(OpenNode {
            changes: vec![
                HighsDomainChange { column: 0, boundtype: Lower, boundval: lower },
                HighsDomainChange { column: 1, boundtype: Upper, boundval: upper },
            ],
            branchings: Vec::new(),
            lower_bound: lower,
            estimate: lower + 1.0,
            depth,
        });
    }
    let mut domain = BoundHistory::new(vec![0.0; 2], vec![10.0; 2], &[HighsVarType::Integer; 2], 1e-6);
    let cliques = HighsCliqueTable::new(2);
    let mut rust = Vec::new();
    for step in 0..2 {
        if step == 1 {
            domain.change_bound(
                HighsDomainChange { column: 0, boundtype: Upper, boundval: 1.0 },
                Reason::branching(),
            );
        }
        let weight = queue.prune_infeasible_nodes(&mut domain, 1e-6, |domain| {
            domain.propagate_model_rows(&cliques, None);
        });
        rust.extend([
            weight.to_bits(), queue.len() as u64, queue.active_len() as u64,
            queue.best_lower_bound().to_bits(), u64::from(domain.infeasible()),
            domain.changes().len() as u64,
        ]);
        for (change, reason) in domain.changes().iter().zip(domain.reasons()) {
            rust.extend([
                change.column as u64, change.boundtype as u64, change.boundval.to_bits(),
                reason.kind as u64, reason.index as u64,
            ]);
        }
        let (lower, upper) = domain.bounds();
        rust.extend(lower.iter().chain(upper).map(|bound| bound.to_bits()));
    }
    let mut reference = [0; 128];
    let count = unsafe { phase11a_queue_domain(reference.as_mut_ptr(), reference.len()) };
    assert_eq!(rust, reference[..count]);
}

#[test]
fn node_queue_order_slot_reuse_and_cutoff_match_cpp() {
    assert_eq!(unsafe { oracle_highsint_bytes() } as usize, std::mem::size_of::<HighsInt>());
    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x4912);
    for trial in 0..6 * scale {
        let op = |kind, column, depth, marker, a, b| QueueOperation { kind, column, depth, marker, a, b };
        let mut operations = vec![
            op(0, -1, 1, 101, -0.0, 0.0), op(0, -1, 1, 102, 0.0, -0.0),
            op(2, 0, 0, 0, 0.0, 0.0), op(0, -1, 1, 103, 0.0, 0.0),
            op(1, 0, 0, 0, 0.0, 0.0),
            op(3, 0, 0, 0, 1.0, 0.0), op(0, 1, 8, 104, 3.0, 5.0),
            op(0, 2, 4, 105, 2.0, 3.0), op(4, 0, 0, 0, 2.5, 0.0),
            op(5, 1, 0, 0, 1.0, 3.75), op(6, 0, 0, 0, 0.0, 0.0),
        ];
        for marker in 1..220 {
            let draw = random.integer_sup(20);
            let kind = match draw {
                0..=10 => 0,
                11..=14 => 1,
                15 => 2,
                16 => 3,
                17 => 4,
                18 => 5,
                _ => 6,
            };
            let col = random.integer_sup(3);
            let depth = 1 + random.integer_sup(25);
            let bound = random.integer_sup(12) as f64 * 0.25;
            let estimate = bound + random.integer_sup(4) as f64 * 0.25;
            operations.push(op(kind, col, depth, marker, bound, estimate));
        }
        let mut queue = HighsNodeQueue::new(3);
        let mut rust = Vec::new();
        let mut offsets = Vec::new();
        for op in &operations {
            offsets.push(rust.len());
            match op.kind {
                0 => {
                    let mut changes = Vec::new();
                    if op.column >= 0 {
                        changes.push(HighsDomainChange {
                            boundval: (op.marker % 5) as f64,
                            column: op.column,
                            boundtype: HighsBoundType::Lower,
                        });
                    }
                    if op.depth % 2 == 0 {
                        changes.push(HighsDomainChange {
                            boundval: (op.marker % 7) as f64,
                            column: (op.column + 1) % 3,
                            boundtype: HighsBoundType::Upper,
                        });
                    }
                    let (_, weight) = queue.insert(OpenNode {
                        changes, branchings: vec![op.marker],
                        lower_bound: op.a, estimate: op.b, depth: op.depth,
                    });
                    rust.push(weight.to_bits());
                }
                1 | 2 => {
                    let popped = if op.kind == 1 { queue.pop_best() } else { queue.pop_best_bound() };
                    if let Some((_, node)) = popped {
                        rust.extend([
                            node.branchings[0] as u64, node.lower_bound.to_bits(),
                            node.estimate.to_bits(), node.depth as u64,
                        ]);
                    } else {
                        rust.push(u64::MAX);
                    }
                }
                3 => queue.optimality_limit = op.a,
                4 => rust.push(queue.perform_bounding(op.a).to_bits()),
                5 => {
                    let mut weight = HighsCDouble::default();
                    queue.check_global_bounds(op.column as usize, op.a, op.b, 0.25, &mut weight);
                    rust.push(f64::from(weight).to_bits());
                }
                6 => queue.clear(),
                _ => unreachable!(),
            }
            rust.extend([
                queue.len() as u64, queue.active_len() as u64,
                queue.best_lower_bound().to_bits(), queue.best_bound_change_count() as u64,
            ]);
            for col in 0..3 {
                rust.extend([queue.count_up(col, 2.0) as u64, queue.count_down(col, 2.0) as u64]);
                let lower: Vec<_> = queue.lower_changes(col).collect();
                let upper: Vec<_> = queue.upper_changes(col).collect();
                for values in [lower, upper] {
                    rust.push(values.len() as u64);
                    for (bound, slot) in values {
                        rust.extend([bound.to_bits(), slot as u64]);
                    }
                }
            }
        }
        let mut reference = vec![0; rust.len()];
        let count = unsafe {
            phase11a_node_queue(operations.as_ptr(), operations.len(), reference.as_mut_ptr(), reference.len())
        };
        assert_eq!(rust.len(), count, "trial {trial}");
        if let Some(position) = rust.iter().zip(&reference).position(|(r, c)| r != c) {
            let step = offsets.partition_point(|&offset| offset <= position) - 1;
            panic!("trial {trial}, operation {step}, word {position}: Rust {:#x} C++ {:#x}", rust[position], reference[position]);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MatrixOp {
    kind: HighsInt,
    arg: HighsInt,
    len: HighsInt,
    columns: [HighsInt; 4],
    values: [f64; 4],
}

extern "C" {
    fn phase11a_rows(
        ncols: HighsInt,
        ops: *const MatrixOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
    fn phase11a_bound_cmp(
        a_col: HighsInt,
        a_type: HighsInt,
        a: f64,
        b_col: HighsInt,
        b_type: HighsInt,
        b: f64,
    ) -> u32;
}

fn snapshot(matrix: &HighsDynamicRowMatrix, ncols: HighsInt, out: &mut Vec<u64>) {
    out.extend([
        matrix.get_num_rows() as u64,
        matrix.get_num_del_rows() as u64,
        matrix.nonzero_capacity() as u64,
    ]);
    for row in 0..matrix.get_num_rows() {
        out.extend([
            matrix.columns_linked(row) as u64,
            matrix.get_row_start(row) as u64,
            matrix.get_row_end(row) as u64,
        ]);
    }
    for (&index, &value) in matrix.get_ar_index().iter().zip(matrix.get_ar_value()) {
        out.extend([index as u64, value.to_bits()]);
    }
    for col in 0..ncols {
        for positive in [true, false] {
            for first_only in [false, true] {
                let next = out.len();
                out.push(0);
                let visit = |row: HighsInt, value: f64| {
                    out[next] += 1;
                    out.extend([row as u64, value.to_bits()]);
                    !first_only
                };
                if positive {
                    matrix.for_each_positive_column_entry(col, visit);
                } else {
                    matrix.for_each_negative_column_entry(col, visit);
                }
            }
        }
    }
}

fn apply(
    matrix: &mut HighsDynamicRowMatrix,
    op: &MatrixOp,
    out: &mut Vec<u64>,
) -> Option<HighsInt> {
    match op.kind {
        0 => {
            let len = op.len as usize;
            let row = matrix.add_row(&op.columns[..len], &op.values[..len], op.arg != 0);
            out.push(row as u64);
            Some(row)
        }
        1 => {
            matrix.unlink_columns(op.arg);
            None
        }
        2 => {
            matrix.remove_row(op.arg);
            None
        }
        _ => unreachable!(),
    }
}

#[test]
fn dynamic_row_matrix_matches_reference_after_each_operation() {
    // The test shim must use the same integer ABI as the Rust crate.
    assert_eq!(
        unsafe { oracle_highsint_bytes() } as usize,
        std::mem::size_of::<HighsInt>()
    );
    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let ncols = 9;
    let mut random = HighsRandom::new(115);
    for program in 0..32 * scale {
        let mut matrix = HighsDynamicRowMatrix::new(ncols);
        let mut live: Vec<HighsInt> = Vec::new();
        let mut operations = Vec::new();
        let mut rust = Vec::new();
        let mut positions = Vec::new();
        for _ in 0..96 {
            positions.push(rust.len());
            let mut op = MatrixOp {
                kind: 0,
                arg: 0,
                len: 0,
                columns: [0; 4],
                values: [0.; 4],
            };
            let kind = random.integer_sup(6);
            if live.is_empty() || kind < 3 {
                op.arg = (kind != 0) as HighsInt;
                op.len = random.integer_sup(5);
                for i in 0..op.len as usize {
                    op.columns[i] = random.integer_sup(ncols);
                    op.values[i] = [-2.5, 4., -0., 0., f64::from_bits(1), -0.5]
                        [random.integer_sup(6) as usize];
                }
                live.push(apply(&mut matrix, &op, &mut rust).unwrap());
            } else {
                let i = random.integer_sup(live.len() as HighsInt) as usize;
                op.arg = live[i];
                op.kind = if kind == 3 { 1 } else { 2 };
                if op.kind == 2 {
                    live.swap_remove(i);
                }
                apply(&mut matrix, &op, &mut rust);
            }
            snapshot(&matrix, ncols, &mut rust);
            operations.push(op);
        }
        let mut cpp = vec![0u64; rust.len()];
        // Both slices contain initialized data and remain live for the shim call.
        let written = unsafe {
            phase11a_rows(
                ncols,
                operations.as_ptr(),
                operations.len(),
                cpp.as_mut_ptr(),
                cpp.len(),
            )
        };
        assert_eq!(written, rust.len(), "program {program} snapshot size");
        if let Some(word) = rust.iter().zip(&cpp).position(|(a, b)| a != b) {
            let step = positions.partition_point(|&p| p <= word) - 1;
            panic!(
                "program {program}, step {step}, word {word}: rust {} cpp {}",
                rust[word], cpp[word]
            );
        }
    }
}

#[test]
fn domain_change_order_and_equality_match_reference() {
    let directions = [HighsBoundType::Lower, HighsBoundType::Upper];
    let bounds = [
        f64::NEG_INFINITY,
        -2.0,
        -0.0,
        0.0,
        2.0,
        f64::INFINITY,
        f64::NAN,
    ];
    for b_col in [0, 1, 2] {
        for a_type in directions {
            for b_type in directions {
                for a in bounds {
                    for b in bounds {
                        let x = HighsDomainChange {
                            column: 1,
                            boundtype: a_type,
                            boundval: a,
                        };
                        let y = HighsDomainChange {
                            column: b_col,
                            boundtype: b_type,
                            boundval: b,
                        };
                        let rust = (x.less_than(&y) as u32)
                            | ((x == y) as u32) << 1
                            | ((x != y) as u32) << 2;
                        // Bound types use the declaration order of the upstream enum.
                        let cpp = unsafe {
                            phase11a_bound_cmp(
                                1,
                                a_type as HighsInt,
                                a,
                                b_col,
                                b_type as HighsInt,
                                b,
                            )
                        };
                        assert_eq!(rust, cpp, "{x:?}, {y:?}");
                    }
                }
            }
        }
    }
}

extern "C" {
    fn phase11a_gfk(
        k: u32,
        nrhs: u32,
        nrow: HighsInt,
        ncol: HighsInt,
        values: *const i64,
        index: *const HighsInt,
        start: *const HighsInt,
        rhs: *const i64,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

fn compare_finite_field_programs<const K: u32, const NUM_RHS: usize>() {
    use highs_rust::mip::highs_gfk_solve::HighsGfkSolve;

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(117);
    let mut matrix = HighsGfkSolve::default();
    for trial in 0..24 * scale {
        let nrow = random.integer_sup(10);
        let ncol = random.integer_sup(10);
        let mut start = vec![0];
        let mut index = Vec::new();
        let mut values = Vec::new();
        for _ in 0..ncol {
            for i in 0..nrow {
                if random.integer_sup(3) != 0 {
                    index.push(i);
                    values.push(random.integer_sup(37) as i64 - 18);
                }
            }
            start.push(index.len() as HighsInt);
        }
        let rhs: Vec<_> = (0..nrow as usize * NUM_RHS)
            .map(|i| {
                if i % NUM_RHS == 0 {
                    0
                } else {
                    random.integer_sup(13) as i64 - 6
                }
            })
            .collect();
        matrix.from_csc::<K, NUM_RHS>(&values, &index, &start, nrow);
        let mut rust = vec![matrix.num_nonzeros() as u64];
        for row in 0..nrow {
            for i in 0..NUM_RHS {
                matrix.set_rhs::<K, NUM_RHS>(row, rhs[row as usize * NUM_RHS + i], i);
            }
            for col in 0..ncol {
                rust.push(matrix.find_nonzero(row, col) as u64);
            }
        }
        matrix.solve::<K, NUM_RHS>(|s, i| {
            rust.extend([i as u64, s.len() as u64]);
            let mut residual = vec![0i64; nrow as usize];
            for entry in s {
                rust.extend([entry.index as u64, entry.weight as u64]);
                let c = entry.index as usize;
                for j in start[c] as usize..start[c + 1] as usize {
                    residual[index[j] as usize] += (entry.weight as i64) * values[j];
                }
            }
            for (row, value) in residual.into_iter().enumerate() {
                let expected = rhs[row * NUM_RHS + i].abs();
                assert_eq!(
                    (value - expected).rem_euclid(i64::from(K)),
                    0,
                    "K={K} case {trial}, row {row}"
                );
            }
        });
        rust.push(matrix.num_nonzeros() as u64);
        for (i, &val) in matrix.get_avalue().iter().enumerate() {
            rust.extend([
                matrix.get_arow()[i] as u64,
                matrix.get_acol()[i] as u64,
                u64::from(val),
            ]);
        }
        let mut cpp = vec![0u64; rust.len()];
        // The CSC and RHS lengths follow the reference's template dimensions.
        let written = unsafe {
            phase11a_gfk(
                K,
                NUM_RHS as u32,
                nrow,
                ncol,
                values.as_ptr(),
                index.as_ptr(),
                start.as_ptr(),
                rhs.as_ptr(),
                cpp.as_mut_ptr(),
                cpp.len(),
            )
        };
        assert_eq!(
            written,
            rust.len(),
            "K={K} case {trial}, shape {nrow}x{ncol}"
        );
        assert_eq!(rust, cpp, "K={K} case {trial}, shape {nrow}x{ncol}");
    }
}

#[test]
fn finite_field_solve_matches_reference_solution_order() {
    compare_finite_field_programs::<2, 1>();
    compare_finite_field_programs::<2, 3>();
    compare_finite_field_programs::<3, 3>();
    compare_finite_field_programs::<5, 3>();
    compare_finite_field_programs::<7, 3>();
}

extern "C" {
    fn phase11a_propagate_row(
        ncol: HighsInt,
        lower: *const f64,
        upper: *const f64,
        integrality: *const u8,
        size: HighsInt,
        index: *const HighsInt,
        value: *const f64,
        row_lower: f64,
        row_upper: f64,
        feastol: f64,
        epsilon: f64,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn row_activities_and_propagation_match_reference() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_domain::RowDomain;

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x3905);
    let kinds = [
        HighsVarType::Continuous,
        HighsVarType::Integer,
        HighsVarType::ImplicitInteger,
    ];
    let coefficients = [
        -128.125, -7.0, -0.5, -1e-10, 1e-9, 0.125, 3.0, 5.000001, 625.0,
    ];
    let mut changes = Vec::new();
    for trial in 0..96 * scale {
        let ncol = 1 + random.integer_sup(10);
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        let mut integ = Vec::new();
        let mut rows = Vec::new();
        let mut vals = Vec::new();
        for col in 0..ncol {
            let lo = random.integer_sup(41) as f64 - 20.0;
            let hi = lo + random.integer_sup(21) as f64;
            lower.push(if trial % 4 == 0 && col % 3 == 0 {
                f64::NEG_INFINITY
            } else {
                lo
            });
            upper.push(if trial % 6 == 0 && col % 4 == 1 {
                f64::INFINITY
            } else {
                hi
            });
            integ.push(kinds[random.integer_sup(kinds.len() as HighsInt) as usize]);
            if random.integer_sup(3) != 0 {
                rows.push(col);
                vals.push(
                    coefficients[random.integer_sup(coefficients.len() as HighsInt) as usize],
                );
            }
        }
        let row_lower = random.integer_sup(81) as f64 - 40.0 - 1e-6;
        let row_upper = row_lower + random.integer_sup(101) as f64;
        let feastol = [1e-9, 1e-7, 1e-5][trial % 3];
        let epsilon = 1e-10;
        let domain = RowDomain {
            lower: &lower,
            upper: &upper,
            integrality: &integ,
            feasibility_tolerance: feastol,
            epsilon,
        };
        let mut rust = Vec::new();
        for hi in [true, false] {
            let activity = if hi {
                let act = domain.compute_min_activity(&rows, &vals);
                domain.propagate_row_upper(&rows, &vals, row_upper, act, &mut changes);
                act
            } else {
                let act = domain.compute_max_activity(&rows, &vals);
                domain.propagate_row_lower(&rows, &vals, row_lower, act, &mut changes);
                act
            };
            rust.extend([
                activity.num_infinite as u64,
                activity.finite.to_f64().to_bits(),
                changes.len() as u64,
            ]);
            for change in &changes {
                rust.extend([
                    change.column as u64,
                    change.boundtype as u64,
                    change.boundval.to_bits(),
                ]);
            }
        }
        let mut cpp = vec![0u64; rust.len()];
        let types: Vec<u8> = integ.iter().map(|&kind| kind as u8).collect();
        // Both views have ncol bounds, with the same nonzero indices and values.
        let written = unsafe {
            phase11a_propagate_row(
                ncol,
                lower.as_ptr(),
                upper.as_ptr(),
                types.as_ptr(),
                rows.len() as HighsInt,
                rows.as_ptr(),
                vals.as_ptr(),
                row_lower,
                row_upper,
                feastol,
                epsilon,
                cpp.as_mut_ptr(),
                cpp.len(),
            )
        };
        assert_eq!(
            written,
            rust.len(),
            "row propagation result size in case {trial}"
        );
        assert_eq!(rust, cpp, "row propagation case {trial}");
    }
}

#[repr(C)]
struct BoundOp {
    kind: HighsInt,
    column: HighsInt,
    bound_type: HighsInt,
    reason: HighsInt,
    reason_index: HighsInt,
    value: f64,
}

extern "C" {
    fn phase11a_bound_history(
        ncol: HighsInt,
        lower: *const f64,
        upper: *const f64,
        integrality: *const u8,
        feastol: f64,
        ops: *const BoundOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn bound_history_and_rollback_match_reference_after_each_operation() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x136b);
    let kinds = [
        HighsVarType::Continuous,
        HighsVarType::Integer,
        HighsVarType::ImplicitInteger,
        HighsVarType::Integer,
    ];
    let types = kinds.map(|kind| kind as u8);
    let lower = [-0.0, -4.0, f64::NEG_INFINITY, 0.0];
    let upper = [1.0, 7.0, f64::INFINITY, 1.0];
    let values = [
        -7.0,
        -4.0,
        -1.0,
        0.0,
        -0.0,
        1.0 - 1e-8,
        1.0 + 1e-8,
        1.0,
        1.5,
        6.0,
    ];
    let dump_change = |trace: &mut Vec<u64>, change: HighsDomainChange| {
        trace.extend([
            change.column as u64,
            change.boundtype as u64,
            change.boundval.to_bits(),
        ]);
    };
    for trial in 0..24 * scale {
        let feastol = [1e-9, 1e-7, 1e-5][trial % 3];
        let mut history = BoundHistory::new(lower.to_vec(), upper.to_vec(), &kinds, feastol);
        let mut ops = Vec::new();
        let mut rust = Vec::new();
        let mut offsets = Vec::new();
        for step in 0..72 {
            let kind = if history.infeasible() {
                1 + random.integer_sup(2)
            } else if step % 5 == 0 {
                random.integer_sup(6)
            } else {
                0
            };
            let column = random.integer_sup(4);
            let bound_type = random.integer_sup(2);
            let branch = random.integer_sup(3) == 0;
            let reason = if branch {
                Reason::branching()
            } else {
                Reason {
                    kind: Reason::MODEL_ROW_UPPER,
                    index: step,
                }
            };
            let value = values[random.integer_sup(values.len() as HighsInt) as usize];
            let boundtype = if bound_type == HighsBoundType::Lower as HighsInt {
                HighsBoundType::Lower
            } else {
                HighsBoundType::Upper
            };
            ops.push(BoundOp {
                kind,
                column,
                bound_type,
                reason: reason.kind,
                reason_index: reason.index,
                value,
            });
            offsets.push(rust.len());
            match kind {
                0 => history.change_bound(
                    HighsDomainChange {
                        column,
                        boundtype,
                        boundval: value,
                    },
                    reason,
                ),
                1 => dump_change(
                    &mut rust,
                    history.backtrack().unwrap_or(HighsDomainChange {
                        column: -1,
                        boundtype: HighsBoundType::Lower,
                        boundval: 0.0,
                    }),
                ),
                2 => history.backtrack_to_global(),
                3 => history.clear_changed_cols(history.changed_cols().len() / 2),
                4 => history.remove_continuous_changed_cols(),
                5 => history.mark_infeasible(reason),
                _ => unreachable!(),
            }
            rust.push(u64::from(history.infeasible()));
            let nchange = history.changes().len() as HighsInt;
            rust.push(nchange as u64);
            for ((&change, &(old_value, old_pos)), &reason) in history
                .changes()
                .iter()
                .zip(history.previous_bounds())
                .zip(history.reasons())
            {
                dump_change(&mut rust, change);
                rust.extend([
                    old_value.to_bits(),
                    old_pos as u64,
                    reason.kind as u64,
                    reason.index as u64,
                ]);
            }
            for cols in [history.branching_positions(), history.changed_cols()] {
                rust.push(cols.len() as u64);
                rust.extend(cols.iter().map(|&c| c as u64));
            }
            let (lo, hi) = history.bounds();
            for col in 0..4 {
                rust.extend([lo[col as usize].to_bits(), hi[col as usize].to_bits()]);
                for query in [-1, nchange / 2, nchange] {
                    for side in [HighsBoundType::Lower, HighsBoundType::Upper] {
                        let (value, pos) = history.bound_at(side, col, query);
                        rust.extend([value.to_bits(), pos as u64]);
                    }
                }
            }
        }
        let mut cpp = vec![0; rust.len()];
        // The serialized operation stream describes one fixed-size model.
        let len = unsafe {
            phase11a_bound_history(
                4,
                lower.as_ptr(),
                upper.as_ptr(),
                types.as_ptr(),
                feastol,
                ops.as_ptr(),
                ops.len(),
                cpp.as_mut_ptr(),
                cpp.len(),
            )
        };
        assert_eq!(len, rust.len(), "trial {trial}");
        if let Some(first) = rust.iter().zip(&cpp).position(|(r, c)| r != c) {
            let step = offsets.partition_point(|&offset| offset <= first) - 1;
            panic!(
                "trial {trial} step {step} trace word {first}: Rust {} C++ {}",
                rust[first], cpp[first]
            );
        }
    }
}

#[repr(C)]
struct PseudocostOp {
    kind: HighsInt,
    col: HighsInt,
    count: HighsInt,
    branch_and_worker: HighsInt,
    delta: f64,
    objective: f64,
}

extern "C" {
    fn phase11a_pseudocost(
        ncol: HighsInt,
        ops: *const PseudocostOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn pseudocost_observations_and_scoring_preserve_order() {
    use highs_rust::mip::highs_pseudocost::HighsPseudocost;

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0xa309);
    for trial in 0..12 * scale {
        let ncol = 1 + random.integer_sup(7);
        let mut costs = HighsPseudocost::new(ncol as usize, 8);
        let mut worker = HighsPseudocost::new(ncol as usize, 8);
        let mut ops = Vec::new();
        let mut rust = Vec::new();
        for step in 0..64 {
            let kind = if step % 4 == 0 {
                0
            } else {
                random.integer_sup(10)
            };
            let count = if kind == 4 {
                330 + random.integer_sup(30)
            } else {
                random.integer_sup(9)
            };
            let col = random.integer_sup(ncol);
            let branch_and_worker = random.integer_sup(4);
            let up = branch_and_worker & 1 != 0;
            let objective = if step % 8 == 0 {
                -0.0
            } else {
                1.5 * random.fraction()
            };
            let delta = (0.25 + 4.0 * random.fraction()) * if up { 1.0 } else { -1.0 };
            ops.push(PseudocostOp {
                kind,
                col,
                count,
                branch_and_worker,
                delta,
                objective,
            });
            let selected = if branch_and_worker & 2 != 0 {
                &mut worker
            } else {
                &mut costs
            };
            let col = col as usize;
            match kind {
                0 => selected.add_observation(col, delta, objective),
                1 => selected.add_inference_observation(col, count, up),
                2 => selected.add_cutoff_observation(col, up),
                3 => selected.increase_conflict_score(col, up),
                4 => (0..count).for_each(|_| selected.increase_conflict_weight()),
                5 => selected.set_min_reliable(count),
                6 => selected.set_degeneracy_factor(1.0 + objective),
                7 => costs.flush_pseudocost(&mut worker),
                8 => costs.sync_pseudocost(&mut worker),
                9 => selected.remove_changed(),
                _ => unreachable!(),
            }
            for cost in [&costs, &worker] {
                rust.extend([cost.min_reliable() as u64, cost.avg_pseudocost().to_bits()]);
                for col in 0..ncol as usize {
                    rust.push(
                        (cost.num_observations(col, true) + cost.num_observations(col, false))
                            as u64,
                    );
                    rust.push(u64::from(
                        cost.is_reliable(col, true) && cost.is_reliable(col, false),
                    ));
                    for up in [true, false] {
                        rust.extend([
                            cost.num_observations(col, up) as u64,
                            u64::from(cost.is_reliable(col, up)),
                            cost.conflict_score(col, up).to_bits(),
                            cost.avg_inferences(col, up).to_bits(),
                        ]);
                    }
                    for frac in [-3.75, -0.5, 0.0, 0.3125, 19.8] {
                        rust.extend([
                            cost.pseudocost(col, frac, true).to_bits(),
                            cost.pseudocost(col, frac, false).to_bits(),
                            cost.pseudocost_with_offset(col, frac, 0.003, true)
                                .to_bits(),
                            cost.pseudocost_with_offset(col, frac, 0.003, false)
                                .to_bits(),
                            cost.score(col, frac).to_bits(),
                            cost.direction_score(col, frac, true).to_bits(),
                            cost.direction_score(col, frac, false).to_bits(),
                        ]);
                    }
                }
            }
        }
        let mut cpp = vec![0; rust.len()];
        // Each action accesses a valid column and count.
        let len = unsafe {
            phase11a_pseudocost(ncol, ops.as_ptr(), ops.len(), cpp.as_mut_ptr(), cpp.len())
        };
        assert_eq!(len, rust.len());
        if let Some(i) = rust.iter().zip(&cpp).position(|(r, c)| r != c) {
            let words_per_step = rust.len() / ops.len();
            panic!(
                "trial {trial} step {} word {}: Rust {} C++ {}",
                i / words_per_step,
                i % words_per_step,
                rust[i],
                cpp[i]
            );
        }
    }
}

#[repr(C)]
struct CliqueOp {
    kind: HighsInt,
    origin: HighsInt,
    arg: HighsInt,
    len: HighsInt,
    cols: [HighsInt; 4],
    values: [HighsInt; 4],
}

extern "C" {
    fn phase11a_cliques(
        ncol: HighsInt,
        ops: *const CliqueOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn clique_storage_and_recursive_binary_implications_match_reference() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x35cc);
    const N: usize = 6;
    let types = [HighsVarType::Integer; N];
    for trial in 0..12 * scale {
        let mut table = HighsCliqueTable::new(N);
        let mut domain = BoundHistory::new(vec![0.; N], vec![1.; N], &types, 1e-7);
        let literal = |i| CliqueVar {
            col: i / 2,
            val: i % 2 != 0,
        };
        let mut ops = Vec::new();
        // Keep the first two cliques on the same edge with reversed entry order.
        for (cols, values) in [([0, 1, 0, 0], [1, 1, 0, 0]), ([1, 0, 0, 0], [1, 1, 0, 0])] {
            ops.push(CliqueOp {
                kind: 0,
                origin: 201,
                arg: 0,
                len: 2,
                cols,
                values,
            });
        }
        let mut live: Vec<HighsInt> = vec![0, 1];
        let mut available = Vec::new();
        let mut next = 2;
        for i in 0..30 {
            if i % 4 == 2 && !live.is_empty() {
                let id = live.remove(random.integer_sup(live.len() as HighsInt) as usize);
                ops.push(CliqueOp {
                    kind: 1,
                    origin: i % 3,
                    arg: id,
                    len: 0,
                    cols: [0; 4],
                    values: [0; 4],
                });
                available.push(id);
            } else {
                let id = available.pop().unwrap_or_else(|| {
                    let id = next;
                    next += 1;
                    id
                });
                live.push(id);
                let mut order: Vec<_> = (0..N as HighsInt).collect();
                random.shuffle(&mut order);
                let cols = std::array::from_fn(|j| order[j]);
                let values = std::array::from_fn(|_| random.integer_sup(2));
                ops.push(CliqueOp {
                    kind: 0,
                    origin: i,
                    arg: 0,
                    len: 2 + random.integer_sup(3),
                    cols,
                    values,
                });
            }
        }
        if trial % 2 == 0 {
            // This clique stores a duplicate, a complementary pair and a tail.
            // None of its entries remain linked.
            ops.push(CliqueOp {
                kind: 0,
                origin: -1,
                arg: 0,
                len: 4,
                cols: [0, 0, 0, 2],
                values: [1, 1, 0, 0],
            });
        }
        for col in 0..N as HighsInt {
            for val in [0, 1] {
                ops.push(CliqueOp {
                    kind: 2,
                    origin: -1,
                    arg: 0,
                    len: 0,
                    cols: [col, 0, 0, 0],
                    values: [val, 0, 0, 0],
                });
                ops.push(CliqueOp {
                    kind: 3,
                    origin: -1,
                    arg: 0,
                    len: 0,
                    cols: [0; 4],
                    values: [0; 4],
                });
            }
        }
        let mut rust = Vec::new();
        let mut offsets = Vec::new();
        for op in &ops {
            offsets.push(rust.len());
            match op.kind {
                0 => {
                    let vars: [CliqueVar; 4] = std::array::from_fn(|j| CliqueVar {
                        col: op.cols[j],
                        val: op.values[j] != 0,
                    });
                    table.do_add_clique(&vars[..op.len as usize], op.arg != 0, op.origin);
                }
                1 => table.remove_clique(op.arg, op.origin != 0),
                2 => domain.change_bound_with_cliques(
                    HighsDomainChange {
                        column: op.cols[0],
                        boundtype: if op.values[0] != 0 {
                            HighsBoundType::Lower
                        } else {
                            HighsBoundType::Upper
                        },
                        boundval: op.values[0] as f64,
                    },
                    Reason::branching(),
                    &table,
                ),
                3 => domain.backtrack_to_global(),
                _ => unreachable!(),
            }
            rust.extend([
                table.num_cliques() as u64,
                table.num_entries() as u64,
                table.deleted_rows().len() as u64,
            ]);
            rust.extend(table.deleted_rows().iter().map(|&i| i as u64));
            let mut num_queries = 0;
            for i in 0..(2 * N as HighsInt) {
                let a = literal(i);
                rust.push(table.num_literal_cliques(a) as u64);
                for j in 0..i {
                    let id = table.find_common_clique_id(&mut num_queries, a, literal(j));
                    let clique = if id >= 0 { table.clique(id) } else { &[] };
                    rust.push(clique.len() as u64);
                    rust.extend(clique.iter().map(|&v| v.index() as u64));
                }
            }
            rust.extend([
                u64::from(domain.infeasible()),
                domain.changes().len() as u64,
            ]);
            for (&c, &r) in domain.changes().iter().zip(domain.reasons()) {
                rust.extend([
                    c.column as u64,
                    c.boundtype as u64,
                    c.boundval.to_bits(),
                    r.kind as u64,
                    r.index as u64,
                ]);
            }
            let (lo, hi) = domain.bounds();
            rust.extend(lo.iter().chain(hi).map(|&v| v.to_bits()));
        }
        let mut cpp = vec![0; rust.len()];
        // Each added clique has enough entries. The removal program uses live IDs.
        let len = unsafe {
            phase11a_cliques(
                N as HighsInt,
                ops.as_ptr(),
                ops.len(),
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

#[repr(C)]
struct ImplicationOp {
    kind: HighsInt,
    col: HighsInt,
    binary: HighsInt,
    origin: HighsInt,
    a: f64,
    b: f64,
}

extern "C" {
    fn phase11a_implications(
        ops: *const ImplicationOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn cached_implications_variable_bounds_and_remapping_match_reference() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};
    use highs_rust::mip::highs_implications::{HighsImplications, Implication, VarBound};

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x532c);
    let kinds = [
        HighsVarType::Integer,
        HighsVarType::Integer,
        HighsVarType::Integer,
        HighsVarType::Integer,
        HighsVarType::Continuous,
    ];
    let mut table = HighsCliqueTable::new(5);
    table.do_add_clique(
        &[
            CliqueVar { col: 0, val: true },
            CliqueVar { col: 1, val: true },
        ],
        false,
        0,
    );
    for trial in 0..8 * scale {
        let lower = vec![0.0, 0.0, 0.0, -7.0, -13.0];
        let upper = vec![1.0, 1.0, 1.0, 19.0, 9.0];
        let tol = 1e-7;
        let mut domain = BoundHistory::new(lower.clone(), upper.clone(), &kinds, tol);
        let mut implications = HighsImplications::new(5, 3);
        let mut ops = Vec::new();
        for j in 0..48 {
            let kind = if j % 4 == 0 { 0 } else { random.integer_sup(6) };
            let binary = random.integer_sup(3);
            let col = if kind == 0 {
                (binary + 1 + random.integer_sup(4)) % 5
            } else {
                3 + random.integer_sup(2)
            };
            let origin = if kind == 0 {
                random.integer_sup(2)
            } else if kind == 4 {
                random.integer_sup(3)
            } else {
                random.integer_sup(4) - 1
            };
            let (a, b) = if kind == 0 {
                let (lo, hi) = if col < 3 { (0.0, 1.0) } else { (-7.0, 9.0) };
                if j % 3 == 0 {
                    (f64::NEG_INFINITY, lo)
                } else {
                    (hi, f64::INFINITY)
                }
            } else if kind == 3 {
                ([-2.0, -0.5, 0.75, 2.0][j % 4], random.fraction() - 0.5)
            } else {
                (
                    random.fraction() * 14.0 - 7.0,
                    random.fraction() * 14.0 - 7.0,
                )
            };
            ops.push(ImplicationOp {
                kind,
                col,
                binary,
                origin,
                a,
                b,
            });
        }
        // Exercise both slots of every cached trigger on the original domain.
        for binary in 0..3 {
            for origin in [0, 1] {
                for kind in [6, 7] {
                    ops.push(ImplicationOp {
                        kind,
                        col: 0,
                        binary,
                        origin,
                        a: 0.0,
                        b: 0.0,
                    });
                }
            }
        }

        let mut rust = Vec::new();
        let mut offsets = Vec::new();
        for op in &ops {
            offsets.push(rust.len());
            let trigger = CliqueVar {
                col: op.binary,
                val: op.origin != 0,
            };
            let bound = VarBound {
                coef: op.a,
                constant: op.b,
                origin: op.origin,
            };
            match op.kind {
                0 => implications.add_implication(
                    trigger,
                    op.col,
                    Implication { lb: op.a, ub: op.b },
                ),
                1 => implications.add_vub(
                    op.col,
                    op.binary,
                    bound,
                    upper[op.col as usize],
                    op.col != 4,
                    tol,
                ),
                2 => implications.add_vlb(
                    op.col,
                    op.binary,
                    bound,
                    lower[op.col as usize],
                    op.col != 4,
                    tol,
                ),
                3 => implications.column_transformed(op.col, op.a, op.b),
                4 => implications.row_modified(op.origin),
                5 => implications.reindex_rows(3, &[2, -1, 0]),
                6 => domain.change_bound_with_implications(
                    HighsDomainChange {
                        column: op.binary,
                        boundtype: if trigger.val {
                            HighsBoundType::Lower
                        } else {
                            HighsBoundType::Upper
                        },
                        boundval: op.origin as f64,
                    },
                    Reason::branching(),
                    &table,
                    Some(&implications),
                ),
                7 => domain.backtrack_to_global(),
                _ => unreachable!(),
            }
            rust.push(implications.num_implications() as u64);
            for c in 0..5 {
                for bounds in [implications.vlbs(c), implications.vubs(c)] {
                    let start = rust.len();
                    rust.push(0);
                    bounds.for_each(|&binary, v| {
                        rust[start] += 1;
                        rust.extend([
                            binary as u64,
                            v.origin as u64,
                            v.coef.to_bits(),
                            v.constant.to_bits(),
                            v.min_value().to_bits(),
                            v.max_value().to_bits(),
                        ]);
                        false
                    });
                }
            }
            for row in 0..3 {
                let start = rust.len();
                rust.push(0);
                implications.row_varbounds(row).for_each(|&col, &binary| {
                    rust[start] += 1;
                    rust.extend([col as u64, binary as u64]);
                    false
                });
            }
            rust.extend([
                u64::from(domain.infeasible()),
                domain.changes().len() as u64,
            ]);
            for (&c, &r) in domain.changes().iter().zip(domain.reasons()) {
                rust.extend([
                    c.column as u64,
                    c.boundtype as u64,
                    c.boundval.to_bits(),
                    r.kind as u64,
                    r.index as u64,
                ]);
            }
            let (lo, hi) = domain.bounds();
            rust.extend(lo.iter().chain(hi).map(|&v| v.to_bits()));
        }
        let mut cpp = vec![0; rust.len()];
        // Each operation uses the reference fixture's fixed column and row ranges.
        let len =
            unsafe { phase11a_implications(ops.as_ptr(), ops.len(), cpp.as_mut_ptr(), cpp.len()) };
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

#[repr(C)]
struct ConflictOp {
    kind: HighsInt,
    which: HighsInt,
    arg: HighsInt,
    len: HighsInt,
    entries: [HighsInt; 4],
}

extern "C" {
    fn phase11a_conflict_pools(
        ops: *const ConflictOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn conflict_storage_aging_and_transfer_match_reference() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_conflict_pool::{ConflictEvent, HighsConflictPool};
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};

    let scale = std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut random = HighsRandom::new(0x9186);
    let types = [
        HighsVarType::Continuous,
        HighsVarType::Integer,
        HighsVarType::Integer,
        HighsVarType::Continuous,
    ];
    let mut domain = BoundHistory::new(vec![0.0; 4], vec![9.0; 4], &types, 1e-7);
    for column in 0..4 {
        domain.change_bound(
            HighsDomainChange {
                column,
                boundval: 3.0 + column as f64,
                boundtype: if column % 2 == 0 {
                    HighsBoundType::Lower
                } else {
                    HighsBoundType::Upper
                },
            },
            Reason::branching(),
        );
    }
    let changes = domain.changes();
    for trial in 0..16 * scale {
        let mut pools = [HighsConflictPool::new(8, 4), HighsConflictPool::new(9, 5)];
        let mut ops = Vec::new();
        let mut rust = Vec::new();
        let mut offsets = Vec::new();
        for step in 0..72 {
            let which = random.integer_sup(2);
            let mut kind = if step % 4 == 0 {
                3
            } else {
                random.integer_sup(9)
            };
            let [first, second] = &mut pools;
            let (pool, other) = if which == 0 {
                (first, second)
            } else {
                (second, first)
            };
            let len = random.integer_sup(5);
            let mut indices = [0, 1, 2, 3];
            random.shuffle(&mut indices);
            let raw = indices.map(|i| changes[i as usize]);
            let mut frontier: Vec<_> = (0..len as usize).map(|k| (indices[k], raw[k])).collect();
            frontier.sort_by_key(|&(pos, _)| pos);
            let mut arg = random.integer_sup(4);
            if kind == 4 || kind == 6 {
                let active: Vec<_> = pool
                    .ranges()
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(s, _))| s >= 0)
                    .map(|(i, _)| i as HighsInt)
                    .collect();
                if active.is_empty() {
                    kind = 0;
                } else {
                    arg = active[random.integer_sup(active.len() as HighsInt) as usize];
                }
            } else if kind == 8 {
                arg = 12;
            } else if kind == 5 || kind == 3 {
                arg %= 2;
            }
            ops.push(ConflictOp {
                kind,
                which,
                arg,
                len,
                entries: indices,
            });
            offsets.push(rust.len());

            // The serial watcher sees the ranges before deletion and after insertion.
            let notify = |p: &HighsConflictPool, event| {
                let id = match event {
                    ConflictEvent::Added(i) | ConflictEvent::Deleting(i) => i,
                };
                assert!(p.ranges()[id as usize].0 >= 0);
            };
            match kind {
                0 => pool.add_conflict_from_other_pool(&raw[..len as usize], notify),
                1 => pool.add_conflict_cut(&domain, &frontier, notify),
                2 => pool.add_reconvergence_cut(&domain, &frontier, changes[arg as usize], notify),
                3 => pool.perform_aging(arg != 0, notify),
                4 => pool.reset_age(arg),
                5 => pool.set_age_lock(arg != 0),
                6 => pool.remove_conflict(arg, notify),
                7 => pool.sync_conflict_pool(other, notify, notify),
                8 => pool.set_age_limit(arg),
                _ => unreachable!(),
            }
            for p in &pools {
                rust.extend([p.num_conflicts() as u64, p.ranges().len() as u64]);
                for (id, &(lo, hi)) in p.ranges().iter().enumerate() {
                    rust.extend([
                        lo as u64,
                        hi as u64,
                        p.modification_count(id as HighsInt) as u64,
                    ]);
                }
                rust.push(p.entries().len() as u64);
                for c in p.entries() {
                    rust.extend([c.column as u64, c.boundtype as u64, c.boundval.to_bits()]);
                }
            }
        }
        let mut cpp = vec![0; rust.len()];
        // Each stream uses live IDs and valid stack positions.
        let len = unsafe {
            phase11a_conflict_pools(ops.as_ptr(), ops.len(), cpp.as_mut_ptr(), cpp.len())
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

#[repr(C)]
struct DomainOp {
    kind: HighsInt,
    col: HighsInt,
    bound: f64,
}

extern "C" {
    fn phase11a_model_rows(
        ncol: HighsInt,
        nrow: HighsInt,
        start: *const HighsInt,
        index: *const HighsInt,
        value: *const f64,
        col_lower: *const f64,
        col_upper: *const f64,
        row_lower: *const f64,
        row_upper: *const f64,
        integer: *const HighsInt,
        ops: *const DomainOp,
        len: usize,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn model_domain_activities_propagation_and_probe_rollback_match() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::lp_data::highs_lp::HighsLp;
    use highs_rust::mip::highs_clique_table::HighsCliqueTable;
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};

    let inf = f64::INFINITY;
    let mut model = HighsLp::new();
    model.num_col_ = 4;
    model.num_row_ = 4;
    model.col_cost_ = vec![0.0; 4];
    model.col_lower_ = vec![0.0, 0.0, -inf, -inf];
    model.col_upper_ = vec![5.0, 1.0, inf, inf];
    model.row_lower_ = vec![-inf, -2.0, -inf, -1.0];
    model.row_upper_ = vec![5.0, inf, 3.0, 6.0];
    let integer = [0, 1, 0, 0];
    model.integrality_ = vec![
        HighsVarType::Continuous,
        HighsVarType::Integer,
        HighsVarType::Continuous,
        HighsVarType::Continuous,
    ];
    model.set_matrix_dimensions();
    model.a_matrix_.start_ = vec![0, 3, 5, 7, 9];
    model.a_matrix_.index_ = vec![0, 1, 3, 0, 3, 1, 2, 2, 3];
    model.a_matrix_.value_ = vec![1.0, -1.0, -0.5, 2.0, 0.5, 2.0, 1.0, -1.0, 1.5];
    let cliques = HighsCliqueTable::new(4);
    let mut domain = BoundHistory::new(
        model.col_lower_.clone(),
        model.col_upper_.clone(),
        &model.integrality_,
        1e-7,
    )
    .with_model_rows(&model, 1e-9);
    // Propagate initially, then tighten a continuous bound into a binary
    // consequence. Backtrack and try the same probe with that binary fixed
    // the opposite way. Its row is already infeasible before propagation.
    let ops: Vec<_> = [
        (2, 0, 0.0),
        (0, 0, 4.0),
        (2, 0, 0.0),
        (3, 0, 0.0),
        (2, 0, 0.0),
        (0, 1, 1.0),
        (0, 0, 4.0),
        (2, 0, 0.0),
        (3, 0, 0.0),
        (2, 0, 0.0),
        (4, 0, 0.0),
        (5, 0, 0.0),
        (1, 3, -4.0),
        (2, 0, 0.0),
        (1, 2, -2.0),
        (2, 0, 0.0),
        (4, 0, 0.0),
        (2, 0, 0.0),
    ]
    .into_iter()
    .map(|(kind, col, bound)| DomainOp { kind, col, bound })
    .collect();
    let mut rust = Vec::new();
    let mut offsets = Vec::new();
    for (step, op) in ops.iter().enumerate() {
        offsets.push(rust.len());
        let mut propagated = false;
        match op.kind {
            0 | 1 => domain.change_bound_with_cliques(
                HighsDomainChange {
                    column: op.col,
                    boundtype: if op.kind == 0 {
                        HighsBoundType::Lower
                    } else {
                        HighsBoundType::Upper
                    },
                    boundval: op.bound,
                },
                Reason::branching(),
                &cliques,
            ),
            2 => {
                while domain.propagate_model_rows_batch(&cliques, None) {
                    propagated = true;
                }
            }
            3 => {
                domain.backtrack();
            }
            4 => domain.backtrack_to_global(),
            5 => domain.clear_changed_cols(0),
            _ => unreachable!(),
        }
        if step == 2 {
            assert_eq!(domain.bounds().1[1], 0.0);
            assert!(domain
                .reasons()
                .iter()
                .any(|&r| r.kind == Reason::MODEL_ROW_UPPER));
        } else if step == 6 {
            assert_eq!(
                domain.infeasibility_reason(),
                Some(Reason {
                    kind: Reason::MODEL_ROW_UPPER,
                    index: 0,
                })
            );
        } else if step == 8 {
            assert!(!domain.infeasible());
            assert_eq!(domain.bounds().0[1], 1.0);
        }
        rust.extend([
            u64::from(propagated),
            u64::from(domain.infeasible()),
            domain.changes().len() as u64,
        ]);
        for (&c, &r) in domain.changes().iter().zip(domain.reasons()) {
            rust.extend([
                c.column as u64,
                c.boundtype as u64,
                c.boundval.to_bits(),
                r.kind as u64,
                r.index as u64,
            ]);
        }
        let (lo, hi) = domain.bounds();
        rust.extend(lo.iter().chain(hi).map(|&v| v.to_bits()));
        rust.push(domain.changed_cols().len() as u64);
        rust.extend(domain.changed_cols().iter().map(|&c| c as u64));
        for row in 0..model.num_row_ {
            let (min, max) = domain.row_activities(row).unwrap();
            let min = if min.num_infinite == 0 {
                min.finite.to_f64()
            } else {
                -inf
            };
            let max = if max.num_infinite == 0 {
                max.finite.to_f64()
            } else {
                inf
            };
            rust.extend([min.to_bits(), max.to_bits()]);
        }
    }
    let mut cpp = vec![0; rust.len() + 500];
    // The test model and the operation program contain valid indices.
    let len = unsafe {
        phase11a_model_rows(
            model.num_col_,
            model.num_row_,
            model.a_matrix_.start_.as_ptr(),
            model.a_matrix_.index_.as_ptr(),
            model.a_matrix_.value_.as_ptr(),
            model.col_lower_.as_ptr(),
            model.col_upper_.as_ptr(),
            model.row_lower_.as_ptr(),
            model.row_upper_.as_ptr(),
            integer.as_ptr(),
            ops.as_ptr(),
            ops.len(),
            cpp.as_mut_ptr(),
            cpp.len(),
        )
    };
    assert!(len <= cpp.len());
    cpp.truncate(len);
    if let Some(i) = rust.iter().zip(&cpp).position(|(r, c)| r != c) {
        let step = offsets.partition_point(|&offset| offset <= i) - 1;
        panic!(
            "step {step}, word {}: Rust {} C++ {}",
            i - offsets[step],
            rust[i],
            cpp[i]
        );
    }
    assert_eq!(rust.len(), cpp.len());
}

extern "C" {
    fn phase11a_rebuild_implications(out: *mut u64, capacity: usize) -> usize;
}

#[test]
fn implications_rebuild_drops_deleted_literals_and_remaps_reasons() {
    use highs_rust::lp_data::hconst::HighsVarType;
    use highs_rust::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};
    use highs_rust::mip::highs_implications::{HighsImplications, Implication, VarBound};
    use highs_rust::presolve::highs_postsolve_stack::PostsolveIndexMaps;

    let mut store = HighsImplications::new(5, 3);
    for (col, binary, coef, constant, origin, upper, integral) in [
        (3, 0, -5.0, 17.0, 1, 19.0, true),
        (4, 1, -3.0, 8.0, 2, 9.0, false),
        (3, 2, -3.0, 9.0, 2, 19.0, true),
    ] {
        store.add_vub(
            col,
            binary,
            VarBound {
                coef,
                constant,
                origin,
            },
            upper,
            integral,
            1e-7,
        );
    }
    store.add_vlb(
        4,
        0,
        VarBound {
            coef: 3.0,
            constant: -7.0,
            origin: 0,
        },
        -13.0,
        false,
        1e-7,
    );
    for binary in 0..3 {
        store.add_implication(
            CliqueVar {
                col: binary,
                val: true,
            },
            3,
            Implication { lb: 2.0, ub: 8.0 },
        );
    }
    store.add_implication(
        CliqueVar { col: 0, val: false },
        1,
        Implication {
            lb: f64::NEG_INFINITY,
            ub: 0.0,
        },
    );
    store.add_implication(
        CliqueVar { col: 0, val: true },
        4,
        Implication {
            lb: f64::NEG_INFINITY,
            ub: -2.0,
        },
    );
    let col_map = [0, -1, 1, 2, 3];
    let row_map = [-1, 0, 1];
    let mut maps = PostsolveIndexMaps::new(3, 5);
    maps.compress(&row_map, &col_map);
    let types = [
        HighsVarType::Integer,
        HighsVarType::Integer,
        HighsVarType::Integer,
        HighsVarType::Continuous,
    ];
    let mut domain = BoundHistory::new(
        vec![0.0, 0.0, -7.0, -13.0],
        vec![1.0, 3.0, 19.0, 9.0],
        &types,
        1e-7,
    );
    store.rebuild(&col_map, &row_map, &maps, &domain);
    assert_eq!(store.num_implications(), 3);
    assert_eq!(store.vubs(2).find(&0).unwrap().origin, 0);
    assert_eq!(store.vlbs(3).find(&0).unwrap().origin, -1);
    let mut tape = vec![store.num_implications() as u64];
    for col in 0..4 {
        for tree in [store.vlbs(col), store.vubs(col)] {
            let start = tape.len();
            tape.push(0);
            tree.for_each(|&bin, b| {
                tape[start] += 1;
                tape.extend([
                    bin as u64,
                    b.origin as u64,
                    b.coef.to_bits(),
                    b.constant.to_bits(),
                ]);
                false
            });
        }
    }
    domain.change_bound_with_implications(
        HighsDomainChange {
            column: 0,
            boundtype: HighsBoundType::Lower,
            boundval: 1.0,
        },
        Reason::branching(),
        &HighsCliqueTable::new(4),
        Some(&store),
    );
    assert_eq!(domain.bounds().0[2], 2.0);
    assert_eq!(domain.bounds().1[2], 8.0);
    tape.extend([
        u64::from(domain.infeasible()),
        domain.changes().len() as u64,
    ]);
    for (c, r) in domain.changes().iter().zip(domain.reasons()) {
        tape.extend([
            c.column as u64,
            c.boundtype as u64,
            c.boundval.to_bits(),
            r.kind as u64,
            r.index as u64,
        ]);
    }
    let (lo, hi) = domain.bounds();
    tape.extend(lo.iter().chain(hi).map(|&x| x.to_bits()));
    let mut reference = [0; 128];
    // The pinned implementation uses the same fixed maps and writes one tape.
    let n = unsafe { phase11a_rebuild_implications(reference.as_mut_ptr(), reference.len()) };
    assert_eq!(tape, &reference[..n]);
}

extern "C" {
    fn phase11a_rebuild_cliques(out: *mut u64, capacity: usize) -> usize;
}

#[test]
fn clique_rebuild_preserves_only_intact_equalities() {
    use highs_rust::lp_data::hconst::{HighsVarType, K_HIGHS_I_INF};
    use highs_rust::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
    use highs_rust::mip::highs_domain::{BoundHistory, Reason};
    use highs_rust::presolve::highs_postsolve_stack::PostsolveIndexMaps;

    let mut table = HighsCliqueTable::new(6);
    let lit = |col| CliqueVar { col, val: true };
    table.do_add_clique(&[lit(3), lit(4)], true, K_HIGHS_I_INF);
    table.do_add_clique(&[lit(0), lit(1), lit(2), lit(5)], true, 0);
    let new_col = [0, -1, 1, 2, 3, 4];
    let mut maps = PostsolveIndexMaps::new(0, 6);
    maps.compress(&[], &new_col);
    let types = [HighsVarType::Integer; 5];
    let mut domain = BoundHistory::new(vec![0.0; 5], vec![1.0, 3.0, 1.0, 1.0, 1.0], &types, 1e-7);
    table.rebuild(&new_col, &maps, &domain);
    assert_eq!(table.num_cliques(), 2);
    let mut tape = vec![
        table.num_cliques() as u64,
        table.num_entries() as u64,
        table.deleted_rows().len() as u64,
    ];
    tape.extend(table.deleted_rows().iter().map(|&id| id as u64));
    let mut queries = 0;
    let literal = |i: HighsInt| CliqueVar {
        col: i / 2,
        val: i % 2 != 0,
    };
    for i in 0..10 {
        tape.push(table.num_literal_cliques(literal(i)) as u64);
        for j in 0..i {
            let id = table.find_common_clique_id(&mut queries, literal(i), literal(j));
            let clique = if id >= 0 { table.clique(id) } else { &[] };
            tape.push(clique.len() as u64);
            tape.extend(clique.iter().map(|&v| v.index() as u64));
        }
    }
    for column in [0, 2] {
        domain.change_bound_with_cliques(
            HighsDomainChange {
                column,
                boundtype: HighsBoundType::Upper,
                boundval: 0.0,
            },
            Reason::branching(),
            &table,
        );
        table.cleanup_fixed(&mut domain, None);
        tape.extend([
            u64::from(domain.infeasible()),
            domain.changes().len() as u64,
        ]);
        for (c, r) in domain.changes().iter().zip(domain.reasons()) {
            tape.extend([
                c.column as u64,
                c.boundtype as u64,
                c.boundval.to_bits(),
                r.kind as u64,
                r.index as u64,
            ]);
        }
        let (lo, hi) = domain.bounds();
        tape.extend(lo.iter().chain(hi).map(|&x| x.to_bits()));
    }
    assert_eq!(domain.bounds().0[3], 1.0);
    assert_eq!(domain.bounds().0[4], 0.0);
    let mut reference = [0; 256];
    // The pinned implementation uses the same fixed maps and writes one tape.
    let n = unsafe { phase11a_rebuild_cliques(reference.as_mut_ptr(), reference.len()) };
    assert_eq!(tape, &reference[..n]);
}
