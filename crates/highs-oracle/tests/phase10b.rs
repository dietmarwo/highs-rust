//! Bitwise comparison of IPX model conversion, starting point and diagonal KKT solves.

use highs_oracle::ffi::oracle_highsint_bytes;
use highs_rust::highs::Highs;
use highs_rust::ipm::ipx::basis::Basis;
use highs_rust::ipm::ipx::guess_basis::guess_basis;
use highs_rust::ipm::ipx::ipm::{run_diagonal, starting_point, IpmOptions};
use highs_rust::ipm::ipx::iterate::Iterate;
use highs_rust::ipm::ipx::kkt_solver_diag::DiagonalKkt;
use highs_rust::ipm::ipx::model::{Dualize, Model};
use highs_rust::ipm::ipx::sparse_matrix::SparseMatrix;
use highs_rust::ipm::ipx_wrapper::IpxData;
use highs_rust::lp_data::hconst::ObjSense;
use highs_rust::lp_data::highs_status::HighsStatus;
use std::ffi::CString;
use std::path::Path;

extern "C" {
    fn phase10b_model(
        path: *const std::ffi::c_char,
        adjust: bool,
        scale: bool,
        dualize: i32,
        solve: bool,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
    fn phase10b_centring(
        which: i32,
        limit: highs_rust::util::highs_int::HighsInt,
        stop: i32,
        out: *mut u64,
        capacity: usize,
    ) -> usize;
}

#[test]
fn quiet_centring_entry_point_matches_pinned_highs() {
    use highs_rust::lp_data::hconst::K_CALLBACK_IPM_INTERRUPT;
    use highs_rust::lp_data::highs_lp::HighsLp;
    use std::cell::RefCell;
    use std::rc::Rc;
    for kind in [0, 1] {
        let mut highs = Highs::new();
        assert_eq!(
            highs.set_option_value_bool("output_flag", false),
            HighsStatus::Ok
        );
        assert_eq!(
            highs.set_option_value_bool("run_centring", true),
            HighsStatus::Ok
        );
        assert_eq!(highs.set_option_value_int("threads", 1), HighsStatus::Ok);
        assert_eq!(
            highs.set_option_value_string("solver", "ipx"),
            HighsStatus::Ok
        );
        assert_eq!(
            highs.set_option_value_string("presolve", "off"),
            HighsStatus::Ok
        );
        assert_eq!(
            highs.set_option_value_string("run_crossover", "off"),
            HighsStatus::Ok
        );
        assert_eq!(
            highs.set_option_value_double(
                "centring_ratio_tolerance",
                if kind == 0 { 100.0 } else { 3.0 }
            ),
            HighsStatus::Ok
        );
        let mut lp = HighsLp::new();
        lp.num_col_ = 3;
        lp.num_row_ = 3;
        lp.offset_ = 1.25;
        lp.col_cost_ = vec![0.0; 3];
        lp.col_lower_ = vec![0.0, 0.0, -2.0];
        lp.col_upper_ = vec![10.0, 4.0, 5.0];
        lp.row_lower_ = vec![f64::NEG_INFINITY, 1.0, f64::NEG_INFINITY];
        lp.row_upper_ = vec![if kind == 0 { 2.0 } else { 0.125 }, f64::INFINITY, 4.0];
        lp.set_matrix_dimensions();
        lp.a_matrix_.start_ = vec![0, 2, 4, 6];
        lp.a_matrix_.index_ = vec![0, 1, 0, 2, 1, 2];
        lp.a_matrix_.value_ = vec![1.0, 16.0, -0.5, 1.0, 1.0, -1.0];
        assert_eq!(highs.pass_model_lp(lp.clone()), HighsStatus::Ok);
        for (limit, stop) in [(0, 0), (1, 0), (200, 0), (200, 1), (200, 2), (200, 3)] {
            highs.clear_solver();
            assert_eq!(
                highs.set_option_value_int("ipm_iteration_limit", limit),
                HighsStatus::Ok
            );
            let mut reference = [0; 2048];
            let count = unsafe {
                phase10b_centring(kind, limit, stop, reference.as_mut_ptr(), reference.len())
            };
            assert!((1..=reference.len()).contains(&count));
            let callbacks = Rc::new(RefCell::new(Vec::new()));
            if stop == 1 || stop == 2 {
                let events = callbacks.clone();
                assert_eq!(highs.set_callback(Some(Rc::new(move |kind, message, data, input| {
                    assert_eq!(kind, K_CALLBACK_IPM_INTERRUPT);
                    assert_eq!(message, b"IPM interrupt");
                    events.borrow_mut().push(data.ipm_iteration_count as u64);
                    input.user_interrupt = stop == 1 || data.ipm_iteration_count >= 0;
                }))), HighsStatus::Ok);
                assert_eq!(highs.start_callback(K_CALLBACK_IPM_INTERRUPT), HighsStatus::Ok);
            } else {
                assert_eq!(highs.set_callback(None), HighsStatus::Ok);
            }
            if stop == 3 {
                assert_eq!(highs.set_option_value_double("time_limit", 0.0), HighsStatus::Ok);
            }
            let call = highs.run();
            let info = highs.get_info();
            let point = highs.get_solution();
            let mut rust = vec![
                call as i64 as u64,
                *highs.get_model_status() as u64,
                info.ipm_iteration_count as u64,
                info.centring_status as u64,
                info.crossover_iteration_count as u64,
                u64::from(point.value_valid),
                u64::from(point.dual_valid),
                u64::from(highs.get_basis().valid),
                info.objective_function_value.to_bits(),
            ];
            for v in [
                &point.col_value,
                &point.row_value,
                &point.col_dual,
                &point.row_dual,
            ] {
                add_real(&mut rust, v);
            }
            let callbacks = callbacks.borrow();
            rust.push(callbacks.len() as u64);
            rust.extend(callbacks.iter().copied());
            assert_eq!(rust, reference[..count], "kind={kind}, limit={limit}, stop={stop}");
        }
    }
}

fn add_real(words: &mut Vec<u64>, values: &[f64]) {
    words.push(values.len() as u64);
    words.extend(values.iter().map(|value| value.to_bits()));
}

fn add_matrix(words: &mut Vec<u64>, matrix: &SparseMatrix) {
    let csc = matrix.csc();
    words.push(csc.start.len() as u64);
    words.extend(csc.start.iter().map(|&x| x as u64));
    words.push(csc.index.len() as u64);
    words.extend(csc.index.iter().map(|&x| x as u64));
    words.extend(csc.value.iter().map(|x| x.to_bits()));
}

#[test]
fn primal_dual_model_and_diagonal_kkt_match_the_reference() {
    assert_eq!(
        unsafe { oracle_highsint_bytes() } as usize,
        std::mem::size_of::<highs_rust::util::highs_int::HighsInt>()
    );
    let instances =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    for (name, solve) in [
        ("afiro.mps", true),
        ("adlittle.mps", true),
        ("small_mip.mps", true),
        ("p0548.mps", true),
        ("25fv47.mps", false),
        ("flugpl.mps", false),
    ] {
        let path = instances.join(name);
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let mut highs = Highs::new();
        assert_eq!(
            highs.set_option_value_bool("output_flag", false),
            HighsStatus::Ok
        );
        assert_ne!(highs.read_model(path.to_str().unwrap()), HighsStatus::Error);
        for adjust in [false, true] {
            let mut lp = highs.get_lp().clone();
            if adjust {
                lp.sense_ = ObjSense::Maximize;
                lp.offset_ = 1.25;
                lp.row_lower_[0] = f64::NEG_INFINITY;
                lp.row_upper_[0] = f64::INFINITY;
                lp.row_lower_[1] = -2.0;
                lp.row_upper_[1] = 3.25;
                lp.col_lower_[0] = f64::NEG_INFINITY;
                lp.col_upper_[0] = 6.25;
                lp.col_lower_[1] = f64::NEG_INFINITY;
                lp.col_upper_[1] = f64::INFINITY;
            }
            let data = IpxData::from_lp(&lp);
            for scale in [false, true] {
                for (strategy, dualize) in [
                    (0, Dualize::Never),
                    (1, Dualize::Always),
                    (-1, Dualize::Lukas),
                    (-2, Dualize::Filippo),
                ] {
                    let mut reference = vec![0; 400_000];
                    // The model path is a NUL-terminated string, and the shim
                    // copies at most the given output capacity.
                    let count = unsafe {
                        phase10b_model(
                            c_path.as_ptr(),
                            adjust,
                            scale,
                            strategy,
                            solve,
                            reference.as_mut_ptr(),
                            reference.len(),
                        )
                    };
                    assert!((1..=reference.len()).contains(&count), "{name}: {count}");
                    let mut words = vec![data.offset.to_bits()];
                    for v in [&data.matrix.start, &data.matrix.index] {
                        words.push(v.len() as u64);
                        words.extend(v.iter().map(|&x| x as u64));
                    }
                    for v in [
                        &data.matrix.value,
                        &data.cost,
                        &data.lower,
                        &data.upper,
                        &data.rhs,
                    ] {
                        add_real(&mut words, v);
                    }
                    words.push(data.row_type.len() as u64);
                    words.extend(data.row_type.iter().map(|&x| u64::from(x)));
                    let model = Model::load(&data, scale, dualize).unwrap();
                    words.extend([
                        model.num_rows as u64,
                        model.num_cols as u64,
                        u64::from(model.dualized),
                        model.dense_columns as u64,
                        model.norm_c.to_bits(),
                        model.norm_bounds.to_bits(),
                    ]);
                    add_matrix(&mut words, &model.ai);
                    add_matrix(&mut words, &model.ait);
                    for v in [&model.b, &model.c, &model.lower, &model.upper] {
                        add_real(&mut words, v);
                    }
                    let mut point = Iterate::new(&model);
                    for (j, state) in point.state.iter().enumerate() {
                        point.x[j] = (j % 13) as f64 * 0.125 - 0.5;
                        if state.lower_barrier() {
                            point.xl[j] = 1.0 + (j % 7) as f64 * 0.25;
                            point.zl[j] = 0.125 + (j % 11) as f64 * 0.125;
                        }
                        if state.upper_barrier() {
                            point.xu[j] = 2.0 + (j % 5) as f64 * 0.5;
                            point.zu[j] = 0.5 + (j % 3) as f64 * 0.5;
                        }
                    }
                    for (i, y) in point.y.iter_mut().enumerate() {
                        *y = (i % 11) as f64 * 0.25 - 1.0;
                    }
                    let user = model.recover_interior(point.view());
                    for v in [
                        &user.x,
                        &user.lower_slack,
                        &user.upper_slack,
                        &user.slack,
                        &user.y,
                        &user.lower_dual,
                        &user.upper_dual,
                    ] {
                        add_real(&mut words, v);
                    }
                    let solution = data.recover(&lp, &user);
                    for v in [
                        &solution.col_value,
                        &solution.row_value,
                        &solution.col_dual,
                        &solution.row_dual,
                    ] {
                        add_real(&mut words, v);
                    }
                    if solve {
                        let basis_begin = words.len();
                        for kind in 0..3 {
                            let weights: Vec<_> = (0..model.ai.column_count()).map(|j| {
                                if kind == 1 && j % 3 == 0 {
                                    f64::INFINITY
                                } else if model.lower[j] == model.upper[j] || (kind == 2 && j % 5 == 0) {
                                    0.0
                                } else if !model.lower[j].is_finite() && !model.upper[j].is_finite() {
                                    f64::INFINITY
                                } else {
                                    1.0 + (j % 7) as f64
                                }
                            }).collect();
                            let basis = guess_basis(&model, &weights, || false).unwrap();
                            words.push(basis.len() as u64);
                            words.extend(basis.into_iter().map(|col| col as u64));
                            assert!(guess_basis(&model, &weights, || true).is_none());
                        }
                        let mut basis_point = point.clone();
                        let (basis, info) = Basis::starting(&model, &mut basis_point, || false)
                            .unwrap_or_else(|e| panic!("starting basis {name}, {adjust}, {scale}, {strategy}: {e:?}"));
                        words.extend([0, info.repairs as u64, info.dependencies_rows as u64,
                            info.dependencies_cols as u64, info.rows_inconsistent as u64,
                            info.cols_inconsistent as u64, info.updates_start as u64,
                            basis.factorizations as u64, basis.updates as u64]);
                        words.extend(basis.columns.iter().map(|&j| j as u64));
                        words.extend((0..model.ai.column_count()).map(|j| basis.status(j) as u64));
                        for item in [&basis_point.x, &basis_point.xl, &basis_point.xu,
                            &basis_point.y, &basis_point.zl, &basis_point.zu] {
                            add_real(&mut words, item);
                        }
                        if let Some(position) = (basis_begin..words.len())
                            .find(|&i| words[i] != reference[i])
                        {
                            panic!("{name}, adjust={adjust}, scale={scale}, strategy={strategy}, starting basis word {}: Rust {:#x} C++ {:#x}",
                                position - basis_begin, words[position], reference[position]);
                        }
                        let initial = point.evaluate(&model);
                        words.push(initial.mu.to_bits());
                        for v in [
                            &initial.residuals.equality,
                            &initial.residuals.lower,
                            &initial.residuals.upper,
                            &initial.residuals.dual,
                        ] {
                            add_real(&mut words, v);
                        }
                        for barrier in [None, Some((point.view(), initial.mu))] {
                            let kkt = DiagonalKkt::factorize(&model, barrier);
                            let mut total_iterations = 0;
                            for (limit, expired) in [
                                (Some(0), false),
                                (Some(7), false),
                                (None, false),
                                (None, true),
                            ] {
                                let result = kkt.solve(&point.x, &point.y, 1e-8, limit, || expired);
                                total_iterations += result.iterations;
                                words.push(result.status as u64);
                                words.push(total_iterations as u64);
                                add_real(&mut words, &result.x);
                                add_real(&mut words, &result.y);
                            }
                        }
                        match starting_point(&model, || false) {
                            Ok((point, iterations)) => {
                                words.extend([0, iterations as u64]);
                                for v in [
                                    &point.x, &point.xl, &point.xu, &point.y, &point.zl, &point.zu,
                                ] {
                                    add_real(&mut words, v);
                                }
                                let evaluation = point.evaluate(&model);
                                words.extend(
                                    [
                                        evaluation.primal_objective,
                                        evaluation.dual_objective,
                                        evaluation.primal_residual,
                                        evaluation.dual_residual,
                                        evaluation.complementarity,
                                        evaluation.mu,
                                        evaluation.mu_min,
                                        evaluation.mu_max,
                                    ]
                                    .map(f64::to_bits),
                                );
                            }
                            Err((status, iterations)) => {
                                words.extend([status as u64, iterations as u64]);
                            }
                        }
                        for cap in [1, 3, 80] {
                            let driver_offset = words.len();
                            let (mut point, start_iterations) = starting_point(&model, || false)
                                .ok()
                                .expect("starting point");
                            let options = IpmOptions {
                                iteration_limit: cap,
                                kkt_iteration_limit: Some(10 + model.num_rows / 20),
                                run_centring: cap == 80,
                                ..IpmOptions::default()
                            };
                            let result =
                                run_diagonal(&model, &mut point, &options, || false, |_| false);
                            words.extend([
                                result.status as u64,
                                result.error as u64,
                                result.iterations as u64,
                                (start_iterations + result.kkt_iterations) as u64,
                                u64::from(result.centred.is_some()),
                                u64::from(result.centred.unwrap_or(false)),
                            ]);
                            assert_eq!(
                                &words[driver_offset..],
                                &reference[driver_offset..driver_offset + 6],
                                "{name}, adjust={adjust}, scale={scale}, strategy={strategy}, cap={cap}"
                            );
                            for v in [
                                &point.x, &point.xl, &point.xu, &point.y, &point.zl, &point.zu,
                            ] {
                                add_real(&mut words, v);
                            }
                        }
                    }
                    let key = (name, adjust, scale, strategy);
                    assert_eq!(words.len(), count, "{key:?}");
                    if let Some(position) = words.iter().zip(&reference).position(|(r, c)| r != c) {
                        panic!(
                            "{key:?}, word {position}: Rust {:#x} C++ {:#x}",
                            words[position], reference[position]
                        );
                    }
                }
            }
        }
    }
}
