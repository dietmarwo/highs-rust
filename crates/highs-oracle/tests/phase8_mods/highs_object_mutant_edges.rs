//! Stage 8b mutation check: edge programs for the `Highs` object that the
//! generator of `highs_object.rs` does not draw (see `tools/mutants.py`,
//! P8-M90 on). Each program is built on the port's shadow as the other
//! edges are; some operations are also checked for being kept or rejected:
//! a port-only note (`cxx::ub`) must reject exactly the operations where the
//! original reads or writes out of range, and must not reject any other.

use super::highs_object::{
    check_prog_in, diag_hessian, enc_arr_d, enc_arr_i, enc_basis, enc_model, enc_objective, enc_solution, ensure_header, report_gen,
    small_model, G8, REJECTIONS,
};
use highs_oracle::ffi5::Prog;
use highs_oracle::Tally;
use highs_rust::lp_data::hconst::{HighsBasisStatus, MatrixFormat};
use highs_rust::lp_data::hstruct::{HighsBasis, HighsLinearObjective, HighsSolution};
use highs_rust::model::highs_hessian::HighsHessian;
use highs_rust::model::highs_model::HighsModel;

/// Rejections so far whose reason contains `note`.
fn rejections(note: &str) -> u64 {
    REJECTIONS.with(|c| c.borrow().iter().filter(|(k, _)| k.contains(note)).map(|(_, v)| *v).sum())
}

/// The operation must be rejected, for the port-only note `note`.
fn rejected(g8: &mut G8, what: &str, note: &str, f: impl FnOnce(&mut Prog)) {
    let before = rejections(note);
    assert!(!g8.op(f), "{what}: the operation must be rejected (note \"{note}\")");
    assert_eq!(rejections(note), before + 1, "{what}: rejected for another reason than \"{note}\"");
}

/// The operation must be kept (the original defines it).
fn kept(g8: &mut G8, what: &str, f: impl FnOnce(&mut Prog)) {
    assert!(g8.op(f), "{what}: the operation must be kept");
}

fn pass_model(g8: &mut G8, what: &str, m: &HighsModel) {
    kept(g8, what, |p| {
        p.i(26);
        enc_model(p, m);
    });
}

/// `n` columns without rows, costs 1, bounds [0, 1].
fn no_row_model(n: usize) -> HighsModel {
    let mut m = small_model(false);
    m.lp_.num_col_ = n as _;
    m.lp_.num_row_ = 0;
    m.lp_.col_cost_ = vec![1.0; n];
    m.lp_.col_lower_ = vec![0.0; n];
    m.lp_.col_upper_ = vec![1.0; n];
    m.lp_.row_lower_.clear();
    m.lp_.row_upper_.clear();
    m.lp_.a_matrix_.start_ = vec![0; n + 1];
    m.lp_.a_matrix_.index_.clear();
    m.lp_.a_matrix_.value_.clear();
    m.lp_.set_matrix_dimensions();
    m
}

fn programs() -> Vec<(&'static str, Prog, String)> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut G8)| {
        let mut g8 = G8::new();
        f(&mut g8);
        let (p, dir) = g8.finish();
        out.push((name, p, dir));
    };

    // P8-M120: an asymmetric oracle with a NaN on the diagonal, so that the
    // check finds product errors after the asymmetry (exit_on_first_error
    // decides whether they are reported).
    add("Hessian oracle check past the first error", &|g8| {
        pass_model(g8, "model", &small_model(true));
        let qa: Vec<f64> = vec![2.0, 0.5, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, f64::NAN];
        kept(g8, "oracle", |p| {
            p.i(32).i(3).i(1).i(3).vd(&qa);
        });
        for flag in [0, 1, 0] {
            kept(g8, "check", |p| {
                p.i(33).i(flag);
            });
        }
    });

    // P8-M183: every presolve status, including those without a string.
    add("presolve status strings", &|g8| {
        for v in -1..=11 {
            kept(g8, "string", |p| {
                p.i(60).i(1).i(v);
            });
        }
    });

    // P8-M154: a primal solution longer than the LP (no rows, so no row
    // values are computed) is cut to the LP's size by returnFromHighs; a dual
    // solution longer than the LP (no columns) likewise.
    add("solutions longer than the LP", &|g8| {
        pass_model(g8, "no rows", &no_row_model(3));
        let s = |cv: Vec<f64>, rd: Vec<f64>| HighsSolution { value_valid: true, dual_valid: true, col_value: cv, col_dual: vec![], row_value: vec![], row_dual: rd };
        for cv in [vec![0.5, 1.0, 0.0, 7.0], vec![0.5, 1.0, 0.0, 7.0, 8.0], vec![0.0, 0.0, 1.0]] {
            kept(g8, "setSolution", |p| {
                p.i(47);
                enc_solution(p, &s(cv.clone(), vec![]));
            });
        }
        let mut m = small_model(false);
        m.lp_.num_col_ = 0;
        m.lp_.col_cost_.clear();
        m.lp_.col_lower_.clear();
        m.lp_.col_upper_.clear();
        pass_model(g8, "no columns", &m);
        kept(g8, "setSolution", |p| {
            p.i(47);
            enc_solution(p, &s(vec![], vec![1.0, 2.0, 3.0]));
        });
    });

    // P8-M130: clearModelNames leaves the column hash formed for the old
    // names, so a name passed afterwards reads as a duplicate there, and
    // getColByName reports it without forming the hash again.
    add("stale column name hash", &|g8| {
        pass_model(g8, "model", &small_model(true));
        for (op, name) in [(54, &b"y"[..]), (55, b"r1")] {
            kept(g8, "byName", |p| {
                p.i(op).s(name);
            });
        }
        kept(g8, "clearModelNames", |p| {
            p.i(71).i(4);
        });
        for (op, name) in [(37, &b"x"[..]), (38, b"r0")] {
            kept(g8, "passName", |p| {
                p.i(op).i(0).s(name);
            });
        }
        for (op, name) in [(54, &b"x"[..]), (55, b"r0"), (54, b"y"), (54, b"z")] {
            kept(g8, "byName", |p| {
                p.i(op).s(name);
            });
        }
    });

    // P8-M185, P8-M187, P8-M188: writeSolution with ranging on, each to a
    // file of its own (a later write to the same file would hide it).
    add("ranging on in writeSolution", &|g8| {
        pass_model(g8, "LP", &small_model(true));
        kept(g8, "ranging", |p| {
            p.i(9).s(b"ranging").s(b"on");
        });
        for (k, style) in [0, 1, 2, 3, 4, 5, -1].into_iter().enumerate() {
            let f = format!("@lp{k}.sol");
            kept(g8, "writeSolution", |p| {
                p.i(57).s(f.as_bytes()).i(style);
            });
        }
        let mut m = small_model(true);
        m.hessian_ = diag_hessian(3);
        pass_model(g8, "QP", &m);
        for (k, style) in [0, 1, 4].into_iter().enumerate() {
            let f = format!("@qp{k}.sol");
            kept(g8, "writeSolution", |p| {
                p.i(57).s(f.as_bytes()).i(style);
            });
        }
    });

    // P8-M155, P8-M156: the sparse setSolution reads num_entries entries of
    // index and value, or num_col of value without index: no read past the
    // ends here, so both must be kept.
    add("sparse setSolution in its domain", &|g8| {
        pass_model(g8, "model", &small_model(true));
        for (num, index, value) in [
            (0, None, None),
            (5, None, Some(vec![1.0, 0.5, 0.0])),
            (4, None, Some(vec![0.0, 1.0, 0.5])),
        ] {
            kept(g8, "setSolution(sparse)", |p| {
                p.i(48).i(num);
                enc_arr_i(p, &index);
                enc_arr_d(p, &value);
            });
        }
    });

    // P8-M169 (equivalent): MIP profiling is asked for only with dev logging
    // on, so an alien basis with the MIP-time analysis bit and no dev logging
    // is kept.
    add("alien basis with the MIP-time analysis level", &|g8| {
        pass_model(g8, "model", &small_model(true));
        kept(g8, "analysis level", |p| {
            p.i(7).s(b"highs_analysis_level").i(128);
        });
        let b = HighsBasis {
            valid: false,
            alien: true,
            useful: true,
            was_alien: true,
            debug_id: -1,
            debug_update_count: -1,
            debug_origin_name: b"None".to_vec(),
            col_status: vec![HighsBasisStatus::Basic, HighsBasisStatus::Lower, HighsBasisStatus::Basic],
            row_status: vec![HighsBasisStatus::Basic, HighsBasisStatus::Basic],
        };
        kept(g8, "setBasis", |p| {
            p.i(49);
            enc_basis(p, &b);
            p.s(b"alien");
        });
    });

    // The port-only notes that the generator does not reach: each must
    // reject its operation (P8-M107, P8-M113, P8-M122, P8-M197, P8-M216,
    // P8-M217, P8-M218).
    add("port-only notes", &|g8| {
        // passModel analyses a row-wise LP as a column-wise one
        kept(g8, "analysis level", |p| {
            p.i(7).s(b"highs_analysis_level").i(1);
        });
        let mut m = small_model(false);
        m.lp_.num_col_ = 2;
        m.lp_.num_row_ = 3;
        m.lp_.col_cost_ = vec![1.0, 1.0];
        m.lp_.col_lower_ = vec![0.0, 0.0];
        m.lp_.col_upper_ = vec![1.0, 1.0];
        m.lp_.row_lower_ = vec![0.0; 3];
        m.lp_.row_upper_ = vec![2.0; 3];
        m.lp_.a_matrix_.format_ = MatrixFormat::Rowwise;
        m.lp_.a_matrix_.start_ = vec![0, 1, 2, 3];
        m.lp_.a_matrix_.index_ = vec![0, 1, 0];
        m.lp_.a_matrix_.value_ = vec![1.0, 1.0, 1.0];
        m.lp_.a_matrix_.num_col_ = 2;
        m.lp_.a_matrix_.num_row_ = 3;
        rejected(g8, "row-wise LP analysed", "passModel analyses an LP", |p| {
            p.i(26);
            enc_model(p, &m);
        });
        // analyseMatrixSparsity on an LP without rows
        rejected(g8, "LP without rows analysed", "analyseMatrixSparsity reads catK[-1]", |p| {
            p.i(26);
            enc_model(p, &no_row_model(2));
        });
        kept(g8, "analysis level", |p| {
            p.i(7).s(b"highs_analysis_level").i(0);
        });
        // raw passModel with a cost vector shorter than num_col
        rejected(g8, "short costs", "passModel reads past the end of costs", |p| {
            p.i(29).i(3).i(0).i(0).i(1).i(1).d(0.0);
            enc_arr_d(p, &Some(vec![1.0, 2.0]));
            enc_arr_d(p, &Some(vec![0.0; 3]));
            enc_arr_d(p, &Some(vec![1.0; 3]));
            enc_arr_d(p, &Some(vec![]));
            enc_arr_d(p, &Some(vec![]));
            enc_arr_i(p, &Some(vec![]));
            enc_arr_i(p, &Some(vec![]));
            enc_arr_d(p, &Some(vec![]));
            enc_arr_i(p, &None);
        });
        pass_model(g8, "model", &small_model(true));
        // passLinearObjectives with fewer objectives than counted
        let lo = HighsLinearObjective { coefficients: vec![1.0; 3], ..Default::default() };
        rejected(g8, "short objectives", "passLinearObjectives reads past the end", |p| {
            p.i(34).i(2).i(1).i(1);
            enc_objective(p, &lo);
        });
        // matrixImage of a row-wise matrix
        kept(g8, "row-wise", |p| {
            p.i(71).i(1).i(2);
        });
        rejected(g8, "row-wise picture", "writeMatrixPicToFile reads outside", |p| {
            p.i(41).s(b"@m").s(b"");
        });
        // writeLocalModel to MPS of a QP whose last column has no cost, no
        // entries and an empty Hessian column (passModel would complete the
        // diagonal): noCostZeroColumn reads q_value[num_nz]
        let mut m = small_model(false);
        m.lp_.num_col_ = 2;
        m.lp_.num_row_ = 1;
        m.lp_.col_cost_ = vec![1.0, 0.0];
        m.lp_.col_lower_ = vec![0.0, 0.0];
        m.lp_.col_upper_ = vec![1.0, 1.0];
        m.lp_.row_lower_ = vec![0.0];
        m.lp_.row_upper_ = vec![1.0];
        m.lp_.a_matrix_.start_ = vec![0, 1, 1];
        m.lp_.a_matrix_.index_ = vec![0];
        m.lp_.a_matrix_.value_ = vec![1.0];
        m.lp_.set_matrix_dimensions();
        let mut h = HighsHessian::new();
        h.dim_ = 2;
        h.start_ = vec![0, 1, 1];
        h.index_ = vec![0];
        h.value_ = vec![2.0];
        m.hessian_ = h;
        rejected(g8, "MPS of the QP", "H24: writeMps reads past the Hessian", |p| {
            p.i(45);
            enc_model(p, &m);
            p.s(b"@q.mps");
        });
        // A log file closed while readOptions still reports to it: the
        // options file switches the log file, then has an error line
        kept(g8, "log file", |p| {
            p.i(9).s(b"log_file").s(b"@a.log");
        });
        let text = format!("log_file = {}/b.log\nnonsense\n", g8.gen_dir);
        kept(g8, "options file", |p| {
            p.i(69).s(b"@x.set").s(text.as_bytes());
        });
        rejected(g8, "report to a closed log file", "a log stream that fclose has closed", |p| {
            p.i(11).s(b"@x.set");
        });
    });

    // P8-M236, P8-M238: a model name longer than eight bytes, and the
    // objective offset of a model with a negative offset.
    add("model name and objective offset", &|g8| {
        let mut m = small_model(true);
        m.lp_.offset_ = -2.5;
        pass_model(g8, "model", &m);
        kept(g8, "passModelName", |p| {
            p.i(39).s(b"a_model_name_of_24_bytes");
        });
        for kind in [9, 10] {
            kept(g8, "getters", |p| {
                p.i(51).i(kind);
            });
        }
    });

    // P8-M214 (equivalent): options file lines with a NUL byte, in error
    // messages that print them with %s.
    add("options file lines with NUL", &|g8| {
        for (k, text) in [&b"ab\0cd\n"[..], b"presolve = o\0ff\n", b"time_limit = 1\0x\n"].into_iter().enumerate() {
            let f = format!("@n{k}.set");
            kept(g8, "write", |p| {
                p.i(69).s(f.as_bytes()).s(text);
            });
            kept(g8, "readOptions", |p| {
                p.i(11).s(f.as_bytes());
            });
        }
    });
    out
}

#[test]
fn highs_object_mutant_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir)) in programs().into_iter().enumerate() {
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report_gen(&t, "Highs object mutant edges");
}
