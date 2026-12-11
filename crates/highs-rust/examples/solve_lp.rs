//! Solve a small LP with the `Highs` class, then change a bound and
//! re-solve from the current basis.
//!
//! Run with `cargo run -p highs-rust --example solve_lp`.

use highs_rust::embed::{guarded, Outside};
use highs_rust::highs::Highs;
use highs_rust::lp_data::hconst::{HighsModelStatus, MatrixFormat, ObjSense};
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_status::HighsStatus;
use std::panic::AssertUnwindSafe;

fn main() -> Result<(), Outside> {
    // min -x - y  subject to  x + y <= 4,  x + 2y <= 3,  x, y >= 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![f64::INFINITY, f64::INFINITY];
    lp.row_lower_ = vec![f64::NEG_INFINITY, f64::NEG_INFINITY];
    lp.row_upper_ = vec![4.0, 3.0];
    lp.sense_ = ObjSense::Minimize;
    lp.a_matrix_.format_ = MatrixFormat::Colwise;
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 2.0];

    let mut highs = Highs::new();
    assert_eq!(
        highs.set_option_value_bool("output_flag", false),
        HighsStatus::Ok
    );
    // More than one thread is not ported yet; the default (0) means one
    // per core.
    assert_eq!(highs.set_option_value_int("threads", 1), HighsStatus::Ok);
    // The solver selection could pick the interior point method, which is
    // not ported for LPs yet.
    assert_eq!(
        highs.set_option_value_string("solver", "simplex"),
        HighsStatus::Ok
    );
    assert_eq!(highs.pass_model_lp(lp), HighsStatus::Ok);

    // `guarded` turns a call that leaves the ported domain into an error
    // instead of a result that could differ from HiGHS.
    let status = guarded(AssertUnwindSafe(|| highs.run()))?;
    assert_eq!(status, HighsStatus::Ok);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::Optimal);
    println!(
        "x = {:?}, objective {}",
        highs.get_solution().col_value,
        highs.get_objective_value()
    );

    // Re-solve from the current basis after a bound change.
    assert_eq!(highs.change_col_bounds(0, 0.0, 2.0), HighsStatus::Ok);
    let status = guarded(AssertUnwindSafe(|| highs.run()))?;
    assert_eq!(status, HighsStatus::Ok);
    println!(
        "objective {} after the bound change; simplex iterations: {}",
        highs.get_objective_value(),
        highs.get_info().simplex_iteration_count
    );
    Ok(())
}
