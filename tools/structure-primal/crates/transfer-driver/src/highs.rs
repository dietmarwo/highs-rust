use crate::{monotonic_ns, Hooks, SolveResult};
use highs_rust::embed::guarded;
use highs_rust::highs::Highs;
use highs_rust::lp_data::hconst::{
    HighsVarType, MatrixFormat, ObjSense, K_CALLBACK_IPM_INTERRUPT, K_CALLBACK_MIP_INTERRUPT,
    K_CALLBACK_SIMPLEX_INTERRUPT,
};
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_status::HighsStatus;
use highs_rust::lp_data::hstruct::HighsSolution;
use highs_rust::study_trace::{self, Event};
use highs_rust::util::highs_int::HighsInt;
use serde_json::json;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use structure_primal::{Kind, Model};

const CHECK_INTERVAL: usize = 256;

fn bounds_valid(lower: f64, upper: f64) -> bool {
    lower <= upper
        && lower != f64::INFINITY
        && upper != f64::NEG_INFINITY
        // The default HiGHS infinity threshold would change finite bounds.
        && (!lower.is_finite() || lower.abs() < 1e20)
        && (!upper.is_finite() || upper.abs() < 1e20)
}

fn checked_index(value: usize) -> Result<HighsInt, String> {
    HighsInt::try_from(value).map_err(|_| "model exceeds HiGHS signed index range".into())
}

fn exact_sum(a: f64, b: f64) -> Option<f64> {
    // FastTwoSum gives the exact residual when the larger operand comes first.
    let (larger, smaller) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let sum = larger + smaller;
    (sum.is_finite() && smaller == sum - larger).then_some(sum)
}

fn as_highs(model: &Model, check: &impl Fn() -> Result<(), String>) -> Result<HighsLp, String> {
    check()?;
    let columns = model.kinds.len();
    let mut lp = HighsLp {
        num_col_: checked_index(columns)?,
        num_row_: checked_index(model.rows.len())?,
        sense_: if model.maximize {
            ObjSense::Maximize
        } else {
            ObjSense::Minimize
        },
        offset_: model.offset,
        ..HighsLp::default()
    };
    if !model.offset.is_finite()
        || [model.lower.len(), model.upper.len(), model.costs.len()] != [columns; 3]
    {
        return Err("invalid column dimensions or objective offset".into());
    }
    for begin in (0..columns).step_by(CHECK_INTERVAL) {
        check()?;
        let end = (begin + CHECK_INTERVAL).min(columns);
        for column in begin..end {
            let kind = model.kinds[column];
            let mut lower = model.lower[column];
            let mut upper = model.upper[column];
            let cost = model.costs[column];
            if !bounds_valid(lower, upper) || !cost.is_finite() || cost.abs() >= 1e20 {
                return Err(format!(
                    "column {column} has invalid bounds or cost for HiGHS"
                ));
            }
            // HiGHS represents binary variables as bounded integer variables.
            if kind == Kind::Binary {
                lower = lower.max(0.0);
                upper = upper.min(1.0);
                if lower > upper {
                    return Err(format!("binary column {column} has an empty domain"));
                }
            }
            lp.col_lower_.push(lower);
            lp.col_upper_.push(upper);
            lp.col_cost_.push(cost);
            lp.integrality_.push(if kind == Kind::Continuous {
                HighsVarType::Continuous
            } else {
                HighsVarType::Integer
            });
        }
    }
    let matrix = &mut lp.a_matrix_;
    matrix.format_ = MatrixFormat::Rowwise;
    matrix.num_col_ = lp.num_col_;
    matrix.num_row_ = lp.num_row_;
    matrix.start_ = vec![0];
    let mut sorted = Vec::new();
    for (row_index, row) in model.rows.iter().enumerate() {
        check()?;
        if !bounds_valid(row.lo, row.hi) {
            return Err(format!("row {row_index} has invalid bounds for HiGHS"));
        }
        lp.row_lower_.push(row.lo);
        lp.row_upper_.push(row.hi);
        let mut ordered = true;
        let mut last = None;
        for chunk in row.terms.chunks(CHECK_INTERVAL) {
            check()?;
            for &(column, value) in chunk {
                if column >= columns || !value.is_finite() {
                    return Err(format!(
                        "row {row_index} has an invalid coefficient or column"
                    ));
                }
                ordered &= last.is_none_or(|previous| previous <= column);
                last = Some(column);
            }
        }
        let terms = if ordered {
            row.terms.as_slice()
        } else {
            sorted.clear();
            sorted.extend_from_slice(&row.terms);
            sorted.sort_by_key(|&(column, _)| column);
            sorted.as_slice()
        };
        let mut terms = terms.iter().peekable();
        let mut operations = 0usize;
        while let Some(&(column, mut value)) = terms.next() {
            while let Some(&&(_, duplicate)) = terms.peek().filter(|term| term.0 == column) {
                value = exact_sum(value, duplicate).ok_or_else(|| format!(
                    "HiGHS cannot represent the repeated coefficients of row {row_index}, column {column} exactly"
                ))?;
                terms.next();
                operations += 1;
                if operations % CHECK_INTERVAL == 0 {
                    check()?;
                }
            }
            if value != 0.0 {
                matrix.index_.push(checked_index(column)?);
                matrix.value_.push(value);
            }
            operations += 1;
            if operations % CHECK_INTERVAL == 0 {
                check()?;
            }
        }
        matrix.start_.push(checked_index(matrix.value_.len())?);
    }
    check()?;
    Ok(lp)
}

fn status_ok(status: HighsStatus, context: &str) -> Result<(), String> {
    if status == HighsStatus::Ok {
        Ok(())
    } else {
        Err(format!("HiGHS {context}: {status:?}"))
    }
}

struct TraceGuard;

impl Drop for TraceGuard {
    fn drop(&mut self) {
        study_trace::install(None);
    }
}

fn install_trace(hooks: Rc<dyn Hooks>, supplied: Option<Vec<f64>>) -> TraceGuard {
    study_trace::install(Some(Box::new(move |event| match event {
        Event::Phase { name, status } => hooks.phase(name, json!({"status": status})),
        Event::Model { name, status, lp } => hooks.phase(
            name,
            json!({
                "status": status,
                "rows": lp.num_row_,
                "columns": lp.num_col_,
                "nonzeros": lp.a_matrix_.num_nz(),
            }),
        ),
        Event::Progress {
            name,
            status,
            rows,
            columns,
            pivots,
            nodes,
            bound,
            objective,
        } => {
            hooks.phase(
                name,
                json!({
                    "status": status,
                    "rows": rows,
                    "columns": columns,
                    "pivots": pivots,
                    "nodes": nodes,
                    "bound": bound,
                    "objective": objective,
                }),
            );
        }
        Event::Candidate { origin } => hooks.phase("native_candidate", json!({"origin": origin})),
        Event::Incumbent { origin, point, .. } => {
            if origin == "supplied_start" {
                // The top-level hook has already postsolved the incumbent to the
                // original model. Attribute acceptance only to our submitted vector.
                if supplied.as_deref() == Some(point) {
                    hooks.observed_start(true);
                }
            } else {
                hooks.point(origin, point);
            }
        }
    })));
    TraceGuard
}

pub(crate) fn solve(
    model: &Model,
    start: Option<&[f64]>,
    seed: u64,
    deadline_ns: u64,
    stop: &'static AtomicBool,
    hooks: Rc<dyn Hooks>,
) -> Result<SolveResult, String> {
    let remaining = || deadline_ns.saturating_sub(monotonic_ns());
    let check = || {
        if stop.load(Ordering::Relaxed) {
            Err("cancelled".into())
        } else if remaining() == 0 {
            Err("deadline".into())
        } else {
            Ok(())
        }
    };
    let result = guarded(AssertUnwindSafe(|| -> Result<SolveResult, String> {
        let lp = as_highs(model, &check)?;
        let mut highs = Highs::new();
        // The pinned serial MIP implementation requires shifting off and zero
        // gap limits. Use this same supported configuration for every arm.
        for (name, value) in [
            ("output_flag", false),
            ("rust_serial_mip", true),
            ("mip_heuristic_run_shifting", false),
        ] {
            status_ok(highs.set_option_value_bool(name, value), name)?;
        }
        for name in ["mip_rel_gap", "mip_abs_gap"] {
            status_ok(highs.set_option_value_double(name, 0.0), name)?;
        }
        status_ok(
            highs.set_option_value_string("mip_lp_solver", "simplex"),
            "mip_lp_solver",
        )?;
        status_ok(highs.set_option_value_int("threads", 1), "threads")?;
        let random_seed = (seed % (i32::MAX as u64 + 1)) as HighsInt;
        status_ok(
            highs.set_option_value_int("random_seed", random_seed),
            "random_seed",
        )?;
        check()?;
        status_ok(highs.pass_model_lp(lp), "original model import")?;
        hooks.phase(
            "native_model_ready",
            json!({
                "rows": highs.get_lp().num_row_,
                "columns": highs.get_lp().num_col_,
                "nonzeros": highs.get_lp().a_matrix_.num_nz(),
                "threads": 1,
                "rust_serial_mip": true,
                "mip_lp_solver": "simplex",
                "mip_heuristic_run_shifting": false,
                "mip_rel_gap": 0.0,
                "mip_abs_gap": 0.0,
                "random_seed": random_seed,
            }),
        );
        let mut supplied = None;
        if let Some(point) = start {
            check()?;
            let status = submit(&mut highs, point, &hooks)?;
            if status == HighsStatus::Ok {
                supplied = Some(point.to_vec());
            }
        }
        status_ok(
            highs.set_callback(Some(Rc::new(move |_, _, _, input| {
                input.user_interrupt = stop.load(Ordering::Relaxed);
            }))),
            "install interrupt callback",
        )?;
        for callback in [
            K_CALLBACK_SIMPLEX_INTERRUPT,
            K_CALLBACK_IPM_INTERRUPT,
            K_CALLBACK_MIP_INTERRUPT,
        ] {
            status_ok(highs.start_callback(callback), "start interrupt callback")?;
        }
        let _trace = install_trace(hooks.clone(), supplied);
        check()?;
        hooks.phase("native_solve_enter", json!({"remaining_ns": remaining()}));
        check()?;
        status_ok(
            highs.set_option_value_double("time_limit", remaining() as f64 / 1e9),
            "time_limit",
        )?;
        let solve_started = monotonic_ns();
        let call = highs.run();
        let status = highs.get_model_status();
        let info = highs.get_info();
        hooks.phase(
            "native_solve_exit",
            json!({
                "call_status": format!("{call:?}"),
                "model_status": format!("{status:?}"),
                "duration_ns": monotonic_ns().saturating_sub(solve_started),
                "pivots": info.simplex_iteration_count,
                "nodes": info.mip_node_count,
                "bound": info.mip_dual_bound,
            }),
        );
        if call == HighsStatus::Error {
            return Err(format!("HiGHS solve: {status:?}"));
        }
        let solution = highs.get_solution();
        Ok(SolveResult {
            status: format!("{status:?}"),
            point: solution.value_valid.then(|| solution.col_value.clone()),
            bound: (highs.get_lp().is_mip() && info.mip_dual_bound.is_finite())
                .then_some(info.mip_dual_bound),
            nodes: u64::try_from(info.mip_node_count).ok(),
        })
    }));
    match result {
        Ok(result) => result,
        Err(error) => Err(format!("HiGHS outside supported domain: {error}")),
    }
}

fn submit(highs: &mut Highs, point: &[f64], hooks: &Rc<dyn Hooks>) -> Result<HighsStatus, String> {
    // The common driver has already verified the full point against the original model.
    if point.len() != highs.get_lp().num_col_ as usize || point.is_empty() {
        hooks.phase(
            "native_start_declined",
            json!({"reason": "start requires a nonempty full vector"}),
        );
        return Ok(HighsStatus::Error);
    }
    let solution = HighsSolution {
        col_value: point.to_vec(),
        ..HighsSolution::default()
    };
    hooks.phase("start_submitted", json!({"backend": "highs"}));
    let status = highs.set_solution(&solution);
    hooks.phase("start_api_status", json!({"status": format!("{status:?}")}));
    if status != HighsStatus::Ok {
        status_ok(highs.clear_solver(), "clear rejected start")?;
        hooks.observed_start(false);
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;
    use structure_primal::Row;

    fn mixed_model() -> Model {
        Model {
            kinds: vec![Kind::Integer, Kind::Binary, Kind::Continuous],
            lower: vec![-4.0, 0.0, f64::NEG_INFINITY],
            upper: vec![8.0, 1.0, 5.0],
            costs: vec![2.0, 3.0, 1.0],
            rows: vec![
                Row {
                    lo: f64::NEG_INFINITY,
                    hi: 5.0,
                    terms: vec![(2, 1.0), (0, 1.0), (0, 3.0), (2, -1.0), (1, 2.0)],
                },
                Row {
                    lo: 0.0,
                    hi: f64::INFINITY,
                    terms: Vec::new(),
                },
            ],
            maximize: true,
            offset: -3.0,
        }
    }

    #[test]
    fn maps_original_order_sense_bounds_and_exact_duplicate_coefficients() {
        let lp = as_highs(&mixed_model(), &|| Ok(())).unwrap();
        assert_eq!(lp.num_col_, 3);
        assert_eq!(lp.num_row_, 2);
        assert_eq!(lp.col_cost_, [2.0, 3.0, 1.0]);
        assert_eq!(lp.col_lower_, [-4.0, 0.0, f64::NEG_INFINITY]);
        assert_eq!(lp.col_upper_, [8.0, 1.0, 5.0]);
        assert_eq!(lp.row_lower_, [f64::NEG_INFINITY, 0.0]);
        assert_eq!(lp.row_upper_, [5.0, f64::INFINITY]);
        assert_eq!(lp.sense_, ObjSense::Maximize);
        assert_eq!(lp.offset_, -3.0);
        assert_eq!(
            lp.integrality_,
            [
                HighsVarType::Integer,
                HighsVarType::Integer,
                HighsVarType::Continuous
            ]
        );
        assert_eq!(lp.a_matrix_.start_, [0, 2, 2]);
        assert_eq!(lp.a_matrix_.index_, [0, 1]);
        assert_eq!(lp.a_matrix_.value_, [4.0, 2.0]);
    }

    #[test]
    fn rejects_conversion_after_stop_and_refuses_inexact_coalescing() {
        assert_eq!(
            as_highs(&mixed_model(), &|| Err("cancelled".into())).unwrap_err(),
            "cancelled"
        );
        let mut model = mixed_model();
        model.rows[0].terms = vec![(1, 0.1), (1, 0.2)];
        assert!(as_highs(&model, &|| Ok(()))
            .unwrap_err()
            .contains("exactly"));
    }
}
