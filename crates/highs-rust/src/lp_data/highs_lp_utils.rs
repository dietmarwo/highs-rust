//! Port of `highs/lp_data/HighsLpUtils.{h,cpp}`: assessment, scaling,
//! changes and queries of an LP, reports, solution and basis files, and
//! the transformations the `Highs` class applies before solving.
//!
//! Names arrive as `Option<&[Vec<u8>]>` where the original passes
//! `names.data()`; an empty vector is `None` (H34).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_int_to_be, highs_int_to_plural, highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::{highs_status_to_string, interpret_call_status, HighsStatus};
use crate::lp_data::hstruct::HighsUserScaleData;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::{hf, highs_is_infinity, limits, HighsIndexCollection};

pub(crate) fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

#[allow(dead_code)]
pub(crate) fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

/// `names.data()` of a name vector: null when empty.
pub fn names_of(v: &[Vec<u8>]) -> Option<&[Vec<u8>]> {
    if v.is_empty() {
        None
    } else {
        Some(v)
    }
}

/// `names.data()` of an LP's name vector as `assessLp` passes it: `None`
/// for a vector that never held storage; an empty slice for an empty
/// vector that kept its buffer (non-null in the original, H34: a name read
/// through it is past the end, noted by the reader).
fn names_data(v: &Vec<Vec<u8>>) -> Option<&[Vec<u8>]> {
    if v.is_empty() && v.capacity() > 0 {
        Some(&[])
    } else {
        names_of(v)
    }
}

/// An interval collection over `0..dimension`.
fn full_interval(dimension: HighsInt) -> HighsIndexCollection {
    HighsIndexCollection {
        dimension_: dimension,
        is_interval_: true,
        from_: 0,
        to_: dimension - 1,
        ..Default::default()
    }
}

/// `assessLp(lp, options)`: dimensions, costs, bounds and matrix. The
/// original's final `assert(lp.a_matrix_.trimDimensions(...) == kOk)` is
/// compiled out of the release build, so the matrix is not trimmed there
/// (H33).
pub fn assess_lp(lp: &mut HighsLp, options: &HighsOptions) -> HighsStatus {
    let log_options = &options.log_options;
    if !lp.legal_dimensions(b"assessLp", log_options) {
        return HighsStatus::Error;
    }
    let mut return_status = lp.trim_dimensions(log_options);
    if lp.num_col_ != 0 {
        let ic = full_interval(lp.num_col_);
        let mut has_infinite_cost = lp.has_infinite_cost_;
        let call_status = assess_costs(options, 0, &ic, &mut lp.col_cost_, &mut has_infinite_cost, options.infinite_cost);
        lp.has_infinite_cost_ = has_infinite_cost;
        return_status = interpret_call_status(log_options, call_status, return_status, "assessCosts");
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let integrality = if lp.is_mip() { Some(lp.integrality_.clone()) } else { None };
        let names = lp.col_names_.clone();
        let stale = lp.col_names_.is_empty() && lp.col_names_.capacity() > 0;
        let call_status = assess_bounds(
            options,
            b"Col",
            0,
            &ic,
            &mut lp.col_lower_,
            &mut lp.col_upper_,
            options.infinite_bound,
            integrality.as_deref(),
            if stale { Some(&[]) } else { names_of(&names) },
        );
        return_status = interpret_call_status(log_options, call_status, return_status, "assessBounds");
        if return_status == HighsStatus::Error {
            return return_status;
        }
    }
    if lp.num_row_ != 0 {
        let ic = full_interval(lp.num_row_);
        let names = lp.row_names_.clone();
        let stale = lp.row_names_.is_empty() && lp.row_names_.capacity() > 0;
        let call_status = assess_bounds(
            options,
            b"Row",
            0,
            &ic,
            &mut lp.row_lower_,
            &mut lp.row_upper_,
            options.infinite_bound,
            None,
            if stale { Some(&[]) } else { names_of(&names) },
        );
        return_status = interpret_call_status(log_options, call_status, return_status, "assessBounds");
        if return_status == HighsStatus::Error {
            return return_status;
        }
    }
    if lp.num_col_ == 0 {
        return return_status;
    }
    let (col_stale, row_stale) =
        (names_data(&lp.col_names_).is_some_and(|n| n.is_empty()), names_data(&lp.row_names_).is_some_and(|n| n.is_empty()));
    let col_names = lp.col_names_.clone();
    let row_names = lp.row_names_.clone();
    let call_status = lp.a_matrix_.assess(
        log_options,
        options.small_matrix_value,
        options.large_matrix_value,
        false,
        if col_stale { Some(&[]) } else { names_of(&col_names) },
        if row_stale { Some(&[]) } else { names_of(&row_names) },
    );
    return_status = interpret_call_status(log_options, call_status, return_status, "assessMatrix");
    if return_status == HighsStatus::Error {
        return return_status;
    }
    if return_status != HighsStatus::Ok {
        highs_log_dev(
            log_options,
            HighsLogType::Info,
            "assessLp returns HighsStatus = %s\n",
            &[Arg::S(highs_status_to_string(return_status).as_bytes())],
        );
    }
    return_status
}

/// The position of entry `k` of a collection: (local index, user index).
/// The user index counts the interval from 0 and is `k` otherwise.
fn collection_ix(ic: &HighsIndexCollection, k: HighsInt, usr: &mut HighsInt) -> HighsInt {
    let local = if ic.is_interval_ || ic.is_mask_ { k } else { ic.set_[k as usize] };
    if ic.is_interval_ {
        *usr += 1;
    } else {
        *usr = k;
    }
    local
}

/// `assessCosts(options, ml_col_os, index_collection, cost,
/// has_infinite_cost, infinite_cost)`: costs at or beyond the infinite cost
/// become infinite.
pub fn assess_costs(
    options: &HighsOptions,
    _ml_col_os: HighsInt,
    index_collection: &HighsIndexCollection,
    cost: &mut [f64],
    has_infinite_cost: &mut bool,
    infinite_cost: f64,
) -> HighsStatus {
    let (from_k, to_k) = limits(index_collection);
    if from_k > to_k {
        return HighsStatus::Ok;
    }
    let mut usr_col: HighsInt = -1;
    let mut num_infinite_cost: HighsInt = 0;
    for k in from_k..to_k + 1 {
        let local_col = collection_ix(index_collection, k, &mut usr_col);
        if index_collection.is_mask_ && index_collection.mask_[local_col as usize] == 0 {
            continue;
        }
        let u = usr_col as usize;
        if cost[u] >= infinite_cost {
            num_infinite_cost += 1;
            cost[u] = K_HIGHS_INF;
        } else if cost[u] <= -infinite_cost {
            num_infinite_cost += 1;
            cost[u] = -K_HIGHS_INF;
        }
    }
    if num_infinite_cost > 0 {
        *has_infinite_cost = true;
        highs_log_user(
            &options.log_options,
            HighsLogType::Info,
            &hf("%{H} |cost| value%s greater than or equal to %12g %s treated as Infinity\n"),
            &[
                hi(num_infinite_cost),
                Arg::S(highs_int_to_plural(num_infinite_cost, false).as_bytes()),
                Arg::F(infinite_cost),
                Arg::S(highs_int_to_be(num_infinite_cost).as_bytes()),
            ],
        );
    }
    HighsStatus::Ok
}

/// `assessBounds(options, type, ml_ix_os, index_collection, lower, upper,
/// infinite_bound, integrality, names)`: bounds at or beyond the infinite
/// bound become infinite; inconsistent bounds are reported (not for
/// semi-variables), infinite-side bounds are errors.
#[allow(clippy::too_many_arguments)]
pub fn assess_bounds(
    options: &HighsOptions,
    type_: &[u8],
    ml_ix_os: HighsInt,
    index_collection: &HighsIndexCollection,
    lower: &mut [f64],
    upper: &mut [f64],
    infinite_bound: f64,
    integrality: Option<&[HighsVarType]>,
    names: Option<&[Vec<u8>]>,
) -> HighsStatus {
    let (from_k, to_k) = limits(index_collection);
    if from_k > to_k {
        return HighsStatus::Ok;
    }
    let mut error_found = false;
    let possible_name = |ix: HighsInt| -> Vec<u8> {
        let mut name = Vec::new();
        if let Some(n) = names {
            name.extend_from_slice(b" (");
            name.extend_from_slice(type_);
            name.push(b' ');
            match n.get(ix as usize) {
                Some(s) => name.extend_from_slice(s),
                None => crate::cxx::ub::note("H34: assessBounds reads a name past the end of the names"),
            }
            name.push(b')');
        }
        name
    };
    let mut num_infinite_lower_bound: HighsInt = 0;
    let mut num_infinite_upper_bound: HighsInt = 0;
    let mut usr_ix: HighsInt = -1;
    let lo = &options.log_options;
    for k in from_k..to_k + 1 {
        let local_ix = collection_ix(index_collection, k, &mut usr_ix);
        let ml_ix = ml_ix_os + local_ix;
        if index_collection.is_mask_ && index_collection.mask_[local_ix as usize] == 0 {
            continue;
        }
        let u = usr_ix as usize;
        if !highs_is_infinity(-lower[u]) && lower[u] <= -infinite_bound {
            lower[u] = -K_HIGHS_INF;
            num_infinite_lower_bound += 1;
        }
        if !highs_is_infinity(upper[u]) && upper[u] >= infinite_bound {
            upper[u] = K_HIGHS_INF;
            num_infinite_upper_bound += 1;
        }
        let mut legal_lower_upper_bound = lower[u] <= upper[u];
        if let Some(t) = integrality {
            if t[u] == HighsVarType::SemiContinuous || t[u] == HighsVarType::SemiInteger {
                legal_lower_upper_bound = true;
            }
        }
        if !legal_lower_upper_bound {
            highs_log_user(
                lo,
                HighsLogType::Info,
                &hf("%3s  %12{H}%s has inconsistent bounds [%12g, %12g]\n"),
                &[Arg::S(type_), hi(ml_ix), Arg::S(&possible_name(ml_ix)), Arg::F(lower[u]), Arg::F(upper[u])],
            );
        }
        if !(lower[u] < infinite_bound) {
            highs_log_user(
                lo,
                HighsLogType::Error,
                &hf("%3s  %12{H}%s  has lower bound of %12g >= %12g\n"),
                &[Arg::S(type_), hi(ml_ix), Arg::S(&possible_name(ml_ix)), Arg::F(lower[u]), Arg::F(infinite_bound)],
            );
            error_found = true;
        }
        if !(upper[u] > -infinite_bound) {
            highs_log_user(
                lo,
                HighsLogType::Error,
                &hf("%3s  %12{H}%s  has upper bound of %12g <= %12g\n"),
                &[Arg::S(type_), hi(ml_ix), Arg::S(&possible_name(ml_ix)), Arg::F(upper[u]), Arg::F(-infinite_bound)],
            );
            error_found = true;
        }
    }
    if num_infinite_lower_bound != 0 {
        highs_log_user(
            lo,
            HighsLogType::Info,
            &hf("%3ss:%12{H} lower bound%s    less than or equal to %12g are treated as -Infinity\n"),
            &[
                Arg::S(type_),
                hi(num_infinite_lower_bound),
                Arg::S(highs_int_to_plural(num_infinite_lower_bound, false).as_bytes()),
                Arg::F(-infinite_bound),
            ],
        );
    }
    if num_infinite_upper_bound != 0 {
        highs_log_user(
            lo,
            HighsLogType::Info,
            &hf("%3ss:%12{H} upper bound%s greater than or equal to %12g are treated as +Infinity\n"),
            &[
                Arg::S(type_),
                hi(num_infinite_upper_bound),
                Arg::S(highs_int_to_plural(num_infinite_upper_bound, false).as_bytes()),
                Arg::F(infinite_bound),
            ],
        );
    }
    if error_found {
        HighsStatus::Error
    } else {
        HighsStatus::Ok
    }
}

/// `assessSemiVariables(lp, options, made_semi_variable_mods)`: records and
/// applies the changes that make semi-variables solvable (inconsistent ones
/// fixed at zero, zero lower bounds made ordinary, large upper bounds
/// tightened), unless some bounds are illegal.
pub fn assess_semi_variables(lp: &mut HighsLp, options: &HighsOptions, made_semi_variable_mods: &mut bool) -> HighsStatus {
    *made_semi_variable_mods = false;
    let mut return_status = HighsStatus::Ok;
    if lp.integrality_.is_empty() {
        return return_status;
    }
    let mut num_illegal_lower: HighsInt = 0;
    let mut num_illegal_upper: HighsInt = 0;
    let mut num_tightened_upper: HighsInt = 0;
    let mut num_inconsistent_semi: HighsInt = 0;
    let mut num_non_semi: HighsInt = 0;
    let mut num_non_continuous_variables: HighsInt = 0;
    const K_LOWER_BOUND_MU: f64 = 10.0;
    for i_col in 0..lp.num_col_ {
        let c = i_col as usize;
        let t = lp.integrality_[c];
        if t == HighsVarType::SemiContinuous || t == HighsVarType::SemiInteger {
            if lp.col_lower_[c] > lp.col_upper_[c] {
                num_inconsistent_semi += 1;
                let m = &mut lp.mods_;
                m.save_inconsistent_semi_variable_index.push(i_col);
                m.save_inconsistent_semi_variable_lower_bound_value.push(lp.col_lower_[c]);
                m.save_inconsistent_semi_variable_upper_bound_value.push(lp.col_upper_[c]);
                m.save_inconsistent_semi_variable_type.push(t);
                continue;
            }
            if lp.col_lower_[c] == 0.0 {
                num_non_semi += 1;
                lp.mods_.save_non_semi_variable_index.push(i_col);
                if t == HighsVarType::SemiInteger {
                    num_non_continuous_variables += 1;
                }
                continue;
            }
            if lp.col_lower_[c] < 0.0 {
                num_illegal_lower += 1;
            } else if lp.col_upper_[c] > K_MAX_SEMI_VARIABLE_UPPER {
                if K_LOWER_BOUND_MU * lp.col_lower_[c] > K_MAX_SEMI_VARIABLE_UPPER {
                    num_illegal_upper += 1;
                } else {
                    lp.mods_.save_tightened_semi_variable_upper_bound_index.push(i_col);
                    lp.mods_.save_tightened_semi_variable_upper_bound_value.push(K_MAX_SEMI_VARIABLE_UPPER);
                    num_tightened_upper += 1;
                }
            }
            num_non_continuous_variables += 1;
        } else if t == HighsVarType::Integer {
            num_non_continuous_variables += 1;
        }
    }
    let lo = &options.log_options;
    if num_inconsistent_semi != 0 {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            &hf("%{H} semi-continuous/integer variable(s) have inconsistent bounds so are fixed at zero\n"),
            &[hi(num_inconsistent_semi)],
        );
        return_status = HighsStatus::Warning;
    }
    if num_non_semi != 0 {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            &hf("%{H} semi-continuous/integer variable(s) have zero lower bound so are continuous/integer\n"),
            &[hi(num_non_semi)],
        );
        return_status = HighsStatus::Warning;
    }
    if num_non_continuous_variables == 0 {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            "No semi-integer/integer variables in model with non-empty integrality\n",
            &[],
        );
        return_status = HighsStatus::Warning;
    }
    let has_illegal_bounds = num_illegal_lower != 0 || num_illegal_upper != 0;
    if num_tightened_upper != 0 {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            &hf("%{H} semi-continuous/integer variable(s) have upper bounds exceeding %g that can be tightened to %g > %g*lower)\n"),
            &[hi(num_tightened_upper), Arg::F(K_MAX_SEMI_VARIABLE_UPPER), Arg::F(K_MAX_SEMI_VARIABLE_UPPER), Arg::F(K_LOWER_BOUND_MU)],
        );
        return_status = HighsStatus::Warning;
        if has_illegal_bounds {
            lp.mods_.save_tightened_semi_variable_upper_bound_index.clear();
            lp.mods_.save_tightened_semi_variable_upper_bound_value.clear();
            num_tightened_upper = 0;
        } else {
            for k in 0..num_tightened_upper as usize {
                let use_upper_bound = lp.mods_.save_tightened_semi_variable_upper_bound_value[k];
                let c = lp.mods_.save_tightened_semi_variable_upper_bound_index[k] as usize;
                lp.mods_.save_tightened_semi_variable_upper_bound_value[k] = lp.col_upper_[c];
                lp.col_upper_[c] = use_upper_bound;
            }
        }
    }
    if num_inconsistent_semi != 0 {
        if has_illegal_bounds {
            let m = &mut lp.mods_;
            m.save_inconsistent_semi_variable_index.clear();
            m.save_inconsistent_semi_variable_lower_bound_value.clear();
            m.save_inconsistent_semi_variable_upper_bound_value.clear();
            m.save_inconsistent_semi_variable_type.clear();
            num_inconsistent_semi = 0;
        } else {
            for k in 0..num_inconsistent_semi as usize {
                let c = lp.mods_.save_inconsistent_semi_variable_index[k] as usize;
                lp.col_lower_[c] = 0.0;
                lp.col_upper_[c] = 0.0;
                lp.integrality_[c] = HighsVarType::Continuous;
            }
        }
    }
    if num_non_semi != 0 {
        if has_illegal_bounds {
            lp.mods_.save_non_semi_variable_index.clear();
        } else {
            for k in 0..num_non_semi as usize {
                let c = lp.mods_.save_non_semi_variable_index[k] as usize;
                lp.integrality_[c] = if lp.integrality_[c] == HighsVarType::SemiContinuous {
                    HighsVarType::Continuous
                } else {
                    HighsVarType::Integer
                };
            }
        }
    }
    if num_illegal_lower != 0 {
        highs_log_user(
            lo,
            HighsLogType::Error,
            &hf("%{H} semi-continuous/integer variable(s) have negative lower bounds\n"),
            &[hi(num_illegal_lower)],
        );
        return_status = HighsStatus::Error;
    }
    if num_illegal_upper != 0 {
        highs_log_user(
            lo,
            HighsLogType::Error,
            &hf("%{H} semi-continuous/integer variables have upper bounds exceeding %g that cannot be modified due to large lower bounds\n"),
            &[hi(num_illegal_upper), Arg::F(K_MAX_SEMI_VARIABLE_UPPER)],
        );
        return_status = HighsStatus::Error;
    }
    *made_semi_variable_mods = num_non_semi > 0 || num_inconsistent_semi > 0 || num_tightened_upper > 0;
    return_status
}

/// `relaxSemiVariables(lp, made_semi_variable_mods)`: semi-variables get
/// lower bound 0, the old bounds recorded.
pub fn relax_semi_variables(lp: &mut HighsLp, made_semi_variable_mods: &mut bool) {
    *made_semi_variable_mods = false;
    if lp.integrality_.is_empty() {
        return;
    }
    for i_col in 0..lp.num_col_ {
        let c = i_col as usize;
        let t = lp.integrality_[c];
        if t == HighsVarType::SemiContinuous || t == HighsVarType::SemiInteger {
            lp.mods_.save_relaxed_semi_variable_lower_bound_index.push(i_col);
            lp.mods_.save_relaxed_semi_variable_lower_bound_value.push(lp.col_lower_[c]);
            lp.col_lower_[c] = 0.0;
        }
    }
    *made_semi_variable_mods = !lp.mods_.save_relaxed_semi_variable_lower_bound_index.is_empty();
}

/// `activeModifiedUpperBounds(options, lp, col_value)`: whether a
/// tightened semi-variable upper bound is active.
pub fn active_modified_upper_bounds(options: &HighsOptions, lp: &HighsLp, col_value: &[f64]) -> bool {
    let index = &lp.mods_.save_tightened_semi_variable_upper_bound_index;
    let num_tightened_upper = index.len() as HighsInt;
    let mut num_active_modified_upper: HighsInt = 0;
    let mut min_semi_variable_margin = K_HIGHS_INF;
    for &i in index {
        let value = col_value[i as usize];
        let upper = lp.col_upper_[i as usize];
        let semi_variable_margin = upper - value;
        if value > upper - options.primal_feasibility_tolerance {
            min_semi_variable_margin = 0.0;
            num_active_modified_upper += 1;
        } else {
            min_semi_variable_margin = crate::cxx::min(semi_variable_margin, min_semi_variable_margin);
        }
    }
    if num_active_modified_upper != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Error,
            &hf("%{H} semi-variables are active at modified upper bounds\n"),
            &[hi(num_active_modified_upper)],
        );
    } else if num_tightened_upper != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Warning,
            "No semi-variables are active at modified upper bounds: a large minimum margin (%g) suggests optimality, but there is no guarantee\n",
            &[Arg::F(min_semi_variable_margin)],
        );
    }
    num_active_modified_upper != 0
}

/// `cleanBounds(options, lp)`: bounds crossed by at most the primal
/// feasibility tolerance are set to their midpoint; more is an error.
pub fn clean_bounds(options: &HighsOptions, lp: &mut HighsLp) -> HighsStatus {
    let mut max_residual = 0.0;
    let mut num_change: HighsInt = 0;
    let tol = options.primal_feasibility_tolerance;
    let lo = &options.log_options;
    for i_col in 0..lp.num_col_ {
        let c = i_col as usize;
        let residual = lp.col_lower_[c] - lp.col_upper_[c];
        if residual > tol {
            highs_log_user(
                lo,
                HighsLogType::Error,
                &hf("Column %{H} has inconsistent bounds [%g, %g] (residual = %g) after presolve\n"),
                &[hi(i_col), Arg::F(lp.col_lower_[c]), Arg::F(lp.col_upper_[c]), Arg::F(residual)],
            );
            return HighsStatus::Error;
        } else if residual > 0.0 {
            num_change += 1;
            max_residual = crate::cxx::max(residual, max_residual);
            let mid = 0.5 * (lp.col_lower_[c] + lp.col_upper_[c]);
            lp.col_lower_[c] = mid;
            lp.col_upper_[c] = mid;
        }
    }
    for i_row in 0..lp.num_row_ {
        let r = i_row as usize;
        let residual = lp.row_lower_[r] - lp.row_upper_[r];
        if residual > tol {
            highs_log_user(
                lo,
                HighsLogType::Error,
                &hf("Row %{H} has inconsistent bounds [%g, %g] (residual = %g) after presolve\n"),
                &[hi(i_row), Arg::F(lp.row_lower_[r]), Arg::F(lp.row_upper_[r]), Arg::F(residual)],
            );
            return HighsStatus::Error;
        } else if residual > 0.0 {
            num_change += 1;
            max_residual = crate::cxx::max(residual, max_residual);
            let mid = 0.5 * (lp.row_lower_[r] + lp.row_upper_[r]);
            lp.row_lower_[r] = mid;
            lp.row_upper_[r] = mid;
        }
    }
    if num_change != 0 {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            &hf("Resolved %{H} inconsistent bounds (maximum residual = %9.4g) after presolve\n"),
            &[hi(num_change), Arg::F(max_residual)],
        );
        return HighsStatus::Warning;
    }
    HighsStatus::Ok
}

/// `userScaleLp(lp, data, log_options)`: counts first, then applies unless
/// the counts are an error.
pub fn user_scale_lp_checked(lp: &mut HighsLp, data: &mut HighsUserScaleData, log_options: &HighsLogOptions) -> HighsStatus {
    user_scale_lp(lp, data, false);
    let return_status = user_scale_status(log_options, data);
    if return_status == HighsStatus::Error {
        return HighsStatus::Error;
    }
    user_scale_lp(lp, data, true);
    return_status
}

/// `userScaleLp(lp, data, apply)`.
pub fn user_scale_lp(lp: &mut HighsLp, data: &mut HighsUserScaleData, apply: bool) {
    user_scale_costs(&lp.integrality_, &mut lp.offset_, &mut lp.col_cost_, data, apply);
    user_scale_col_bounds(&lp.integrality_, &mut lp.col_lower_, &mut lp.col_upper_, data, apply);
    user_scale_matrix(&lp.integrality_, &mut lp.a_matrix_, data, apply);
    user_scale_row_bounds(&mut lp.row_lower_, &mut lp.row_upper_, data, apply);
}

/// `userScaleCosts(integrality, offset, cost, data, apply)`: costs of
/// integer columns also take the bound scale.
pub fn user_scale_costs(
    integrality: &[HighsVarType],
    offset: &mut f64,
    cost: &mut [f64],
    data: &mut HighsUserScaleData,
    apply: bool,
) {
    data.num_infinite_costs = 0;
    let user_bound_scale = data.user_bound_scale;
    let user_objective_scale = data.user_objective_scale;
    if user_bound_scale == 0 && user_objective_scale == 0 {
        return;
    }
    let num_col = cost.len();
    if num_col == 0 {
        return;
    }
    let has_integrality = !integrality.is_empty();
    let bound_scale_value = crate::cxx::libm::pow(2.0, user_bound_scale as f64);
    let objective_scale_value = crate::cxx::libm::pow(2.0, user_objective_scale as f64);
    for i_col in 0..num_col {
        let mut value = cost[i_col];
        if has_integrality && integrality[i_col] != HighsVarType::Continuous {
            value *= bound_scale_value;
        }
        value *= objective_scale_value;
        if value.abs() > data.infinite_cost {
            data.num_infinite_costs += 1;
        }
        if apply {
            cost[i_col] = value;
        }
    }
    if apply {
        *offset *= bound_scale_value * objective_scale_value;
    }
}

/// `userScaleColBounds(integrality, lower, upper, data, apply)`: finite
/// bounds of continuous columns.
pub fn user_scale_col_bounds(
    integrality: &[HighsVarType],
    lower: &mut [f64],
    upper: &mut [f64],
    data: &mut HighsUserScaleData,
    apply: bool,
) {
    data.num_infinite_col_bounds = 0;
    let user_bound_scale = data.user_bound_scale;
    if user_bound_scale == 0 {
        return;
    }
    let num_col = lower.len();
    if num_col == 0 {
        return;
    }
    let has_integrality = !integrality.is_empty();
    let bound_scale_value = crate::cxx::libm::pow(2.0, user_bound_scale as f64);
    for i_col in 0..num_col {
        if !has_integrality || integrality[i_col] == HighsVarType::Continuous {
            if lower[i_col] > -K_HIGHS_INF {
                let value = lower[i_col] * bound_scale_value;
                if value.abs() > data.infinite_bound {
                    data.num_infinite_col_bounds += 1;
                }
                if apply {
                    lower[i_col] = value;
                }
            }
            if upper[i_col] < K_HIGHS_INF {
                let value = upper[i_col] * bound_scale_value;
                if value.abs() > data.infinite_bound {
                    data.num_infinite_col_bounds += 1;
                }
                if apply {
                    upper[i_col] = value;
                }
            }
        }
    }
}

/// `userScaleRowBounds(lower, upper, data, apply)`.
pub fn user_scale_row_bounds(lower: &mut [f64], upper: &mut [f64], data: &mut HighsUserScaleData, apply: bool) {
    data.num_infinite_row_bounds = 0;
    let user_bound_scale = data.user_bound_scale;
    if user_bound_scale == 0 {
        return;
    }
    let num_row = lower.len();
    if num_row == 0 {
        return;
    }
    let bound_scale_value = crate::cxx::libm::pow(2.0, user_bound_scale as f64);
    for i_row in 0..num_row {
        if lower[i_row] > -K_HIGHS_INF {
            let value = lower[i_row] * bound_scale_value;
            if value.abs() > data.infinite_bound {
                data.num_infinite_row_bounds += 1;
            }
            if apply {
                lower[i_row] = value;
            }
        }
        if upper[i_row] < K_HIGHS_INF {
            let value = upper[i_row] * bound_scale_value;
            if value.abs() > data.infinite_bound {
                data.num_infinite_row_bounds += 1;
            }
            if apply {
                upper[i_row] = value;
            }
        }
    }
}

/// `userScaleMatrix(integrality, matrix, data, apply)`: the entries of
/// integer columns take the bound scale.
pub fn user_scale_matrix(
    integrality: &[HighsVarType],
    matrix: &mut HighsSparseMatrix,
    data: &mut HighsUserScaleData,
    apply: bool,
) {
    data.num_small_matrix_values = 0;
    data.num_large_matrix_values = 0;
    let user_bound_scale = data.user_bound_scale;
    if user_bound_scale == 0 || integrality.is_empty() {
        return;
    }
    let num_col = matrix.num_col_;
    if num_col <= 0 {
        return;
    }
    let num_row = matrix.num_row_;
    if num_row <= 0 {
        return;
    }
    let bound_scale_value = crate::cxx::libm::pow(2.0, user_bound_scale as f64);
    let visit = |value: &mut f64, data: &mut HighsUserScaleData| {
        let v = *value * bound_scale_value;
        let abs_value = v.abs();
        if abs_value <= data.small_matrix_value {
            data.num_small_matrix_values += 1;
        } else if abs_value >= data.large_matrix_value {
            data.num_large_matrix_values += 1;
        }
        if apply {
            *value = v;
        }
    };
    if matrix.is_colwise() {
        for i_col in 0..num_col as usize {
            if integrality[i_col] == HighsVarType::Continuous {
                continue;
            }
            for i_el in matrix.start_[i_col]..matrix.start_[i_col + 1] {
                visit(&mut matrix.value_[i_el as usize], data);
            }
        }
    } else {
        for i_row in 0..num_row as usize {
            for i_el in matrix.start_[i_row]..matrix.start_[i_row + 1] {
                let i_col = matrix.index_[i_el as usize] as usize;
                if integrality[i_col] == HighsVarType::Continuous {
                    continue;
                }
                visit(&mut matrix.value_[i_el as usize], data);
            }
        }
    }
}

/// `userScaleStatus(log_options, data)`.
pub fn user_scale_status(log_options: &HighsLogOptions, data: &HighsUserScaleData) -> HighsStatus {
    let mut return_status = HighsStatus::Ok;
    let mut message = Vec::new();
    if data.scale_warning(&mut message) {
        highs_log_user(log_options, HighsLogType::Warning, "%s\n", &[Arg::S(&message)]);
        return_status = HighsStatus::Warning;
    }
    if data.scale_error(&mut message) {
        highs_log_user(log_options, HighsLogType::Error, "%s\n", &[Arg::S(&message)]);
        return_status = HighsStatus::Error;
    }
    return_status
}

/// `highsVarTypeToString(type)`.
pub fn highs_var_type_to_string(type_: HighsVarType) -> &'static str {
    match type_ {
        HighsVarType::Continuous => "continuous",
        HighsVarType::Integer => "integer",
        HighsVarType::SemiContinuous => "semi continuous",
        HighsVarType::SemiInteger => "semi integer",
        HighsVarType::ImplicitInteger => "implicit integer",
    }
}

/// `highsVarTypeToString(HighsInt type)`.
pub fn highs_var_type_int_to_string(type_: HighsInt) -> &'static str {
    if !(0..=4).contains(&type_) {
        return "unknown";
    }
    highs_var_type_to_string(HighsVarType::from_u8(type_ as u8))
}

/// `initialiseUserScaleData(options, user_scale_data)`.
pub fn initialise_user_scale_data(options: &HighsOptions, data: &mut HighsUserScaleData) {
    data.initialise(
        options.user_objective_scale,
        options.user_bound_scale,
        options.infinite_cost,
        options.infinite_bound,
        options.small_matrix_value,
        options.large_matrix_value,
    );
}

impl HighsUserScaleData {
    /// `initialise(...)`.
    pub fn initialise(
        &mut self,
        user_objective_scale: HighsInt,
        user_bound_scale: HighsInt,
        infinite_cost: f64,
        infinite_bound: f64,
        small_matrix_value: f64,
        large_matrix_value: f64,
    ) {
        self.user_objective_scale = user_objective_scale;
        self.user_bound_scale = user_bound_scale;
        self.infinite_cost = infinite_cost;
        self.infinite_bound = infinite_bound;
        self.small_matrix_value = small_matrix_value;
        self.large_matrix_value = large_matrix_value;
        self.num_infinite_costs = 0;
        self.num_infinite_hessian_values = 0;
        self.num_infinite_col_bounds = 0;
        self.num_infinite_row_bounds = 0;
        self.num_small_matrix_values = 0;
        self.num_large_matrix_values = 0;
        self.suggested_user_objective_scale = 0;
        self.suggested_user_bound_scale = 0;
        self.applied = false;
    }

    /// `scaleError(message)`: the infinite values and large matrix values
    /// the scaling would create. ("Hessian valuess" is as in the original.)
    pub fn scale_error(&self, message: &mut Vec<u8>) -> bool {
        let s = self;
        if s.num_infinite_costs
            + s.num_infinite_hessian_values
            + s.num_infinite_col_bounds
            + s.num_infinite_row_bounds
            + s.num_large_matrix_values
            == 0
        {
            return false;
        }
        let mut ss = String::from("User scaling of");
        if s.user_objective_scale != 0 {
            ss += &format!(" 2**({}) for costs", s.user_objective_scale);
        }
        if s.user_bound_scale != 0 {
            if s.user_objective_scale != 0 {
                ss += " and";
            }
            ss += &format!(" 2**({}) for bounds", s.user_bound_scale);
        }
        ss += " yields";
        if s.num_infinite_costs != 0 {
            ss += &format!(" {} infinite cost", s.num_infinite_costs);
            if s.num_infinite_costs > 1 {
                ss += "s";
            }
        }
        if s.num_infinite_hessian_values != 0 {
            if s.num_infinite_costs != 0 {
                if s.num_infinite_col_bounds != 0 || s.num_infinite_row_bounds != 0 {
                    ss += ",";
                } else {
                    ss += " and";
                }
            }
            ss += &format!(" {} infinite Hessian values", s.num_infinite_hessian_values);
            if s.num_infinite_hessian_values > 1 {
                ss += "s";
            }
        }
        if s.num_infinite_col_bounds != 0 {
            if s.num_infinite_costs != 0 || s.num_infinite_hessian_values != 0 {
                if s.num_infinite_row_bounds != 0 {
                    ss += ",";
                } else {
                    ss += " and";
                }
            }
            ss += &format!(" {} infinite column bound", s.num_infinite_col_bounds);
            if s.num_infinite_col_bounds > 1 {
                ss += "s";
            }
        }
        if s.num_infinite_row_bounds != 0 {
            if s.num_infinite_costs != 0 || s.num_infinite_hessian_values != 0 || s.num_infinite_col_bounds != 0 {
                ss += " and";
            }
            ss += &format!(" {} infinite row bound", s.num_infinite_row_bounds);
            if s.num_infinite_row_bounds > 1 {
                ss += "s";
            }
        }
        if s.num_large_matrix_values != 0 {
            if s.num_infinite_costs + s.num_infinite_hessian_values + s.num_infinite_col_bounds + s.num_infinite_row_bounds
                > 0
            {
                ss += ", and";
            }
            ss += &format!(" {} large matrix value", s.num_large_matrix_values);
            if s.num_large_matrix_values > 1 {
                ss += "s";
            }
        }
        ss += "\n";
        *message = ss.into_bytes();
        true
    }

    /// `scaleWarning(message)`: the small matrix values the bound scaling
    /// would create.
    pub fn scale_warning(&self, message: &mut Vec<u8>) -> bool {
        if self.num_small_matrix_values == 0 {
            return false;
        }
        let mut ss = format!(
            "User scaling of 2**({}) for bounds yields {} small matrix value",
            self.user_bound_scale, self.num_small_matrix_values
        );
        if self.num_small_matrix_values > 1 {
            ss += "s";
        }
        ss += "\n";
        *message = ss.into_bytes();
        true
    }
}

// ------------------------------------------------------------- scaling --

use crate::cxx::libm;
use crate::cxx::{max, min};
use crate::lp_data::hstruct::{HighsScale, HighsSolution};

/// `considerScaling(options, lp)`: scales the LP if scaling is allowed and
/// not tried yet with this strategy, otherwise reapplies an existing
/// scaling. Returns whether a new scaling was made.
pub fn consider_scaling(options: &HighsOptions, lp: &mut HighsLp) -> bool {
    let mut new_scaling = false;
    let strategy = options.simplex_scale_strategy;
    let allow_scaling = lp.num_col_ > 0 && strategy != K_SIMPLEX_SCALE_STRATEGY_OFF as HighsInt;
    if lp.scale_.has_scaling && !allow_scaling {
        lp.clear_scale();
        return true;
    }
    let scaling_not_tried = lp.scale_.strategy == K_SIMPLEX_SCALE_STRATEGY_OFF as HighsInt;
    let new_scaling_strategy = strategy != lp.scale_.strategy && strategy != K_SIMPLEX_SCALE_STRATEGY_CHOOSE as HighsInt;
    let try_scaling = allow_scaling && (scaling_not_tried || new_scaling_strategy);
    if try_scaling {
        lp.unapply_scale();
        let analyse_lp_data = (K_HIGHS_ANALYSIS_LEVEL_MODEL_DATA as HighsInt & options.highs_analysis_level) != 0;
        if analyse_lp_data {
            analyse_lp(&options.log_options, lp);
        }
        scale_lp(options, lp, false);
        new_scaling = lp.is_scaled_;
        if analyse_lp_data && lp.is_scaled_ {
            analyse_lp(&options.log_options, lp);
        }
    } else if lp.scale_.has_scaling {
        lp.apply_scale();
    }
    new_scaling
}

/// `scaleLp(options, lp, force_scaling)`: no scaling for a matrix with
/// values in [0.2, 5] (unless forced); otherwise equilibration or
/// max-value scaling of the column-wise matrix, then of costs and bounds.
pub fn scale_lp(options: &HighsOptions, lp: &mut HighsLp, force_scaling: bool) {
    lp.clear_scaling();
    let num_col = lp.num_col_;
    let num_row = lp.num_row_;
    let mut use_scale_strategy = options.simplex_scale_strategy;
    if use_scale_strategy == K_SIMPLEX_SCALE_STRATEGY_CHOOSE as HighsInt {
        use_scale_strategy = K_SIMPLEX_SCALE_STRATEGY_FORCED_EQUILIBRATION as HighsInt;
    }
    const NO_SCALING_MIN: f64 = 0.2;
    const NO_SCALING_MAX: f64 = 5.0;
    let mut original_matrix_min_value = K_HIGHS_INF;
    let mut original_matrix_max_value = 0.0;
    lp.a_matrix_.range(&mut original_matrix_min_value, &mut original_matrix_max_value);
    let no_scaling = !force_scaling
        && original_matrix_min_value >= NO_SCALING_MIN
        && original_matrix_max_value <= NO_SCALING_MAX;
    if no_scaling {
        if options.highs_analysis_level != 0 {
            highs_log_dev(
                &options.log_options,
                HighsLogType::Info,
                "Scaling: Matrix has [min, max] values of [%g, %g] within [%g, %g] so no scaling performed\n",
                &[
                    Arg::F(original_matrix_min_value),
                    Arg::F(original_matrix_max_value),
                    Arg::F(NO_SCALING_MIN),
                    Arg::F(NO_SCALING_MAX),
                ],
            );
        }
    } else {
        lp.scale_.col = vec![1.0; num_col as usize];
        lp.scale_.row = vec![1.0; num_row as usize];
        let equilibration_scaling = use_scale_strategy == K_SIMPLEX_SCALE_STRATEGY_EQUILIBRATION as HighsInt
            || use_scale_strategy == K_SIMPLEX_SCALE_STRATEGY_FORCED_EQUILIBRATION as HighsInt;
        let scaled_matrix = if equilibration_scaling {
            equilibration_scale_matrix(options, lp, use_scale_strategy)
        } else {
            max_value_scale_matrix(options, lp, use_scale_strategy)
        };
        if scaled_matrix {
            for i_col in 0..num_col as usize {
                let s = lp.scale_.col[i_col];
                lp.col_lower_[i_col] /= s;
                lp.col_upper_[i_col] /= s;
                lp.col_cost_[i_col] *= s;
            }
            for i_row in 0..num_row as usize {
                let s = lp.scale_.row[i_row];
                lp.row_lower_[i_row] *= s;
                lp.row_upper_[i_row] *= s;
            }
            lp.scale_.has_scaling = true;
            lp.scale_.num_col = num_col;
            lp.scale_.num_row = num_row;
            lp.scale_.cost = 1.0;
            lp.is_scaled_ = true;
        } else {
            lp.clear_scaling();
        }
    }
    lp.scale_.strategy = use_scale_strategy;
}

/// `std::pow(2.0, std::floor(std::log(x) / log2 + 0.5))`: the nearest power
/// of two.
fn power_of_two_near(x: f64, log2: f64) -> f64 {
    libm::pow(2.0, (libm::log(x) / log2 + 0.5).floor())
}

/// `equilibrationScaleMatrix(options, lp, use_scale_strategy)`: six passes
/// of geometric-mean column and row scaling, rounded to powers of two, kept
/// unless (when not forced) the improvement factor is below 1.
pub fn equilibration_scale_matrix(options: &HighsOptions, lp: &mut HighsLp, use_scale_strategy: HighsInt) -> bool {
    let num_col = lp.num_col_ as usize;
    let num_row = lp.num_row_ as usize;
    let a_start = lp.a_matrix_.start_.clone();
    let a_index = lp.a_matrix_.index_.clone();
    let simplex_scale_strategy = use_scale_strategy;
    let mut original_matrix_min_value = K_HIGHS_INF;
    let mut original_matrix_max_value = 0.0;
    for k in 0..a_start[num_col] as usize {
        let value = lp.a_matrix_.value_[k].abs();
        original_matrix_min_value = min(original_matrix_min_value, value);
        original_matrix_max_value = max(original_matrix_max_value, value);
    }
    let mut min_nonzero_cost = K_HIGHS_INF;
    for i in 0..num_col {
        if lp.col_cost_[i] != 0.0 {
            min_nonzero_cost = min(lp.col_cost_[i].abs(), min_nonzero_cost);
        }
    }
    let include_cost_in_scaling = min_nonzero_cost < 0.1;
    const FINITE_INFINITY: f64 = 1e200;
    let max_allow_scale = libm::pow(2.0, options.allowed_matrix_scale_factor as f64);
    let min_allow_scale = 1.0 / max_allow_scale;
    let mut row_min_value = vec![FINITE_INFINITY; num_row];
    let mut row_max_value = vec![1.0 / FINITE_INFINITY; num_row];
    {
        let scale = &mut lp.scale_;
        let a_value = &lp.a_matrix_.value_;
        for _search_count in 0..6 {
            for i_col in 0..num_col {
                let mut col_min_value = FINITE_INFINITY;
                let mut col_max_value = 1.0 / FINITE_INFINITY;
                let abs_col_cost = lp.col_cost_[i_col].abs();
                if include_cost_in_scaling && abs_col_cost != 0.0 {
                    col_min_value = min(col_min_value, abs_col_cost);
                    col_max_value = max(col_max_value, abs_col_cost);
                }
                for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                    let value = a_value[k].abs() * scale.row[a_index[k] as usize];
                    col_min_value = min(col_min_value, value);
                    col_max_value = max(col_max_value, value);
                }
                let col_equilibration = 1.0 / (col_min_value * col_max_value).sqrt();
                scale.col[i_col] = min(max(min_allow_scale, col_equilibration), max_allow_scale);
                for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                    let i_row = a_index[k] as usize;
                    let value = a_value[k].abs() * scale.col[i_col];
                    row_min_value[i_row] = min(row_min_value[i_row], value);
                    row_max_value[i_row] = max(row_max_value[i_row], value);
                }
            }
            for i_row in 0..num_row {
                let row_equilibration = 1.0 / (row_min_value[i_row] * row_max_value[i_row]).sqrt();
                scale.row[i_row] = min(max(min_allow_scale, row_equilibration), max_allow_scale);
            }
            row_min_value = vec![FINITE_INFINITY; num_row];
            row_max_value = vec![1.0 / FINITE_INFINITY; num_row];
        }
    }
    let mut min_col_scale = FINITE_INFINITY;
    let mut max_col_scale = 1.0 / FINITE_INFINITY;
    let mut min_row_scale = FINITE_INFINITY;
    let mut max_row_scale = 1.0 / FINITE_INFINITY;
    let log2 = libm::log(2.0);
    for i_col in 0..num_col {
        let s = power_of_two_near(lp.scale_.col[i_col], log2);
        lp.scale_.col[i_col] = s;
        min_col_scale = min(s, min_col_scale);
        max_col_scale = max(s, max_col_scale);
    }
    for i_row in 0..num_row {
        let s = power_of_two_near(lp.scale_.row[i_row], log2);
        lp.scale_.row[i_row] = s;
        min_row_scale = min(s, min_row_scale);
        max_row_scale = max(s, max_row_scale);
    }
    let mut matrix_min_value = FINITE_INFINITY;
    let mut matrix_max_value = 0.0;
    let mut min_original_col_equilibration = FINITE_INFINITY;
    let mut sum_original_log_col_equilibration = 0.0;
    let mut max_original_col_equilibration = 0.0;
    let mut min_original_row_equilibration = FINITE_INFINITY;
    let mut sum_original_log_row_equilibration = 0.0;
    let mut max_original_row_equilibration = 0.0;
    let mut min_col_equilibration = FINITE_INFINITY;
    let mut sum_log_col_equilibration = 0.0;
    let mut max_col_equilibration = 0.0;
    let mut min_row_equilibration = FINITE_INFINITY;
    let mut sum_log_row_equilibration = 0.0;
    let mut max_row_equilibration = 0.0;
    let mut original_row_min_value = vec![FINITE_INFINITY; num_row];
    let mut original_row_max_value = vec![1.0 / FINITE_INFINITY; num_row];
    row_min_value = vec![FINITE_INFINITY; num_row];
    row_max_value = vec![1.0 / FINITE_INFINITY; num_row];
    for i_col in 0..num_col {
        let mut original_col_min_value = FINITE_INFINITY;
        let mut original_col_max_value = 1.0 / FINITE_INFINITY;
        let mut col_min_value = FINITE_INFINITY;
        let mut col_max_value = 1.0 / FINITE_INFINITY;
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            let original_value = lp.a_matrix_.value_[k].abs();
            original_col_min_value = min(original_value, original_col_min_value);
            original_col_max_value = max(original_value, original_col_max_value);
            original_row_min_value[i_row] = min(original_row_min_value[i_row], original_value);
            original_row_max_value[i_row] = max(original_row_max_value[i_row], original_value);
            lp.a_matrix_.value_[k] *= lp.scale_.col[i_col] * lp.scale_.row[i_row];
            let value = lp.a_matrix_.value_[k].abs();
            col_min_value = min(value, col_min_value);
            col_max_value = max(value, col_max_value);
            row_min_value[i_row] = min(row_min_value[i_row], value);
            row_max_value[i_row] = max(row_max_value[i_row], value);
        }
        matrix_min_value = min(matrix_min_value, col_min_value);
        matrix_max_value = max(matrix_max_value, col_max_value);
        let original_col_equilibration = 1.0 / (original_col_min_value * original_col_max_value).sqrt();
        min_original_col_equilibration = min(original_col_equilibration, min_original_col_equilibration);
        sum_original_log_col_equilibration += libm::log(original_col_equilibration);
        max_original_col_equilibration = max(original_col_equilibration, max_original_col_equilibration);
        let col_equilibration = 1.0 / (col_min_value * col_max_value).sqrt();
        min_col_equilibration = min(col_equilibration, min_col_equilibration);
        sum_log_col_equilibration += libm::log(col_equilibration);
        max_col_equilibration = max(col_equilibration, max_col_equilibration);
    }
    for i_row in 0..num_row {
        let original_row_equilibration = 1.0 / (original_row_min_value[i_row] * original_row_max_value[i_row]).sqrt();
        min_original_row_equilibration = min(original_row_equilibration, min_original_row_equilibration);
        sum_original_log_row_equilibration += libm::log(original_row_equilibration);
        max_original_row_equilibration = max(original_row_equilibration, max_original_row_equilibration);
        let row_equilibration = 1.0 / (row_min_value[i_row] * row_max_value[i_row]).sqrt();
        min_row_equilibration = min(row_equilibration, min_row_equilibration);
        sum_log_row_equilibration += libm::log(row_equilibration);
        max_row_equilibration = max(row_equilibration, max_row_equilibration);
    }
    let nc = num_col as HighsInt as f64;
    let nr = num_row as HighsInt as f64;
    let geomean_original_col_equilibration = libm::exp(sum_original_log_col_equilibration / nc);
    let geomean_original_row_equilibration = libm::exp(sum_original_log_row_equilibration / nr);
    let geomean_col_equilibration = libm::exp(sum_log_col_equilibration / nc);
    let geomean_row_equilibration = libm::exp(sum_log_row_equilibration / nr);
    let lo = &options.log_options;
    let dev = options.log_dev_level.get() != 0;
    let info = HighsLogType::Info;
    if dev {
        highs_log_dev(
            lo,
            info,
            "Scaling: Original equilibration: min/mean/max %11.4g/%11.4g/%11.4g (cols); min/mean/max %11.4g/%11.4g/%11.4g (rows)\n",
            &[
                Arg::F(min_original_col_equilibration),
                Arg::F(geomean_original_col_equilibration),
                Arg::F(max_original_col_equilibration),
                Arg::F(min_original_row_equilibration),
                Arg::F(geomean_original_row_equilibration),
                Arg::F(max_original_row_equilibration),
            ],
        );
        highs_log_dev(
            lo,
            info,
            "Scaling: Final    equilibration: min/mean/max %11.4g/%11.4g/%11.4g (cols); min/mean/max %11.4g/%11.4g/%11.4g (rows)\n",
            &[
                Arg::F(min_col_equilibration),
                Arg::F(geomean_col_equilibration),
                Arg::F(max_col_equilibration),
                Arg::F(min_row_equilibration),
                Arg::F(geomean_row_equilibration),
                Arg::F(max_row_equilibration),
            ],
        );
    }
    let geomean_original_col = max(geomean_original_col_equilibration, 1.0 / geomean_original_col_equilibration);
    let geomean_original_row = max(geomean_original_row_equilibration, 1.0 / geomean_original_row_equilibration);
    let geomean_col = max(geomean_col_equilibration, 1.0 / geomean_col_equilibration);
    let geomean_row = max(geomean_row_equilibration, 1.0 / geomean_row_equilibration);
    let mean_equilibration_improvement =
        ((geomean_original_col * geomean_original_row) / (geomean_col * geomean_row)).sqrt();
    let original_col_ratio = max_original_col_equilibration / min_original_col_equilibration;
    let original_row_ratio = max_original_row_equilibration / min_original_row_equilibration;
    let col_ratio = max_col_equilibration / min_col_equilibration;
    let row_ratio = max_row_equilibration / min_row_equilibration;
    let extreme_equilibration_improvement = (original_col_ratio + original_row_ratio) / (col_ratio + row_ratio);
    let matrix_value_ratio = matrix_max_value / matrix_min_value;
    let original_matrix_value_ratio = original_matrix_max_value / original_matrix_min_value;
    let matrix_value_ratio_improvement = original_matrix_value_ratio / matrix_value_ratio;
    if dev {
        highs_log_dev(
            lo,
            info,
            "Scaling: Extreme equilibration improvement =      ( %11.4g + %11.4g) / ( %11.4g + %11.4g)  =      %11.4g / %11.4g  = %11.4g\n",
            &[
                Arg::F(original_col_ratio),
                Arg::F(original_row_ratio),
                Arg::F(col_ratio),
                Arg::F(row_ratio),
                Arg::F(original_col_ratio + original_row_ratio),
                Arg::F(col_ratio + row_ratio),
                Arg::F(extreme_equilibration_improvement),
            ],
        );
        highs_log_dev(
            lo,
            info,
            "Scaling: Mean    equilibration improvement = sqrt(( %11.4g * %11.4g) / ( %11.4g * %11.4g)) = sqrt(%11.4g / %11.4g) = %11.4g\n",
            &[
                Arg::F(geomean_original_col),
                Arg::F(geomean_original_row),
                Arg::F(geomean_col),
                Arg::F(geomean_row),
                Arg::F(geomean_original_col * geomean_original_row),
                Arg::F(geomean_col * geomean_row),
                Arg::F(mean_equilibration_improvement),
            ],
        );
        highs_log_dev(
            lo,
            info,
            "Scaling: Yields [min, max, ratio] matrix values of [%0.4g, %0.4g, %0.4g]; Originally [%0.4g, %0.4g, %0.4g]: Improvement of %0.4g\n",
            &[
                Arg::F(matrix_min_value),
                Arg::F(matrix_max_value),
                Arg::F(matrix_value_ratio),
                Arg::F(original_matrix_min_value),
                Arg::F(original_matrix_max_value),
                Arg::F(original_matrix_value_ratio),
                Arg::F(matrix_value_ratio_improvement),
            ],
        );
        highs_log_dev(lo, info, "Scaling: Improves    mean equilibration by a factor %0.4g\n", &[Arg::F(mean_equilibration_improvement)]);
        highs_log_dev(lo, info, "Scaling: Improves extreme equilibration by a factor %0.4g\n", &[Arg::F(extreme_equilibration_improvement)]);
        highs_log_dev(lo, info, "Scaling: Improves max/min matrix values by a factor %0.4g\n", &[Arg::F(matrix_value_ratio_improvement)]);
    }
    let possibly_abandon_scaling = simplex_scale_strategy != K_SIMPLEX_SCALE_STRATEGY_FORCED_EQUILIBRATION as HighsInt;
    let improvement_factor = extreme_equilibration_improvement * mean_equilibration_improvement * matrix_value_ratio_improvement;
    const REQUIRED: f64 = 1.0;
    let poor_improvement = improvement_factor < REQUIRED;
    if possibly_abandon_scaling && poor_improvement {
        for i_col in 0..num_col {
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[k] as usize;
                lp.a_matrix_.value_[k] /= lp.scale_.col[i_col] * lp.scale_.row[i_row];
            }
        }
        if dev {
            highs_log_dev(
                lo,
                info,
                "Scaling: Improvement factor %0.4g < %0.4g required, so no scaling applied\n",
                &[Arg::F(improvement_factor), Arg::F(REQUIRED)],
            );
        }
        return false;
    }
    if dev {
        highs_log_dev(
            lo,
            info,
            "Scaling: Factors are in [%0.4g, %0.4g] for columns and in [%0.4g, %0.4g] for rows\n",
            &[Arg::F(min_col_scale), Arg::F(max_col_scale), Arg::F(min_row_scale), Arg::F(max_row_scale)],
        );
        highs_log_dev(
            lo,
            info,
            "Scaling: Improvement factor is %0.4g >= %0.4g so scale LP\n",
            &[Arg::F(improvement_factor), Arg::F(REQUIRED)],
        );
        let warn = HighsLogType::Warning;
        if extreme_equilibration_improvement < 1.0 {
            highs_log_dev(lo, warn, "Scaling: Applying scaling with extreme improvement of %0.4g\n", &[Arg::F(extreme_equilibration_improvement)]);
        }
        if mean_equilibration_improvement < 1.0 {
            highs_log_dev(lo, warn, "Scaling: Applying scaling with mean improvement of %0.4g\n", &[Arg::F(mean_equilibration_improvement)]);
        }
        if matrix_value_ratio_improvement < 1.0 {
            highs_log_dev(
                lo,
                warn,
                "Scaling: Applying scaling with matrix value ratio improvement of %0.4g\n",
                &[Arg::F(matrix_value_ratio_improvement)],
            );
        }
        if improvement_factor < 10.0 * REQUIRED {
            highs_log_dev(
                lo,
                warn,
                "Scaling: Applying scaling with improvement factor %0.4g < 10*(%0.4g) improvement\n",
                &[Arg::F(improvement_factor), Arg::F(REQUIRED)],
            );
        }
    }
    true
}

/// `maxValueScaleMatrix(options, lp, use_scale_strategy)`: rows, then
/// columns, scaled by the power of two nearest the inverse of their largest
/// value; kept only if the max/min value ratio improves.
pub fn max_value_scale_matrix(options: &HighsOptions, lp: &mut HighsLp, _use_scale_strategy: HighsInt) -> bool {
    let num_col = lp.num_col_ as usize;
    let num_row = lp.num_row_ as usize;
    let a_start = lp.a_matrix_.start_.clone();
    let a_index = lp.a_matrix_.index_.clone();
    let log2 = libm::log(2.0);
    let max_allow_scale = libm::pow(2.0, options.allowed_matrix_scale_factor as f64);
    let min_allow_scale = 1.0 / max_allow_scale;
    let mut min_row_scale = K_HIGHS_INF;
    let mut max_row_scale = 0.0;
    let mut original_matrix_min_value = K_HIGHS_INF;
    let mut original_matrix_max_value = 0.0;
    let mut row_max_value = vec![0.0; num_row];
    for i_col in 0..num_col {
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            let value = lp.a_matrix_.value_[k].abs();
            row_max_value[i_row] = max(row_max_value[i_row], value);
            original_matrix_min_value = min(original_matrix_min_value, value);
            original_matrix_max_value = max(original_matrix_max_value, value);
        }
    }
    for i_row in 0..num_row {
        if row_max_value[i_row] != 0.0 {
            let mut v = 1.0 / row_max_value[i_row];
            v = power_of_two_near(v, log2);
            v = min(max(min_allow_scale, v), max_allow_scale);
            min_row_scale = min(v, min_row_scale);
            max_row_scale = max(v, max_row_scale);
            lp.scale_.row[i_row] = v;
        }
    }
    let mut min_col_scale = K_HIGHS_INF;
    let mut max_col_scale = 0.0;
    let mut matrix_min_value = K_HIGHS_INF;
    let mut matrix_max_value = 0.0;
    for i_col in 0..num_col {
        let mut col_max_value = 0.0;
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            lp.a_matrix_.value_[k] *= lp.scale_.row[i_row];
            col_max_value = max(col_max_value, lp.a_matrix_.value_[k].abs());
        }
        if col_max_value != 0.0 {
            let mut v = 1.0 / col_max_value;
            v = power_of_two_near(v, log2);
            v = min(max(min_allow_scale, v), max_allow_scale);
            min_col_scale = min(v, min_col_scale);
            max_col_scale = max(v, max_col_scale);
            lp.scale_.col[i_col] = v;
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                lp.a_matrix_.value_[k] *= lp.scale_.col[i_col];
                let value = lp.a_matrix_.value_[k].abs();
                matrix_min_value = min(matrix_min_value, value);
                matrix_max_value = max(matrix_max_value, value);
            }
        }
    }
    let matrix_value_ratio = matrix_max_value / matrix_min_value;
    let original_matrix_value_ratio = original_matrix_max_value / original_matrix_min_value;
    let matrix_value_ratio_improvement = original_matrix_value_ratio / matrix_value_ratio;
    let improvement_factor = matrix_value_ratio_improvement;
    const REQUIRED: f64 = 1.0;
    let dev = options.log_dev_level.get() != 0;
    let lo = &options.log_options;
    if improvement_factor <= REQUIRED {
        for i_col in 0..num_col {
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[k] as usize;
                lp.a_matrix_.value_[k] /= lp.scale_.col[i_col] * lp.scale_.row[i_row];
            }
        }
        if dev {
            highs_log_dev(
                lo,
                HighsLogType::Info,
                "Scaling: Improvement factor %0.4g < %0.4g required, so no scaling applied\n",
                &[Arg::F(improvement_factor), Arg::F(REQUIRED)],
            );
        }
        return false;
    }
    if dev {
        highs_log_dev(
            lo,
            HighsLogType::Info,
            "Scaling: Factors are in [%0.4g, %0.4g] for columns and in [%0.4g, %0.4g] for rows\n",
            &[Arg::F(min_col_scale), Arg::F(max_col_scale), Arg::F(min_row_scale), Arg::F(max_row_scale)],
        );
        highs_log_dev(
            lo,
            HighsLogType::Info,
            "Scaling: Yields [min, max, ratio] matrix values of [%0.4g, %0.4g, %0.4g]; Originally [%0.4g, %0.4g, %0.4g]: Improvement of %0.4g\n",
            &[
                Arg::F(matrix_min_value),
                Arg::F(matrix_max_value),
                Arg::F(matrix_value_ratio),
                Arg::F(original_matrix_min_value),
                Arg::F(original_matrix_max_value),
                Arg::F(original_matrix_value_ratio),
                Arg::F(matrix_value_ratio_improvement),
            ],
        );
    }
    true
}

/// `applyScalingToLpCol(lp, col, colScale)`: a negative scale swaps the
/// bounds.
pub fn apply_scaling_to_lp_col(lp: &mut HighsLp, col: HighsInt, col_scale: f64) -> HighsStatus {
    if col < 0 || col >= lp.num_col_ || col_scale == 0.0 {
        return HighsStatus::Error;
    }
    let c = col as usize;
    lp.a_matrix_.scale_col(col, col_scale);
    lp.col_cost_[c] *= col_scale;
    if col_scale > 0.0 {
        lp.col_lower_[c] /= col_scale;
        lp.col_upper_[c] /= col_scale;
    } else {
        let new_upper = lp.col_lower_[c] / col_scale;
        lp.col_lower_[c] = lp.col_upper_[c] / col_scale;
        lp.col_upper_[c] = new_upper;
    }
    HighsStatus::Ok
}

/// `applyScalingToLpRow(lp, row, rowScale)`.
pub fn apply_scaling_to_lp_row(lp: &mut HighsLp, row: HighsInt, row_scale: f64) -> HighsStatus {
    if row < 0 || row >= lp.num_row_ || row_scale == 0.0 {
        return HighsStatus::Error;
    }
    let r = row as usize;
    lp.a_matrix_.scale_row(row, row_scale);
    if row_scale > 0.0 {
        lp.row_lower_[r] *= row_scale;
        lp.row_upper_[r] *= row_scale;
    } else {
        let new_upper = lp.row_lower_[r] * row_scale;
        lp.row_lower_[r] = lp.row_upper_[r] * row_scale;
        lp.row_upper_[r] = new_upper;
    }
    HighsStatus::Ok
}

/// `unscaleSolution(solution, scale)`.
pub fn unscale_solution(solution: &mut HighsSolution, scale: &HighsScale) {
    for i_col in 0..scale.num_col as usize {
        solution.col_value[i_col] *= scale.col[i_col];
        solution.col_dual[i_col] /= scale.col[i_col] / scale.cost;
    }
    for i_row in 0..scale.num_row as usize {
        solution.row_value[i_row] /= scale.row[i_row];
        solution.row_dual[i_row] *= scale.row[i_row] * scale.cost;
    }
}

// ---------------------------------------------- changes, queries, reports --

use crate::lp_data::highs_model_utils::analyse_model_bounds;
use crate::util::highs_utils::{analyse_matrix_sparsity, analyse_vector_values, update_out_in_index};

/// `appendColsToLpVectors(lp, num_new_col, colCost, colLower, colUpper)`:
/// new columns are continuous, with empty names added to an active hash.
pub fn append_cols_to_lp_vectors(lp: &mut HighsLp, num_new_col: HighsInt, col_cost: &[f64], col_lower: &[f64], col_upper: &[f64]) {
    if num_new_col == 0 {
        return;
    }
    let new_num_col = (lp.num_col_ + num_new_col) as usize;
    lp.col_cost_.resize(new_num_col, 0.0);
    lp.col_lower_.resize(new_num_col, 0.0);
    lp.col_upper_.resize(new_num_col, 0.0);
    let have_integrality = !lp.integrality_.is_empty();
    if have_integrality {
        lp.integrality_.resize(new_num_col, HighsVarType::Continuous);
    }
    let have_names = !lp.col_names_.is_empty();
    if have_names {
        lp.col_names_.resize(new_num_col, Vec::new());
    }
    for new_col in 0..num_new_col as usize {
        let i_col = lp.num_col_ as usize + new_col;
        lp.col_cost_[i_col] = col_cost[new_col];
        lp.col_lower_[i_col] = col_lower[new_col];
        lp.col_upper_[i_col] = col_upper[new_col];
        if have_names {
            lp.col_hash_.add_name(i_col as HighsInt, b"");
            lp.col_names_[i_col] = Vec::new();
        }
        if have_integrality {
            lp.integrality_[i_col] = HighsVarType::Continuous;
        }
    }
}

/// `appendRowsToLpVectors(lp, num_new_row, rowLower, rowUpper)`.
pub fn append_rows_to_lp_vectors(lp: &mut HighsLp, num_new_row: HighsInt, row_lower: &[f64], row_upper: &[f64]) {
    if num_new_row == 0 {
        return;
    }
    let new_num_row = (lp.num_row_ + num_new_row) as usize;
    lp.row_lower_.resize(new_num_row, 0.0);
    lp.row_upper_.resize(new_num_row, 0.0);
    let have_names = !lp.row_names_.is_empty();
    if have_names {
        lp.row_names_.resize(new_num_row, Vec::new());
    }
    for new_row in 0..num_new_row as usize {
        let i_row = lp.num_row_ as usize + new_row;
        lp.row_lower_[i_row] = row_lower[new_row];
        lp.row_upper_[i_row] = row_upper[new_row];
        if have_names {
            lp.row_hash_.add_name(i_row as HighsInt, b"");
            lp.row_names_[i_row] = Vec::new();
        }
    }
}

/// `deleteScale(scale, index_collection)`: moves the kept entries down;
/// the vector keeps its size, as in the original.
pub fn delete_scale(scale: &mut [f64], index_collection: &HighsIndexCollection) {
    let (from_k, to_k) = limits(index_collection);
    if from_k > to_k {
        return;
    }
    let (mut delete_from_col, mut delete_to_col, mut keep_from_col, mut keep_to_col) = (0, 0, 0, -1);
    let mut current_set_entry: HighsInt = 0;
    let col_dim = index_collection.dimension_;
    let mut new_num_col: HighsInt = 0;
    for k in from_k..=to_k {
        update_out_in_index(
            index_collection,
            &mut delete_from_col,
            &mut delete_to_col,
            &mut keep_from_col,
            &mut keep_to_col,
            &mut current_set_entry,
        );
        if k == from_k {
            new_num_col = delete_from_col;
        }
        if delete_to_col >= col_dim - 1 {
            break;
        }
        for col in keep_from_col..=keep_to_col {
            scale[new_num_col as usize] = scale[col as usize];
            new_num_col += 1;
        }
        if keep_to_col >= col_dim - 1 {
            break;
        }
    }
}

/// `changeLpMatrixCoeff(log_options, lp, row, col, new_value,
/// small_matrix_value)`: in a column-wise matrix, changes, inserts (at the
/// end of the column) or removes an entry; small new values remove it.
pub fn change_lp_matrix_coeff(
    log_options: &HighsLogOptions,
    lp: &mut HighsLp,
    row: HighsInt,
    col: HighsInt,
    new_value: f64,
    small_matrix_value: f64,
) -> HighsStatus {
    let abs_new_value = new_value.abs();
    let zero_new_value = abs_new_value <= small_matrix_value;
    let c = col as usize;
    let m = &mut lp.a_matrix_;
    let mut change_el: HighsInt = -1;
    for el in m.start_[c]..m.start_[c + 1] {
        if m.index_[el as usize] == row {
            change_el = el;
            break;
        }
    }
    let mut new_num_nz = m.num_nz();
    if change_el < 0 {
        if zero_new_value {
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "|Value| of %g supplied to Highs::changeCoeff is less than %g and does not correspond to an existing nonzero: ignored\n",
                &[Arg::F(abs_new_value), Arg::F(small_matrix_value)],
            );
            return HighsStatus::Warning;
        }
        change_el = m.start_[c + 1];
        new_num_nz += 1;
        m.index_.resize(new_num_nz as usize, 0);
        m.value_.resize(new_num_nz as usize, 0.0);
        for i in col + 1..=lp.num_col_ {
            m.start_[i as usize] += 1;
        }
        let mut el = new_num_nz - 1;
        while el > change_el {
            m.index_[el as usize] = m.index_[el as usize - 1];
            m.value_[el as usize] = m.value_[el as usize - 1];
            el -= 1;
        }
    } else if zero_new_value {
        let mut return_status = HighsStatus::Ok;
        if abs_new_value > 0.0 {
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "|Value| of %g supplied to Highs::changeCoeff is less than %g and zeroes (%d, %d) entry of %g\n",
                &[
                    Arg::F(abs_new_value),
                    Arg::F(small_matrix_value),
                    int(row),
                    int(col),
                    Arg::F(m.value_[change_el as usize]),
                ],
            );
            return_status = HighsStatus::Warning;
        }
        new_num_nz -= 1;
        for i in col + 1..=lp.num_col_ {
            m.start_[i as usize] -= 1;
        }
        for el in change_el..new_num_nz {
            m.index_[el as usize] = m.index_[el as usize + 1];
            m.value_[el as usize] = m.value_[el as usize + 1];
        }
        m.index_.resize(new_num_nz as usize, 0);
        m.value_.resize(new_num_nz as usize, 0.0);
        return return_status;
    }
    m.index_[change_el as usize] = row;
    m.value_[change_el as usize] = new_value;
    HighsStatus::Ok
}

/// Visits the (lp index, user index) pairs of a collection, as the change
/// functions do.
fn for_each_in_collection(ic: &HighsIndexCollection, mut f: impl FnMut(usize, usize) -> bool) {
    let (from_k, to_k) = limits(ic);
    if from_k > to_k {
        return;
    }
    let mut usr: HighsInt = -1;
    for k in from_k..to_k + 1 {
        let ix = collection_ix(ic, k, &mut usr);
        if ic.is_mask_ && ic.mask_[ix as usize] == 0 {
            continue;
        }
        if f(ix as usize, usr as usize) {
            return;
        }
    }
}

/// `changeLpIntegrality(lp, index_collection, new_integrality, options)`:
/// an LP without integrality gets one only if a new type is not
/// continuous; an LP left without integer types loses it.
pub fn change_lp_integrality(
    lp: &mut HighsLp,
    index_collection: &HighsIndexCollection,
    new_integrality: &[HighsVarType],
    _options: &HighsOptions,
) -> HighsStatus {
    let (from_k, to_k) = limits(index_collection);
    if from_k > to_k {
        return HighsStatus::Ok;
    }
    if lp.integrality_.is_empty() {
        let mut has_non_continuous = false;
        for_each_in_collection(index_collection, |_, usr| {
            has_non_continuous = new_integrality[usr] != HighsVarType::Continuous;
            has_non_continuous
        });
        if !has_non_continuous {
            return HighsStatus::Ok;
        }
        lp.integrality_ = vec![HighsVarType::Continuous; lp.num_col_ as usize];
    }
    let integrality = &mut lp.integrality_;
    for_each_in_collection(index_collection, |col, usr| {
        integrality[col] = new_integrality[usr];
        false
    });
    if !lp.is_mip() {
        lp.integrality_.clear();
    }
    HighsStatus::Ok
}

/// `changeLpCosts(lp, index_collection, new_col_cost, infinite_cost)`.
pub fn change_lp_costs(lp: &mut HighsLp, index_collection: &HighsIndexCollection, new_col_cost: &[f64], infinite_cost: f64) {
    let (from_k, to_k) = limits(index_collection);
    if from_k > to_k {
        return;
    }
    let cost = &mut lp.col_cost_;
    for_each_in_collection(index_collection, |col, usr| {
        cost[col] = new_col_cost[usr];
        false
    });
    if lp.has_infinite_cost_ {
        lp.has_infinite_cost_ = lp.has_infinite_cost(infinite_cost);
    }
}

/// `changeLpColBounds(lp, index_collection, new_col_lower, new_col_upper)`.
pub fn change_lp_col_bounds(lp: &mut HighsLp, ic: &HighsIndexCollection, new_lower: &[f64], new_upper: &[f64]) {
    change_bounds(&mut lp.col_lower_, &mut lp.col_upper_, ic, new_lower, new_upper);
}

/// `changeLpRowBounds(lp, index_collection, new_row_lower, new_row_upper)`.
pub fn change_lp_row_bounds(lp: &mut HighsLp, ic: &HighsIndexCollection, new_lower: &[f64], new_upper: &[f64]) {
    change_bounds(&mut lp.row_lower_, &mut lp.row_upper_, ic, new_lower, new_upper);
}

/// `changeBounds(lower, upper, index_collection, new_lower, new_upper)`.
pub fn change_bounds(lower: &mut [f64], upper: &mut [f64], ic: &HighsIndexCollection, new_lower: &[f64], new_upper: &[f64]) {
    for_each_in_collection(ic, |ix, usr| {
        lower[ix] = new_lower[usr];
        upper[ix] = new_upper[usr];
        false
    });
}

/// `getNumInt(lp)`: the number of integer (not semi-integer) columns.
pub fn get_num_int(lp: &HighsLp) -> HighsInt {
    if lp.integrality_.is_empty() {
        return 0;
    }
    (0..lp.num_col_ as usize).filter(|&c| lp.integrality_[c] == HighsVarType::Integer).count() as HighsInt
}

/// `getLpCosts(lp, from_col, to_col, XcolCost)`.
pub fn get_lp_costs(lp: &HighsLp, from_col: HighsInt, to_col: HighsInt, x_col_cost: &mut [f64]) {
    for col in from_col..to_col + 1 {
        x_col_cost[(col - from_col) as usize] = lp.col_cost_[col as usize];
    }
}

/// `getLpColBounds(lp, from_col, to_col, XcolLower, XcolUpper)`.
pub fn get_lp_col_bounds(
    lp: &HighsLp,
    from_col: HighsInt,
    to_col: HighsInt,
    mut x_col_lower: Option<&mut [f64]>,
    mut x_col_upper: Option<&mut [f64]>,
) {
    for col in from_col..to_col + 1 {
        let k = (col - from_col) as usize;
        if let Some(l) = x_col_lower.as_deref_mut() {
            l[k] = lp.col_lower_[col as usize];
        }
        if let Some(u) = x_col_upper.as_deref_mut() {
            u[k] = lp.col_upper_[col as usize];
        }
    }
}

/// `getLpRowBounds(lp, from_row, to_row, XrowLower, XrowUpper)`.
pub fn get_lp_row_bounds(
    lp: &HighsLp,
    from_row: HighsInt,
    to_row: HighsInt,
    mut x_row_lower: Option<&mut [f64]>,
    mut x_row_upper: Option<&mut [f64]>,
) {
    for row in from_row..to_row + 1 {
        let k = (row - from_row) as usize;
        if let Some(l) = x_row_lower.as_deref_mut() {
            l[k] = lp.row_lower_[row as usize];
        }
        if let Some(u) = x_row_upper.as_deref_mut() {
            u[k] = lp.row_upper_[row as usize];
        }
    }
}

/// `getLpMatrixCoefficient(lp, Xrow, Xcol, val)`: the first entry of the
/// row in the column, or 0.
pub fn get_lp_matrix_coefficient(lp: &HighsLp, x_row: HighsInt, x_col: HighsInt) -> f64 {
    let m = &lp.a_matrix_;
    for el in m.start_[x_col as usize]..m.start_[x_col as usize + 1] {
        if m.index_[el as usize] == x_row {
            return m.value_[el as usize];
        }
    }
    0.0
}

/// `reportLp(log_options, lp, report_level)`.
pub fn report_lp(log_options: &HighsLogOptions, lp: &HighsLp, report_level: HighsLogType) {
    report_lp_brief(log_options, lp);
    if report_level as i32 >= HighsLogType::Detailed as i32 {
        report_lp_col_vectors(log_options, lp);
        report_lp_row_vectors(log_options, lp);
        if report_level as i32 >= HighsLogType::Verbose as i32 {
            report_lp_col_matrix(log_options, lp);
        }
    }
}

/// `reportLpBrief(log_options, lp)`.
pub fn report_lp_brief(log_options: &HighsLogOptions, lp: &HighsLp) {
    report_lp_dimensions(log_options, lp);
    report_lp_obj_sense(log_options, lp);
}

fn s_if_not_one(n: HighsInt) -> Arg<'static> {
    Arg::S(if n == 1 { b"" } else { b"s" })
}

/// `reportLpDimensions(log_options, lp)`.
pub fn report_lp_dimensions(log_options: &HighsLogOptions, lp: &HighsLp) {
    let lp_num_nz = if lp.num_col_ == 0 { 0 } else { lp.a_matrix_.start_[lp.num_col_ as usize] };
    let info = HighsLogType::Info;
    highs_log_user(
        log_options,
        info,
        &hf("LP has %{H} row%s, %{H} column%s"),
        &[hi(lp.num_row_), s_if_not_one(lp.num_row_), hi(lp.num_col_), s_if_not_one(lp.num_col_)],
    );
    let num_int = get_num_int(lp);
    if num_int != 0 {
        highs_log_user(
            log_options,
            info,
            &hf(", %{H} nonzero%s and %{H} integer column%s\n"),
            &[hi(lp_num_nz), s_if_not_one(lp_num_nz), hi(num_int), s_if_not_one(num_int)],
        );
    } else {
        highs_log_user(log_options, info, &hf(" and %{H} nonzero%s\n"), &[hi(lp_num_nz), s_if_not_one(lp_num_nz)]);
    }
}

/// `reportLpObjSense(log_options, lp)`. The original's third branch ("is
/// ill-defined") is unreachable: `ObjSense` holds only the two senses.
pub fn report_lp_obj_sense(log_options: &HighsLogOptions, lp: &HighsLp) {
    let text = if lp.sense_ == ObjSense::Minimize {
        "Objective sense is minimize\n"
    } else {
        "Objective sense is maximize\n"
    };
    highs_log_user(log_options, HighsLogType::Info, text, &[]);
}

/// `getBoundType(lower, upper)`: FR, UB, LB, BX or FX.
fn get_bound_type(lower: f64, upper: f64) -> &'static [u8] {
    if highs_is_infinity(-lower) {
        if highs_is_infinity(upper) {
            b"FR"
        } else {
            b"UB"
        }
    } else if highs_is_infinity(upper) {
        b"LB"
    } else if lower < upper {
        b"BX"
    } else {
        b"FX"
    }
}

/// `reportLpColVectors(log_options, lp)`.
pub fn report_lp_col_vectors(log_options: &HighsLogOptions, lp: &HighsLp) {
    if lp.num_col_ <= 0 {
        return;
    }
    let info = HighsLogType::Info;
    let have_integer_columns = get_num_int(lp) != 0;
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    highs_log_user(log_options, info, "  Column        Lower        Upper         Cost       Type        Count", &[]);
    if have_integer_columns {
        highs_log_user(log_options, info, "  Discrete", &[]);
    }
    if have_col_names {
        highs_log_user(log_options, info, "  Name", &[]);
    }
    highs_log_user(log_options, info, "\n", &[]);
    for i_col in 0..lp.num_col_ as usize {
        let t = get_bound_type(lp.col_lower_[i_col], lp.col_upper_[i_col]);
        let count = lp.a_matrix_.start_[i_col + 1] - lp.a_matrix_.start_[i_col];
        highs_log_user(
            log_options,
            info,
            &hf("%8{H} %12g %12g %12g         %2s %12{H}"),
            &[
                hi(i_col as HighsInt),
                Arg::F(lp.col_lower_[i_col]),
                Arg::F(lp.col_upper_[i_col]),
                Arg::F(lp.col_cost_[i_col]),
                Arg::S(t),
                hi(count),
            ],
        );
        if have_integer_columns {
            let integer_column: &[u8] = if lp.integrality_[i_col] == HighsVarType::Integer {
                if lp.col_lower_[i_col] == 0.0 && lp.col_upper_[i_col] == 1.0 {
                    b"Binary"
                } else {
                    b"Integer"
                }
            } else {
                b""
            };
            highs_log_user(log_options, info, "  %-8s", &[Arg::S(integer_column)]);
        }
        if have_col_names {
            highs_log_user(log_options, info, "  %-s", &[Arg::S(&lp.col_names_[i_col])]);
        }
        highs_log_user(log_options, info, "\n", &[]);
    }
}

/// `reportLpRowVectors(log_options, lp)`.
pub fn report_lp_row_vectors(log_options: &HighsLogOptions, lp: &HighsLp) {
    if lp.num_row_ <= 0 {
        return;
    }
    let info = HighsLogType::Info;
    let have_row_names = !lp.row_names_.is_empty();
    let mut count: Vec<HighsInt> = vec![0; lp.num_row_ as usize];
    if lp.num_col_ > 0 {
        for el in 0..lp.a_matrix_.start_[lp.num_col_ as usize] as usize {
            count[lp.a_matrix_.index_[el] as usize] += 1;
        }
    }
    highs_log_user(log_options, info, "     Row        Lower        Upper       Type        Count", &[]);
    if have_row_names {
        highs_log_user(log_options, info, "  Name", &[]);
    }
    highs_log_user(log_options, info, "\n", &[]);
    for i_row in 0..lp.num_row_ as usize {
        let t = get_bound_type(lp.row_lower_[i_row], lp.row_upper_[i_row]);
        highs_log_user(
            log_options,
            info,
            &hf("%8{H} %12g %12g         %2s %12{H}"),
            &[hi(i_row as HighsInt), Arg::F(lp.row_lower_[i_row]), Arg::F(lp.row_upper_[i_row]), Arg::S(t), hi(count[i_row])],
        );
        if have_row_names {
            highs_log_user(log_options, info, "  %-s", &[Arg::S(&lp.row_names_[i_row])]);
        }
        highs_log_user(log_options, info, "\n", &[]);
    }
}

/// `reportLpColMatrix(log_options, lp)`. Domain: column-wise.
pub fn report_lp_col_matrix(log_options: &HighsLogOptions, lp: &HighsLp) {
    if lp.num_col_ <= 0 {
        return;
    }
    let m = &lp.a_matrix_;
    let nnz = m.start_[lp.num_col_ as usize];
    if lp.num_row_ != 0 {
        report_matrix(log_options, b"Column", lp.num_col_, nnz, &m.start_, Some(&m.index_), Some(&m.value_));
    } else {
        report_matrix(log_options, b"Column", lp.num_col_, nnz, &m.start_, None, None);
    }
}

/// `reportMatrix(log_options, message, num_col, num_nz, start, index,
/// value)`.
pub fn report_matrix(
    log_options: &HighsLogOptions,
    message: &[u8],
    num_col: HighsInt,
    num_nz: HighsInt,
    start: &[HighsInt],
    index: Option<&[HighsInt]>,
    value: Option<&[f64]>,
) {
    if num_col <= 0 {
        return;
    }
    let info = HighsLogType::Info;
    highs_log_user(log_options, info, "%-7s Index              Value\n", &[Arg::S(message)]);
    for col in 0..num_col {
        highs_log_user(log_options, info, &hf("    %8{H} Start   %10{H}\n"), &[hi(col), hi(start[col as usize])]);
        let to_el = if col < num_col - 1 { start[col as usize + 1] } else { num_nz };
        for el in start[col as usize]..to_el {
            let (i, v) = (index.unwrap(), value.unwrap());
            highs_log_user(log_options, info, &hf("          %8{H} %12g\n"), &[hi(i[el as usize]), Arg::F(v[el as usize])]);
        }
    }
    highs_log_user(log_options, info, &hf("             Start   %10{H}\n"), &[hi(num_nz)]);
}

/// `analyseLp(log_options, lp)`: developer analysis of the model data.
pub fn analyse_lp(log_options: &HighsLogOptions, lp: &HighsLp) {
    let message: &[u8] = if lp.is_scaled_ { b"Scaled" } else { b"Unscaled" };
    highs_log_dev(log_options, HighsLogType::Info, "\n%s model data: Analysis\n", &[Arg::S(message)]);
    let lo = Some(log_options);
    let name = &lp.model_name_;
    if lp.is_scaled_ {
        analyse_vector_values(lo, b"Column scaling factors", lp.num_col_, &lp.scale_.col, true, name);
        analyse_vector_values(lo, b"Row    scaling factors", lp.num_row_, &lp.scale_.row, true, name);
    }
    analyse_vector_values(lo, b"Column costs", lp.num_col_, &lp.col_cost_, true, name);
    analyse_vector_values(lo, b"Column lower bounds", lp.num_col_, &lp.col_lower_, true, name);
    analyse_vector_values(lo, b"Column upper bounds", lp.num_col_, &lp.col_upper_, true, name);
    analyse_vector_values(lo, b"Row lower bounds", lp.num_row_, &lp.row_lower_, true, name);
    analyse_vector_values(lo, b"Row upper bounds", lp.num_row_, &lp.row_upper_, true, name);
    analyse_vector_values(
        lo,
        b"Matrix sparsity",
        lp.a_matrix_.start_[lp.num_col_ as usize],
        &lp.a_matrix_.value_,
        true,
        name,
    );
    analyse_matrix_sparsity(log_options, b"Constraint matrix", lp.num_col_, lp.num_row_, &lp.a_matrix_.start_, &lp.a_matrix_.index_);
    analyse_model_bounds(log_options, b"Column", lp.num_col_, &lp.col_lower_, &lp.col_upper_);
    analyse_model_bounds(log_options, b"Row", lp.num_row_, &lp.row_lower_, &lp.row_upper_);
}

// ------------------------------------------------- solution and basis files --

use crate::cxx::istream::{strspn, stoi, IStream};
use crate::cxx::ub;
use crate::io::highs_io::{highs_fprintf_string, highs_format_to_string, LogStream};
use crate::lp_data::hstruct::{HighsBasis, HighsNameHash};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::stringutil::tolower;

/// `kMaxLineLength`: the most bytes `ignore` skips for one line.
const K_MAX_LINE_LENGTH: i64 = 80;
/// `kLegalIntegerCharacters`.
const K_LEGAL_INTEGER_CHARACTERS: &[u8] = b"+-0123456789eE";

/// A `double` variable of the original that may never have been assigned
/// (`double value;`): reading it unassigned is undefined (H35).
fn determinate(value: Option<f64>) -> f64 {
    value.unwrap_or_else(|| {
        ub::note("H35: an unassigned double of readSolutionFile is read");
        0.0
    })
}

/// `is >> value` for such a variable.
fn read_into(in_file: &mut IStream, value: &mut Option<f64>) {
    if let Some(v) = in_file.extract_double() {
        *value = Some(v);
    }
}

/// `vector[index] = value` where the original does not check the index.
fn store<T>(v: &mut [T], index: HighsInt, value: T, what: &'static str) {
    match usize::try_from(index).ok().and_then(|i| v.get_mut(i)) {
        Some(slot) => *slot = value,
        None => ub::note(what),
    }
}

/// `readSolutionFile(filename, options, lp, basis, solution, style)`: reads
/// a raw, sparse or partial solution file, or a MIPLIB solution file, and
/// a basis if one follows. On success `solution` and `basis` are replaced.
pub fn read_solution_file(
    filename: &[u8],
    options: &HighsOptions,
    lp: &mut HighsLp,
    basis: &mut HighsBasis,
    solution: &mut HighsSolution,
    style: HighsInt,
) -> HighsStatus {
    let log_options = &options.log_options;
    if style != K_SOLUTION_STYLE_RAW as HighsInt
        && style != K_SOLUTION_STYLE_SPARSE as HighsInt
        && style != K_SOLUTION_STYLE_PARTIAL as HighsInt
    {
        highs_log_user(log_options, HighsLogType::Error, "readSolutionFile: Cannot read file of style %d\n", &[int(style)]);
        return HighsStatus::Error;
    }
    let mut in_file = IStream::open(filename);
    if in_file.fail() {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            "readSolutionFile: Cannot open readable file \"%s\"\n",
            &[Arg::S(filename)],
        );
        return HighsStatus::Error;
    }
    let from_method: &[u8] = b"readSolutionFile";
    let mut hash: Vec<u8> = Vec::new();
    let mut keyword: Vec<u8> = Vec::new();
    let mut value_string: Vec<u8> = Vec::new();
    let mut qualifier_string: Vec<u8> = Vec::new();
    let mut name: Vec<u8> = Vec::new();
    let mut value: Option<f64> = None;
    let mut num_col: HighsInt = -1;
    let mut num_row: HighsInt = -1;
    let lp_num_col = lp.num_col_;
    let lp_num_row = lp.num_row_;
    let mut read_solution = solution.clone();
    let mut read_basis = basis.clone();
    read_solution.clear();
    read_basis.clear();
    read_solution.col_value.resize(lp_num_col as usize, 0.0);
    read_solution.row_value.resize(lp_num_row as usize, 0.0);
    read_solution.col_dual.resize(lp_num_col as usize, 0.0);
    read_solution.row_dual.resize(lp_num_row as usize, 0.0);
    read_basis.col_status.resize(lp_num_col as usize, HighsBasisStatus::Lower);
    read_basis.row_status.resize(lp_num_row as usize, HighsBasisStatus::Lower);
    let mut section_name: Vec<u8> = Vec::new();
    if !read_solution_file_id_ignore_line_ok(&mut section_name, &mut in_file) {
        return read_solution_file_error_return(&mut in_file);
    }
    let miplib_sol = section_name == b"=obj=";
    let have_col_names = lp.col_names_.len() == lp_num_col as usize;
    let have_row_names = lp.row_names_.len() == lp_num_row as usize;
    if miplib_sol && !have_col_names {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            "readSolutionFile: Cannot read a MIPLIB solution file without column names in the model\n",
            &[],
        );
        return HighsStatus::Error;
    }
    if have_col_names && lp.col_hash_.size() == 0 {
        lp.col_hash_.form(&lp.col_names_);
    }
    if have_row_names && lp.row_hash_.size() == 0 {
        lp.row_hash_.form(&lp.row_names_);
    }
    let mut sparse = false;
    let mut partial = false;
    if !miplib_sol {
        for _ in 0..3 {
            if !read_solution_file_ignore_line_ok(&mut in_file) {
                return read_solution_file_error_return(&mut in_file);
            }
        }
        if !read_solution_file_keyword_line_ok(&mut keyword, &mut in_file) {
            return read_solution_file_error_return(&mut in_file);
        }
        if keyword == b"None" {
            return read_solution_file_return(HighsStatus::Warning, solution, basis, &read_solution, &read_basis, &mut in_file);
        }
        for _ in 0..2 {
            if !read_solution_file_ignore_line_ok(&mut in_file) {
                return read_solution_file_error_return(&mut in_file);
            }
        }
        // One line variable for the whole loop, as in the original: a failed
        // `getline` leaves it unchanged.
        let mut column_section_line = Vec::new();
        loop {
            let was_good = in_file.good();
            in_file.getline(&mut column_section_line);
            let mut column_section_line_ss = IStream::new(column_section_line.clone());
            if !read_solution_file_column_header_line_ok(
                &mut hash,
                &mut keyword,
                &mut value_string,
                &mut num_col,
                &mut qualifier_string,
                &mut column_section_line_ss,
            ) {
                if hash != b"#" && (hash == b"Objective_bound" || hash == b"MIP_rel_gap") {
                    if was_good {
                        continue;
                    }
                    // The stream has failed, so the line stays the same and
                    // the original loops for ever (H35).
                    ub::note("H35: readSolutionFile loops for ever after an Objective_bound or MIP_rel_gap line at the end");
                }
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "readSolutionFile: Error reading line \"%s\"\n",
                    &[Arg::S(&column_section_line)],
                );
                return read_solution_file_error_return(&mut in_file);
            }
            break;
        }
        sparse = num_col <= 0;
        partial = num_col <= 0 && qualifier_string == K_HIGHS_PARTIAL_STRING.as_bytes();
        if partial {
            sparse = false;
        }
        if sparse || partial {
            if num_col == HighsInt::MIN {
                ub::note("H35: -num_col overflows");
            }
            num_col = num_col.wrapping_neg();
        } else if num_col != lp_num_col {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "readSolutionFile: Solution file is for %d columns, not %d\n",
                &[int(num_col), int(lp_num_col)],
            );
            return read_solution_file_error_return(&mut in_file);
        }
    }
    let mut is_col = true;
    let mut i_col: HighsInt = 0;
    if miplib_sol {
        read_solution.col_value = vec![0.0; lp_num_col as usize];
        loop {
            // A failed stream that has not reached the end reads nothing
            // and never reaches it: the original loops for ever (H35).
            if in_file.fail() && !in_file.eof() {
                ub::note("H35: readSolutionFile loops for ever on a failed MIPLIB solution stream");
                break;
            }
            if !read_solution_file_id_double_line_ok(&mut name, &mut value, &mut in_file) {
                break;
            }
            let return_status = get_index_from_name(log_options, from_method, is_col, &name, &mut lp.col_hash_, &mut i_col, &lp.col_names_);
            if return_status != HighsStatus::Ok {
                return return_status;
            }
            let v = determinate(value);
            store(&mut read_solution.col_value, i_col, v, "H35: column index out of range");
            if in_file.eof() {
                break;
            }
        }
    } else if sparse || partial {
        read_solution.col_value = vec![if sparse { 0.0 } else { K_HIGHS_UNDEFINED }; lp_num_col as usize];
        for _ in 0..num_col {
            let mut column_section_line = Vec::new();
            in_file.getline(&mut column_section_line);
            let mut column_section_line_ss = IStream::new(column_section_line.clone());
            if column_section_line.is_empty()
                || !read_solution_file_column_line_ok(&mut name, &mut value, &mut i_col, &mut column_section_line_ss)
            {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "readSolutionFile: Error reading column section line \"%s\"\n",
                    &[Arg::S(&column_section_line)],
                );
                return read_solution_file_error_return(&mut in_file);
            }
            if have_col_names {
                let return_status =
                    get_index_from_name(log_options, from_method, is_col, &name, &mut lp.col_hash_, &mut i_col, &lp.col_names_);
                if return_status != HighsStatus::Ok {
                    return return_status;
                }
            } else if i_col < 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "readSolutionFile: Error reading sparse/partial column value line \"%s\": column index is undefined and model has no column names so name \"%s\" cannot be used to assign the value\n",
                    &[Arg::S(&column_section_line), Arg::S(&name)],
                );
                return read_solution_file_error_return(&mut in_file);
            }
            let v = determinate(value);
            store(&mut read_solution.col_value, i_col, v, "H35: column index out of range");
        }
    } else {
        for i_x in 0..num_col {
            if !read_solution_file_id_double_line_ok(&mut name, &mut value, &mut in_file) {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "readSolutionFile: Error reading column value line \"%s %g\"\n",
                    &[Arg::S(&name), Arg::F(determinate(value))],
                );
                return read_solution_file_error_return(&mut in_file);
            }
            if have_col_names {
                let return_status =
                    get_index_from_name(log_options, from_method, is_col, &name, &mut lp.col_hash_, &mut i_col, &lp.col_names_);
                if return_status != HighsStatus::Ok {
                    return return_status;
                }
            } else {
                i_col = i_x;
            }
            let v = determinate(value);
            store(&mut read_solution.col_value, i_col, v, "H35: column index out of range");
        }
    }
    read_solution.value_valid = true;
    if miplib_sol || sparse || partial {
        if calculate_row_values_quad(lp, &read_solution.col_value, &mut read_solution.row_value, -1) != HighsStatus::Ok {
            return read_solution_file_error_return(&mut in_file);
        }
        return read_solution_file_return(HighsStatus::Ok, solution, basis, &read_solution, &read_basis, &mut in_file);
    }
    if !read_solution_file_hash_keyword_int_line_ok(&mut hash, &mut keyword, &mut value_string, &mut num_row, &mut in_file) {
        if calculate_row_values_quad(lp, &read_solution.col_value, &mut read_solution.row_value, -1) != HighsStatus::Ok {
            return read_solution_file_error_return(&mut in_file);
        }
        return read_solution_file_return(HighsStatus::Ok, solution, basis, &read_solution, &read_basis, &mut in_file);
    }
    let mut i_row: HighsInt = 0;
    let num_row_ok = num_row == lp_num_row;
    is_col = false;
    for i_x in 0..num_row {
        if !read_solution_file_id_double_line_ok(&mut name, &mut value, &mut in_file) {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "readSolutionFile: Error reading row value line \"%s %g\"\n",
                &[Arg::S(&name), Arg::F(determinate(value))],
            );
            return read_solution_file_error_return(&mut in_file);
        }
        if num_row_ok {
            if have_row_names {
                let return_status =
                    get_index_from_name(log_options, from_method, is_col, &name, &mut lp.row_hash_, &mut i_row, &lp.row_names_);
                if return_status != HighsStatus::Ok {
                    return return_status;
                }
            } else {
                i_row = i_x;
            }
            let v = determinate(value);
            store(&mut read_solution.row_value, i_row, v, "H35: row index out of range");
        }
    }
    if !num_row_ok {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "readSolutionFile: Solution file is for %d rows, not %d: row values ignored\n",
            &[int(num_row), int(lp_num_row)],
        );
        if calculate_row_values_quad(lp, &read_solution.col_value, &mut read_solution.row_value, -1) != HighsStatus::Ok {
            return read_solution_file_error_return(&mut in_file);
        }
    }
    for _ in 0..3 {
        if !read_solution_file_ignore_line_ok(&mut in_file) {
            return read_solution_file_return(HighsStatus::Ok, solution, basis, &read_solution, &read_basis, &mut in_file);
        }
    }
    if !read_solution_file_keyword_line_ok(&mut keyword, &mut in_file) {
        return read_solution_file_error_return(&mut in_file);
    }
    if keyword != b"None" {
        if !read_solution_file_ignore_line_ok(&mut in_file) {
            return read_solution_file_error_return(&mut in_file);
        }
        if !read_solution_file_hash_keyword_int_line_ok(&mut hash, &mut keyword, &mut value_string, &mut num_col, &mut in_file) {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "readSolutionFile: Error reading line \"%s %s %s\"\n",
                &[Arg::S(&hash), Arg::S(&keyword), Arg::S(&value_string)],
            );
            return read_solution_file_return(HighsStatus::Ok, solution, basis, &read_solution, &read_basis, &mut in_file);
        }
        // A second `double value;`, local to the dual section.
        let mut value: Option<f64> = None;
        is_col = true;
        for i_x in 0..num_col {
            if !read_solution_file_id_double_line_ok(&mut name, &mut value, &mut in_file) {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "readSolutionFile: Error reading column dual line \"%s %g\"\n",
                    &[Arg::S(&name), Arg::F(determinate(value))],
                );
                return read_solution_file_error_return(&mut in_file);
            }
            if have_col_names {
                let return_status =
                    get_index_from_name(log_options, from_method, is_col, &name, &mut lp.col_hash_, &mut i_col, &lp.col_names_);
                if return_status != HighsStatus::Ok {
                    return return_status;
                }
            } else {
                i_col = i_x;
            }
            let v = determinate(value);
            store(&mut read_solution.col_dual, i_col, v, "H35: column index out of range");
        }
        if !read_solution_file_hash_keyword_int_line_ok(&mut hash, &mut keyword, &mut value_string, &mut num_col, &mut in_file) {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "readSolutionFile: Error reading line \"%s %s %s\"\n",
                &[Arg::S(&hash), Arg::S(&keyword), Arg::S(&value_string)],
            );
            return read_solution_file_return(HighsStatus::Ok, solution, basis, &read_solution, &read_basis, &mut in_file);
        }
        is_col = false;
        for i_x in 0..num_row {
            if !read_solution_file_id_double_line_ok(&mut name, &mut value, &mut in_file) {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "readSolutionFile: Error reading row dual line \"%s %g\"\n",
                    &[Arg::S(&name), Arg::F(determinate(value))],
                );
                return read_solution_file_error_return(&mut in_file);
            }
            if have_row_names {
                let return_status =
                    get_index_from_name(log_options, from_method, is_col, &name, &mut lp.row_hash_, &mut i_row, &lp.row_names_);
                if return_status != HighsStatus::Ok {
                    return return_status;
                }
            } else {
                i_row = i_x;
            }
            let v = determinate(value);
            store(&mut read_solution.row_dual, i_row, v, "H35: row index out of range");
        }
    }
    for _ in 0..3 {
        if !read_solution_file_ignore_line_ok(&mut in_file) {
            return read_solution_file_return(HighsStatus::Ok, solution, basis, &read_solution, &read_basis, &mut in_file);
        }
    }
    let basis_read_status = read_basis_stream(log_options, lp, &mut read_basis, &mut in_file);
    read_solution_file_return(basis_read_status, solution, basis, &read_solution, &read_basis, &mut in_file)
}

/// `readSolutionFileErrorReturn(in_file)`.
fn read_solution_file_error_return(in_file: &mut IStream) -> HighsStatus {
    in_file.close();
    HighsStatus::Error
}

/// `readSolutionFileReturn(status, solution, basis, read_solution,
/// read_basis, in_file)`.
fn read_solution_file_return(
    status: HighsStatus,
    solution: &mut HighsSolution,
    basis: &mut HighsBasis,
    read_solution: &HighsSolution,
    read_basis: &HighsBasis,
    in_file: &mut IStream,
) -> HighsStatus {
    in_file.close();
    if status != HighsStatus::Ok {
        return status;
    }
    *solution = read_solution.clone();
    *basis = read_basis.clone();
    HighsStatus::Ok
}

/// `readSolutionFileIgnoreLineOk(in_file)`.
fn read_solution_file_ignore_line_ok(in_file: &mut IStream) -> bool {
    if in_file.eof() {
        return false;
    }
    in_file.ignore(K_MAX_LINE_LENGTH, b'\n');
    true
}

/// `readSolutionFileKeywordLineOk(keyword, in_file)`.
fn read_solution_file_keyword_line_ok(keyword: &mut Vec<u8>, in_file: &mut IStream) -> bool {
    if in_file.eof() {
        return false;
    }
    in_file.read_string(keyword);
    true
}

/// `std::stoi` of a string that passed the legal-character check.
fn legal_integer(s: &[u8]) -> Option<HighsInt> {
    if strspn(s, K_LEGAL_INTEGER_CHARACTERS) < s.len() {
        return None;
    }
    Some(stoi(s) as HighsInt)
}

/// `readSolutionFileHashKeywordIntLineOk(hash, keyword, value_string,
/// value, in_file)`.
fn read_solution_file_hash_keyword_int_line_ok(
    hash: &mut Vec<u8>,
    keyword: &mut Vec<u8>,
    value_string: &mut Vec<u8>,
    value: &mut HighsInt,
    in_file: &mut IStream,
) -> bool {
    hash.clear();
    keyword.clear();
    value_string.clear();
    if in_file.eof() {
        return false;
    }
    in_file.read_string(hash);
    if hash != b"#" {
        return false;
    }
    if in_file.eof() {
        return false;
    }
    in_file.read_string(keyword);
    if in_file.eof() {
        return false;
    }
    in_file.read_string(value_string);
    match legal_integer(value_string) {
        None => false,
        Some(v) => {
            *value = v;
            true
        }
    }
}

/// `readSolutionFileColumnHeaderLineOk(hash, keyword, value_string, value,
/// qualifier_string, column_section_line_ss)`.
fn read_solution_file_column_header_line_ok(
    hash: &mut Vec<u8>,
    keyword: &mut Vec<u8>,
    value_string: &mut Vec<u8>,
    value: &mut HighsInt,
    qualifier_string: &mut Vec<u8>,
    ss: &mut IStream,
) -> bool {
    hash.clear();
    keyword.clear();
    value_string.clear();
    qualifier_string.clear();
    if ss.eof() {
        return false;
    }
    ss.read_string(hash);
    if hash != b"#" {
        return false;
    }
    if ss.eof() {
        return false;
    }
    ss.read_string(keyword);
    if ss.eof() {
        return false;
    }
    ss.read_string(value_string);
    match legal_integer(value_string) {
        None => return false,
        Some(v) => *value = v,
    }
    if !ss.eof() {
        ss.read_string(qualifier_string);
        tolower(qualifier_string);
        if qualifier_string != K_HIGHS_SPARSE_STRING.as_bytes() && qualifier_string != K_HIGHS_PARTIAL_STRING.as_bytes() {
            qualifier_string.clear();
        }
    }
    true
}

/// `readSolutionFileColumnLineOk(id, value, index, column_section_line_ss)`.
fn read_solution_file_column_line_ok(id: &mut Vec<u8>, value: &mut Option<f64>, index: &mut HighsInt, ss: &mut IStream) -> bool {
    if ss.eof() {
        return false;
    }
    ss.read_string(id);
    if ss.eof() {
        return false;
    }
    read_into(ss, value);
    *index = -1;
    if !ss.eof() {
        let mut index_string = Vec::new();
        ss.read_string(&mut index_string);
        match legal_integer(&index_string) {
            None => return false,
            Some(v) => *index = v,
        }
    }
    true
}

/// `readSolutionFileIdIgnoreLineOk(id, in_file)`.
fn read_solution_file_id_ignore_line_ok(id: &mut Vec<u8>, in_file: &mut IStream) -> bool {
    if in_file.eof() {
        return false;
    }
    in_file.read_string(id);
    in_file.ignore(K_MAX_LINE_LENGTH, b'\n');
    true
}

/// `readSolutionFileIdDoubleLineOk(id, value, in_file)`.
fn read_solution_file_id_double_line_ok(id: &mut Vec<u8>, value: &mut Option<f64>, in_file: &mut IStream) -> bool {
    if in_file.eof() {
        return false;
    }
    in_file.read_string(id);
    if in_file.eof() {
        return false;
    }
    read_into(in_file, value);
    true
}

/// `assessColPrimalSolution(assess_as_mip, options, primal, lower, upper,
/// type, col_infeasibility, integer_infeasibility)`: the bound and
/// integrality infeasibilities of a column value.
#[allow(clippy::too_many_arguments)]
pub fn assess_col_primal_solution(
    assess_as_mip: bool,
    options: &HighsOptions,
    primal: f64,
    lower: f64,
    upper: f64,
    type_: HighsVarType,
    col_infeasibility: &mut f64,
    integer_infeasibility: &mut f64,
) {
    let tol = if assess_as_mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
    *col_infeasibility = 0.0;
    if primal < lower - tol {
        *col_infeasibility = lower - primal;
    } else if primal > upper + tol {
        *col_infeasibility = primal - upper;
    }
    *integer_infeasibility = 0.0;
    if assess_as_mip {
        if type_ == HighsVarType::Integer || type_ == HighsVarType::SemiInteger {
            *integer_infeasibility = crate::util::highs_utils::fractionality(primal).0;
            if *integer_infeasibility <= options.mip_feasibility_tolerance {
                *integer_infeasibility = 0.0;
            }
        }
        if *col_infeasibility > 0.0 && (type_ == HighsVarType::SemiContinuous || type_ == HighsVarType::SemiInteger) {
            if primal.abs() <= options.mip_feasibility_tolerance {
                *col_infeasibility = 0.0;
            }
            if *col_infeasibility != 0.0 && primal < upper {
                *integer_infeasibility = crate::cxx::max(*col_infeasibility, *integer_infeasibility);
            }
        }
    }
}

/// `assessLpPrimalSolution(message, options, lp, solution, valid, integral,
/// feasible)`: bound, integrality and row infeasibilities of a primal
/// solution, and the residuals of its row values, with a report.
pub fn assess_lp_primal_solution(
    message: &[u8],
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    valid: &mut bool,
    integral: &mut bool,
    feasible: &mut bool,
) -> HighsStatus {
    *valid = false;
    *integral = false;
    *feasible = false;
    let lo = &options.log_options;
    let mut num_col_infeasibilities: HighsInt = 0;
    let mut max_col_infeasibility = 0.0;
    let mut sum_col_infeasibilities = 0.0;
    let mut num_integer_infeasibilities: HighsInt = 0;
    let mut max_integer_infeasibility = 0.0;
    let mut sum_integer_infeasibilities = 0.0;
    let mut num_row_infeasibilities: HighsInt = 0;
    let mut max_row_infeasibility = 0.0;
    let mut sum_row_infeasibilities = 0.0;
    let mut num_row_residuals: HighsInt = 0;
    let mut max_row_residual = 0.0;
    let mut sum_row_residuals = 0.0;
    let row_residual_tolerance = options.primal_feasibility_tolerance;
    let assess_as_mip = lp.is_mip() && !options.solve_relaxation;
    let tol = if assess_as_mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
    let mut logged_header = false;
    // `warning` and `feasible` as the header is logged.
    let log_header = |logged_header: &mut bool, warning: bool, feasible: bool| {
        if *logged_header {
            return;
        }
        highs_log_user(
            lo,
            if warning { HighsLogType::Warning } else { HighsLogType::Info },
            "%sAssessing feasibility of %s of %.4g%s\n",
            &[
                Arg::S(message),
                Arg::S(if assess_as_mip {
                    b"MIP solution using primal feasibility and integrality tolerances"
                } else {
                    b"LP solution using primal feasibility tolerance"
                }),
                Arg::F(tol),
                Arg::S(if feasible { b": feasible" } else { b"" }),
            ],
        );
        *logged_header = true;
    };
    let mut row_value = vec![0.0; lp.num_row_ as usize];
    let have_integrality = !lp.integrality_.is_empty();
    if !solution.value_valid {
        return HighsStatus::Error;
    }
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    let name_of = |names: &[Vec<u8>], have: bool, i: usize| -> Vec<u8> {
        if have {
            let mut s = b" (".to_vec();
            s.extend_from_slice(&names[i]);
            s.push(b')');
            s
        } else {
            Vec::new()
        }
    };
    for i_col in 0..lp.num_col_ as usize {
        let name_string = name_of(&lp.col_names_, have_col_names, i_col);
        let primal = solution.col_value[i_col];
        let lower = lp.col_lower_[i_col];
        let upper = lp.col_upper_[i_col];
        let type_ = if have_integrality { lp.integrality_[i_col] } else { HighsVarType::Continuous };
        let mut col_infeasibility = 0.0;
        let mut integer_infeasibility = 0.0;
        assess_col_primal_solution(
            assess_as_mip,
            options,
            primal,
            lower,
            upper,
            type_,
            &mut col_infeasibility,
            &mut integer_infeasibility,
        );
        if col_infeasibility > 0.0 {
            if col_infeasibility > tol {
                if col_infeasibility > 2.0 * max_col_infeasibility {
                    log_header(&mut logged_header, true, false);
                    highs_log_user(
                        lo,
                        HighsLogType::Warning,
                        "Col %6d%s has         infeasibility of %11.4g from [lower, value, upper] = [%15.8g; %15.8g; %15.8g]\n",
                        &[int(i_col as HighsInt), Arg::S(&name_string), Arg::F(col_infeasibility), Arg::F(lower), Arg::F(primal), Arg::F(upper)],
                    );
                }
                num_col_infeasibilities += 1;
            }
            max_col_infeasibility = crate::cxx::max(col_infeasibility, max_col_infeasibility);
            sum_col_infeasibilities += col_infeasibility;
        }
        if integer_infeasibility > 0.0 {
            if integer_infeasibility > options.mip_feasibility_tolerance {
                if integer_infeasibility > 2.0 * max_integer_infeasibility {
                    log_header(&mut logged_header, true, false);
                    highs_log_user(
                        lo,
                        HighsLogType::Warning,
                        "Col %6d%s has integer infeasibility of %11.4g\n",
                        &[int(i_col as HighsInt), Arg::S(&name_string), Arg::F(integer_infeasibility)],
                    );
                }
                num_integer_infeasibilities += 1;
            }
            max_integer_infeasibility = crate::cxx::max(integer_infeasibility, max_integer_infeasibility);
            sum_integer_infeasibilities += integer_infeasibility;
        }
    }
    let return_status = calculate_row_values_quad(lp, &solution.col_value, &mut row_value, -1);
    if return_status != HighsStatus::Ok {
        return return_status;
    }
    let have_row_names = lp.row_names_.len() >= lp.num_row_ as usize;
    for i_row in 0..lp.num_row_ as usize {
        let primal = solution.row_value[i_row];
        let lower = lp.row_lower_[i_row];
        let upper = lp.row_upper_[i_row];
        let name_string = name_of(&lp.row_names_, have_row_names, i_row);
        let mut row_infeasibility = 0.0;
        if primal < lower - tol {
            row_infeasibility = lower - primal;
        } else if primal > upper + tol {
            row_infeasibility = primal - upper;
        }
        if row_infeasibility > 0.0 {
            if row_infeasibility > tol {
                if row_infeasibility > 2.0 * max_row_infeasibility {
                    log_header(&mut logged_header, true, false);
                    highs_log_user(
                        lo,
                        HighsLogType::Warning,
                        "Row %6d%s has         infeasibility of %11.4g from [lower, value, upper] = [%15.8g; %15.8g; %15.8g]\n",
                        &[int(i_row as HighsInt), Arg::S(&name_string), Arg::F(row_infeasibility), Arg::F(lower), Arg::F(primal), Arg::F(upper)],
                    );
                }
                num_row_infeasibilities += 1;
            }
            max_row_infeasibility = crate::cxx::max(row_infeasibility, max_row_infeasibility);
            sum_row_infeasibilities += row_infeasibility;
        }
        let mut row_residual = (primal - row_value[i_row]).abs();
        if row_residual > row_residual_tolerance {
            if row_residual > 2.0 * max_row_residual {
                log_header(&mut logged_header, true, false);
                highs_log_user(
                    lo,
                    HighsLogType::Warning,
                    "Row %6d%s has         residual      of %11.4g\n",
                    &[int(i_row as HighsInt), Arg::S(&name_string), Arg::F(row_residual)],
                );
            }
            num_row_residuals += 1;
        } else {
            row_residual = 0.0;
        }
        max_row_residual = crate::cxx::max(row_residual, max_row_residual);
        sum_row_residuals += row_residual;
    }
    *valid = num_row_residuals == 0;
    *integral = *valid && num_integer_infeasibilities == 0;
    *feasible = *valid && num_col_infeasibilities == 0 && num_integer_infeasibilities == 0 && num_row_infeasibilities == 0;
    let warning = !(*integral && *feasible);
    if !warning {
        log_header(&mut logged_header, warning, *feasible);
        return HighsStatus::Ok;
    }
    let w = HighsLogType::Warning;
    highs_log_user(lo, w, "Solution has               num          max          sum\n", &[]);
    if num_col_infeasibilities > 0 {
        highs_log_user(
            lo,
            w,
            "Col     infeasibilities %6d  %11.4g  %11.4g\n",
            &[int(num_col_infeasibilities), Arg::F(max_col_infeasibility), Arg::F(sum_col_infeasibilities)],
        );
    }
    if lp.is_mip() && num_integer_infeasibilities > 0 {
        highs_log_user(
            lo,
            w,
            "Integer infeasibilities %6d  %11.4g  %11.4g\n",
            &[int(num_integer_infeasibilities), Arg::F(max_integer_infeasibility), Arg::F(sum_integer_infeasibilities)],
        );
    }
    if num_row_infeasibilities > 0 {
        highs_log_user(
            lo,
            w,
            "Row     infeasibilities %6d  %11.4g  %11.4g\n",
            &[int(num_row_infeasibilities), Arg::F(max_row_infeasibility), Arg::F(sum_row_infeasibilities)],
        );
    }
    if num_row_residuals > 0 {
        highs_log_user(
            lo,
            w,
            "Row     residuals       %6d  %11.4g  %11.4g\n",
            &[int(num_row_residuals), Arg::F(max_row_residual), Arg::F(sum_row_residuals)],
        );
    }
    HighsStatus::Warning
}

/// `writeBasisFile(file, options, lp, basis)`. Domain: a valid basis needs
/// status vectors and names of the LP's dimensions.
pub fn write_basis_file(file: Option<&LogStream>, options: &HighsOptions, lp: &HighsLp, basis: &HighsBasis) {
    let lo = &options.log_options;
    highs_fprintf_string(file, lo, &highs_format_to_string("HiGHS_basis_file %s\n", &[Arg::S(K_HIGHS_BASIS_FILE_V2.as_bytes())]));
    if !basis.valid {
        highs_fprintf_string(file, lo, &highs_format_to_string("None\n", &[]));
        return;
    }
    highs_fprintf_string(file, lo, &highs_format_to_string("Valid\n", &[]));
    highs_fprintf_string(file, lo, &highs_format_to_string("# Columns %d\n", &[int(lp.num_col_)]));
    for i_col in 0..lp.num_col_ as usize {
        let line = highs_format_to_string("%s %d\n", &[Arg::S(&lp.col_names_[i_col]), Arg::I(basis.col_status[i_col] as i64)]);
        highs_fprintf_string(file, lo, &line);
    }
    highs_fprintf_string(file, lo, &highs_format_to_string("# Rows %d\n", &[int(lp.num_row_)]));
    for i_row in 0..lp.num_row_ as usize {
        let line = highs_format_to_string("%s %d\n", &[Arg::S(&lp.row_names_[i_row]), Arg::I(basis.row_status[i_row] as i64)]);
        highs_fprintf_string(file, lo, &line);
    }
}

/// `getIndexFromName(log_options, from_method, is_column, name, name_hash,
/// index, names)`: the index of a unique name; a hash that has gone stale
/// is formed again.
pub fn get_index_from_name(
    log_options: &HighsLogOptions,
    from_method: &[u8],
    is_column: bool,
    name: &[u8],
    name_hash: &mut HighsNameHash,
    index: &mut HighsInt,
    names: &[Vec<u8>],
) -> HighsStatus {
    let name_is_unique = |name_hash: &HighsNameHash, index: &mut HighsInt| -> bool {
        let what: &[u8] = if is_column { b"column" } else { b"row" };
        match name_hash.name2index.get(name) {
            None => {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "%s: %s name \"%s\" is not found\n",
                    &[Arg::S(from_method), Arg::S(what), Arg::S(name)],
                );
                false
            }
            Some(&v) if v < 0 => {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "%s: %s name \"%s\" is duplicated\n",
                    &[Arg::S(from_method), Arg::S(what), Arg::S(name)],
                );
                false
            }
            Some(&v) => {
                *index = v as HighsInt;
                true
            }
        }
    };
    if !name_is_unique(name_hash, index) {
        return HighsStatus::Error;
    }
    let differs = match names.get(*index as usize) {
        Some(n) => n.as_slice() != name,
        None => {
            ub::note("H35: getIndexFromName reads past the names");
            true
        }
    };
    if differs {
        name_hash.form(names);
        if !name_is_unique(name_hash, index) {
            return HighsStatus::Error;
        }
        if names[*index as usize].as_slice() != name {
            return HighsStatus::Error;
        }
    }
    HighsStatus::Ok
}

/// `readBasisFile(log_options, lp, basis, filename)`.
pub fn read_basis_file(log_options: &HighsLogOptions, lp: &mut HighsLp, basis: &mut HighsBasis, filename: &[u8]) -> HighsStatus {
    let mut in_file = IStream::open(filename);
    if !in_file.fail() {
        let return_status = read_basis_stream(log_options, lp, basis, &mut in_file);
        in_file.close();
        return_status
    } else {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            "readBasisFile: Cannot open readable file \"%s\"\n",
            &[Arg::S(filename)],
        );
        HighsStatus::Error
    }
}

/// `HighsBasisStatus(int_status)`: the original's enumeration is a
/// `uint8_t`, so the value is taken modulo 256; values above 4 cannot be
/// represented in the port (H36), which uses `Nonbasic` for them.
fn basis_status_of(int_status: Option<HighsInt>) -> HighsBasisStatus {
    let v = int_status.unwrap_or_else(|| {
        ub::note("H35: an unassigned basis status of readBasisStream is read");
        0
    }) as u8;
    match v {
        0 => HighsBasisStatus::Lower,
        1 => HighsBasisStatus::Basic,
        2 => HighsBasisStatus::Upper,
        3 => HighsBasisStatus::Zero,
        4 => HighsBasisStatus::Nonbasic,
        _ => {
            ub::note("H36: a basis status above 4 is not representable in the port");
            HighsBasisStatus::Nonbasic
        }
    }
}

/// `in_file >> v` for an unassigned `HighsInt` of the original.
fn read_int_into(in_file: &mut IStream, v: &mut Option<HighsInt>) {
    if let Some(x) = in_file.extract_highs_int() {
        *v = Some(x);
    }
}

/// `readBasisStream(log_options, lp, basis, in_file)`: reads a basis (file
/// format v1 or v2) into status vectors of the basis's own dimensions.
pub fn read_basis_stream(log_options: &HighsLogOptions, lp: &mut HighsLp, basis: &mut HighsBasis, in_file: &mut IStream) -> HighsStatus {
    let mut return_status = HighsStatus::Ok;
    let from_method: &[u8] = b"readBasisStream";
    let mut string_highs = Vec::new();
    let mut string_version = Vec::new();
    in_file.read_string(&mut string_highs).read_string(&mut string_version);
    let v1 = string_version == K_HIGHS_BASIS_FILE_V1.as_bytes();
    let v2 = string_version == K_HIGHS_BASIS_FILE_V2.as_bytes();
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    let have_row_names = lp.row_names_.len() == lp.num_row_ as usize;
    if have_col_names && lp.col_hash_.size() == 0 {
        lp.col_hash_.form(&lp.col_names_);
    }
    if have_row_names && lp.row_hash_.size() == 0 {
        lp.row_hash_.form(&lp.row_names_);
    }
    if !(v1 || v2) {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            "readBasisFile: Cannot read basis file for HiGHS %s\n",
            &[Arg::S(&string_version)],
        );
        return HighsStatus::Error;
    }
    if v1 {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "readBasisFile: Basis file format %s is deprecated\n",
            &[Arg::S(K_HIGHS_BASIS_FILE_V1.as_bytes())],
        );
        return_status = HighsStatus::Warning;
    }
    let mut keyword = Vec::new();
    in_file.read_string(&mut keyword);
    if keyword == b"None" {
        basis.valid = false;
        return return_status;
    }
    let basis_num_col = basis.col_status.len() as HighsInt;
    let basis_num_row = basis.row_status.len() as HighsInt;
    let mut int_status: Option<HighsInt> = None;
    let mut name: Vec<u8> = Vec::new();
    let mut num_col: Option<HighsInt> = None;
    let mut num_row: Option<HighsInt> = None;
    in_file.read_string(&mut keyword).read_string(&mut keyword);
    read_int_into(in_file, &mut num_col);
    let num_col = num_col.unwrap_or_else(|| {
        ub::note("H35: an unassigned column count of readBasisStream is read");
        0
    });
    if num_col != basis_num_col {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            &hf("readBasisFile: Basis file is for %{H} columns, not %{H}\n"),
            &[hi(num_col), hi(basis_num_col)],
        );
        return HighsStatus::Error;
    }
    let mut is_column = true;
    if v1 {
        for i_col in 0..num_col {
            read_int_into(in_file, &mut int_status);
            basis.col_status[i_col as usize] = basis_status_of(int_status);
        }
    } else {
        let mut i_col: HighsInt = 0;
        for i_x in 0..num_col {
            in_file.read_string(&mut name);
            read_int_into(in_file, &mut int_status);
            if have_col_names {
                let call_status =
                    get_index_from_name(log_options, from_method, is_column, &name, &mut lp.col_hash_, &mut i_col, &lp.col_names_);
                if call_status != HighsStatus::Ok {
                    return call_status;
                }
            } else {
                i_col = i_x;
            }
            let s = basis_status_of(int_status);
            store(&mut basis.col_status, i_col, s, "H35: basis column index out of range");
        }
    }
    in_file.read_string(&mut keyword).read_string(&mut keyword);
    read_int_into(in_file, &mut num_row);
    let num_row = num_row.unwrap_or_else(|| {
        ub::note("H35: an unassigned row count of readBasisStream is read");
        0
    });
    if num_row != basis_num_row {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            &hf("readBasisFile: Basis file is for %{H} rows, not %{H}\n"),
            &[hi(num_row), hi(basis_num_row)],
        );
        return HighsStatus::Error;
    }
    is_column = false;
    if v1 {
        for i_row in 0..num_row {
            read_int_into(in_file, &mut int_status);
            basis.row_status[i_row as usize] = basis_status_of(int_status);
        }
    } else {
        let mut i_row: HighsInt = 0;
        for i_x in 0..num_row {
            in_file.read_string(&mut name);
            read_int_into(in_file, &mut int_status);
            if have_row_names {
                let call_status =
                    get_index_from_name(log_options, from_method, is_column, &name, &mut lp.row_hash_, &mut i_row, &lp.row_names_);
                if call_status != HighsStatus::Ok {
                    return call_status;
                }
            } else {
                i_row = i_x;
            }
            let s = basis_status_of(int_status);
            store(&mut basis.row_status, i_row, s, "H35: basis row index out of range");
        }
    }
    return_status
}

/// `calculateColDualsQuad(lp, solution)`: column duals `c + A^T y` summed
/// in double-double arithmetic. Domain: row indices in range.
pub fn calculate_col_duals_quad(lp: &HighsLp, solution: &mut HighsSolution) -> HighsStatus {
    let correct_size = solution.row_dual.len() as i32 == lp.num_row_ as i32;
    let is_colwise = lp.a_matrix_.is_colwise();
    if !correct_size || !is_colwise {
        return HighsStatus::Error;
    }
    let m = &lp.a_matrix_;
    let mut col_dual_quad = vec![HighsCDouble::from(0.0); lp.num_col_ as usize];
    for col in 0..lp.num_col_ as usize {
        for i in m.start_[col] as usize..m.start_[col + 1] as usize {
            let row = m.index_[i] as usize;
            col_dual_quad[col] += HighsCDouble::from(solution.row_dual[row]) * m.value_[i];
        }
        col_dual_quad[col] += lp.col_cost_[col];
    }
    solution.col_dual.resize(lp.num_col_ as usize, 0.0);
    for (d, q) in solution.col_dual.iter_mut().zip(col_dual_quad) {
        *d = f64::from(q);
    }
    HighsStatus::Ok
}

/// `calculateRowValuesQuad(lp, col_value, row_value, report_row)`: row
/// values `A x` summed in double-double arithmetic; the contributions to
/// `report_row` are printed. Domain: row indices in range.
pub fn calculate_row_values_quad(lp: &HighsLp, col_value: &[f64], row_value: &mut Vec<f64>, report_row: HighsInt) -> HighsStatus {
    let correct_size = col_value.len() as i32 == lp.num_col_ as i32;
    let is_colwise = lp.a_matrix_.is_colwise();
    if !correct_size || !is_colwise {
        return HighsStatus::Error;
    }
    let m = &lp.a_matrix_;
    let mut row_value_quad = vec![HighsCDouble::from(0.0); lp.num_row_ as usize];
    for col in 0..lp.num_col_ as usize {
        for i in m.start_[col] as usize..m.start_[col + 1] as usize {
            let row = m.index_[i];
            row_value_quad[row as usize] += HighsCDouble::from(col_value[col]) * m.value_[i];
            if row == report_row {
                crate::cxx::printf::printf(
                    "calculateRowValuesQuad: Row %d becomes %g due to contribution of .col_value[%d] = %g\n",
                    &[int(row), Arg::F(f64::from(row_value_quad[row as usize])), int(col as HighsInt), Arg::F(col_value[col])],
                );
            }
        }
    }
    row_value.resize(lp.num_row_ as usize, 0.0);
    for (v, q) in row_value.iter_mut().zip(row_value_quad) {
        *v = f64::from(q);
    }
    HighsStatus::Ok
}

/// `calculateRowValuesQuad(lp, solution, report_row)`.
pub fn calculate_row_values_quad_solution(lp: &HighsLp, solution: &mut HighsSolution, report_row: HighsInt) -> HighsStatus {
    calculate_row_values_quad(lp, &solution.col_value, &mut solution.row_value, report_row)
}

/// `reportPresolveReductions(log_options, presolve_status, lp,
/// presolved_lp)`.
pub fn report_presolve_reductions(
    log_options: &HighsLogOptions,
    presolve_status: HighsPresolveStatus,
    lp: &HighsLp,
    presolved_lp: &HighsLp,
) {
    let num_col_from = lp.num_col_;
    let num_row_from = lp.num_row_;
    let num_nz_from = lp.num_nz();
    let (num_col_to, num_row_to, num_nz_to, message): (HighsInt, HighsInt, HighsInt, &[u8]) = match presolve_status {
        HighsPresolveStatus::NotPresolved | HighsPresolveStatus::Infeasible | HighsPresolveStatus::UnboundedOrInfeasible => return,
        HighsPresolveStatus::NotReduced => (num_col_from, num_row_from, num_nz_from, b"- Not reduced"),
        HighsPresolveStatus::Reduced | HighsPresolveStatus::Timeout => (
            presolved_lp.num_col_,
            presolved_lp.num_row_,
            presolved_lp.num_nz(),
            if presolve_status == HighsPresolveStatus::Timeout { b"- Timeout" } else { b"" },
        ),
        HighsPresolveStatus::ReducedToEmpty => (0, 0, 0, b"- Reduced to empty"),
        _ => return,
    };
    let mut nz_sign_char = b'-';
    let mut delta_nz = num_nz_from.wrapping_sub(num_nz_to);
    if num_nz_to > num_nz_from {
        delta_nz = delta_nz.wrapping_neg();
        nz_sign_char = b'+';
    }
    highs_log_user(
        log_options,
        HighsLogType::Info,
        &hf("Presolve reductions: rows %{H}(-%{H}); columns %{H}(-%{H}); nonzeros %{H}(%c%{H}) %s\n"),
        &[
            hi(num_row_to),
            hi(num_row_from.wrapping_sub(num_row_to)),
            hi(num_col_to),
            hi(num_col_from.wrapping_sub(num_col_to)),
            hi(num_nz_to),
            Arg::C(nz_sign_char),
            hi(delta_nz),
            Arg::S(message),
        ],
    );
}

/// `isLessInfeasibleDSECandidate(log_options, lp)`: all entries of
/// magnitude one and short columns.
pub fn is_less_infeasible_dse_candidate(log_options: &HighsLogOptions, lp: &HighsLp) -> bool {
    let mut max_col_num_en: HighsInt = -1;
    let max_allowed_col_num_en: HighsInt = 24;
    let max_assess_col_num_en = crate::cxx::max(9 as HighsInt, max_allowed_col_num_en);
    let max_average_col_num_en: HighsInt = 6;
    let mut col_length_k: Vec<HighsInt> = vec![0; 1 + max_assess_col_num_en as usize];
    let mut li_dse_candidate = true;
    let m = &lp.a_matrix_;
    for col in 0..lp.num_col_ as usize {
        let col_num_en = m.start_[col + 1] - m.start_[col];
        max_col_num_en = crate::cxx::max(col_num_en, max_col_num_en);
        if col_num_en > max_assess_col_num_en {
            return false;
        }
        col_length_k[col_num_en as usize] += 1;
        for en in m.start_[col] as usize..m.start_[col + 1] as usize {
            if m.value_[en].abs() != 1.0 {
                return false;
            }
        }
    }
    let mut average_col_num_en = m.start_[lp.num_col_ as usize] as f64;
    average_col_num_en /= lp.num_col_ as f64;
    li_dse_candidate = li_dse_candidate && average_col_num_en <= max_average_col_num_en as f64;
    highs_log_dev(
        log_options,
        HighsLogType::Info,
        &hf("LP %s has all |entries|=1; max column count = %{H} (limit %{H}); average column count = %0.2g (limit %{H}): LP %s a candidate for LiDSE\n"),
        &[
            Arg::S(&lp.model_name_),
            hi(max_col_num_en),
            hi(max_allowed_col_num_en),
            Arg::F(average_col_num_en),
            hi(max_average_col_num_en),
            Arg::S(if li_dse_candidate { b"is" } else { b"is not" }),
        ],
    );
    li_dse_candidate
}

/// `withoutSemiVariables(lp, solution, mip_feasibility_tolerance)`: each
/// semi-variable gets a binary column and two rows; the solution, if
/// valid, is extended to match. Domain: integrality of the LP's width, a
/// column-wise matrix, and a valid solution of the LP's dimensions.
pub fn without_semi_variables(lp_: &HighsLp, solution: &mut HighsSolution, mip_feasibility_tolerance: f64) -> HighsLp {
    let mut lp = lp_.clone();
    let mut num_col = lp.num_col_;
    let num_row = lp.num_row_;
    let is_semi = |t: HighsVarType| t == HighsVarType::SemiContinuous || t == HighsVarType::SemiInteger;
    let num_semi_variables = (0..num_col as usize).filter(|&c| is_semi(lp.integrality_[c])).count() as HighsInt;
    {
        let integrality = lp.integrality_.clone();
        let m = &mut lp.a_matrix_;
        let num_nz = m.start_[num_col as usize];
        let new_num_nz = num_nz + 2 * num_semi_variables;
        let mut new_el = new_num_nz;
        m.index_.resize(new_num_nz as usize, 0);
        m.value_.resize(new_num_nz as usize, 0.0);
        let mut i_col = num_col - 1;
        while i_col >= 0 {
            let c = i_col as usize;
            let from_el = m.start_[c + 1] - 1;
            m.start_[c + 1] = new_el;
            if is_semi(integrality[c]) {
                new_el -= 2;
            }
            let mut i_el = from_el;
            while i_el >= m.start_[c] {
                new_el -= 1;
                m.index_[new_el as usize] = m.index_[i_el as usize];
                m.value_[new_el as usize] = m.value_[i_el as usize];
                i_el -= 1;
            }
            i_col -= 1;
        }
        let mut row_num = num_row;
        for c in 0..num_col as usize {
            if is_semi(integrality[c]) {
                let i_el = (m.start_[c + 1] - 2) as usize;
                m.index_[i_el] = row_num;
                row_num += 1;
                m.value_[i_el] = 1.0;
                m.index_[i_el + 1] = row_num;
                row_num += 1;
                m.value_[i_el + 1] = 1.0;
            }
        }
    }
    let mut row_num = num_row;
    let mut semi_col_num: HighsInt = 0;
    let mut semi_row_num: HighsInt = 0;
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    let have_row_names = lp.row_names_.len() == lp.num_row_ as usize;
    let have_solution = solution.value_valid;
    if have_solution {
        for _ in 0..2 * num_semi_variables {
            solution.row_value.push(0.0);
        }
    }
    for c in 0..num_col as usize {
        if !is_semi(lp.integrality_[c]) {
            continue;
        }
        let semi_lower_bound = lp.col_lower_[c];
        let semi_upper_bound = lp.col_upper_[c];
        lp.col_cost_.push(0.0);
        lp.col_lower_.push(0.0);
        lp.col_upper_.push(1.0);
        lp.row_lower_.push(0.0);
        lp.row_upper_.push(K_HIGHS_INF);
        if have_col_names {
            lp.col_names_.push(format!("semi_binary_{semi_col_num}").into_bytes());
            semi_col_num += 1;
        }
        if have_row_names {
            lp.row_names_.push(format!("semi_lb_{semi_row_num}").into_bytes());
        }
        lp.a_matrix_.index_.push(row_num);
        row_num += 1;
        lp.a_matrix_.value_.push(-semi_lower_bound);
        if have_solution {
            let prev_primal = solution.col_value[c];
            if solution.col_value[c] <= mip_feasibility_tolerance {
                solution.col_value[c] = 0.0;
                solution.col_value.push(0.0);
            } else {
                solution.col_value[c] = crate::cxx::max(semi_lower_bound, solution.col_value[c]);
                solution.col_value.push(1.0);
            }
            let dl_primal = solution.col_value[c] - prev_primal;
            if dl_primal != 0.0 {
                let m = &lp.a_matrix_;
                for i_el in m.start_[c] as usize..m.start_[c + 1] as usize {
                    solution.row_value[m.index_[i_el] as usize] += dl_primal * m.value_[i_el];
                }
            }
            let new_col = lp.col_cost_.len() - 1;
            let binary_value = solution.col_value[new_col];
            solution.row_value[(row_num - 1) as usize] = solution.col_value[c] - semi_lower_bound * binary_value;
            solution.row_value[row_num as usize] = solution.col_value[c] - semi_upper_bound * binary_value;
        }
        lp.row_lower_.push(-K_HIGHS_INF);
        lp.row_upper_.push(0.0);
        if have_row_names {
            lp.row_names_.push(format!("semi_ub_{semi_row_num}").into_bytes());
            semi_row_num += 1;
        }
        lp.a_matrix_.index_.push(row_num);
        row_num += 1;
        lp.a_matrix_.value_.push(-semi_upper_bound);
        let len = lp.a_matrix_.index_.len() as HighsInt;
        lp.a_matrix_.start_.push(len);
        lp.integrality_.push(HighsVarType::Integer);
        if lp.integrality_[c] == HighsVarType::SemiContinuous {
            lp.integrality_[c] = HighsVarType::Continuous;
        } else if lp.integrality_[c] == HighsVarType::SemiInteger {
            lp.integrality_[c] = HighsVarType::Integer;
        }
        lp.col_lower_[c] = 0.0;
    }
    num_col += num_semi_variables;
    let _ = num_col;
    lp.num_col_ += num_semi_variables;
    lp.num_row_ += 2 * num_semi_variables;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.mods_.clear();
    lp
}

/// `removeRowsOfCountOne(log_options, lp)`: rows with one entry become
/// bounds on their column. Domain: a valid column-wise LP.
pub fn remove_rows_of_count_one(log_options: &HighsLogOptions, lp: &mut HighsLp) {
    let have_name = !lp.row_names_.is_empty();
    let nc = lp.num_col_ as usize;
    let mut num_nz = lp.a_matrix_.start_[nc];
    let mut num_row_count_1: HighsInt = 0;
    let mut ar_count: Vec<HighsInt> = vec![0; lp.num_row_ as usize];
    {
        let m = &lp.a_matrix_;
        for c in 0..nc {
            for el in m.start_[c] as usize..m.start_[c + 1] as usize {
                ar_count[m.index_[el] as usize] += 1;
            }
        }
    }
    let mut ar_start: Vec<HighsInt> = vec![0];
    for r in 0..lp.num_row_ as usize {
        ar_start.push(ar_start[r] + ar_count[r]);
        ar_count[r] = ar_start[r];
    }
    let mut ar_index: Vec<HighsInt> = vec![0; num_nz as usize];
    let mut ar_value: Vec<f64> = vec![0.0; num_nz as usize];
    {
        let m = &lp.a_matrix_;
        for c in 0..nc {
            for el in m.start_[c] as usize..m.start_[c + 1] as usize {
                let r = m.index_[el] as usize;
                ar_index[ar_count[r] as usize] = c as HighsInt;
                ar_value[ar_count[r] as usize] = m.value_[el];
                ar_count[r] += 1;
            }
        }
    }
    let mut new_row: usize = 0;
    let mut new_el: HighsInt = 0;
    for r in 0..lp.num_row_ as usize {
        let row_count = ar_start[r + 1] - ar_start[r];
        if row_count == 1 {
            let c = ar_index[ar_start[r] as usize] as usize;
            let value = ar_value[ar_start[r] as usize];
            if value > 0.0 {
                if lp.row_lower_[r] > -K_HIGHS_INF {
                    lp.col_lower_[c] = crate::cxx::max(lp.row_lower_[r] / value, lp.col_lower_[c]);
                }
                if lp.row_upper_[r] < K_HIGHS_INF {
                    lp.col_upper_[c] = crate::cxx::min(lp.row_upper_[r] / value, lp.col_upper_[c]);
                }
            } else {
                if lp.row_lower_[r] > -K_HIGHS_INF {
                    lp.col_upper_[c] = crate::cxx::min(lp.row_lower_[r] / value, lp.col_upper_[c]);
                }
                if lp.row_upper_[r] < K_HIGHS_INF {
                    lp.col_lower_[c] = crate::cxx::max(lp.row_upper_[r] / value, lp.col_lower_[c]);
                }
            }
            num_row_count_1 += 1;
            continue;
        }
        lp.row_lower_[new_row] = lp.row_lower_[r];
        lp.row_upper_[new_row] = lp.row_upper_[r];
        if have_name {
            lp.row_names_[new_row] = lp.row_names_[r].clone();
        }
        ar_start[new_row] = new_el;
        for el in ar_start[r] as usize..ar_start[r + 1] as usize {
            ar_index[new_el as usize] = ar_index[el];
            ar_value[new_el as usize] = ar_value[el];
            new_el += 1;
        }
        new_row += 1;
    }
    ar_start[new_row] = new_el;
    lp.num_row_ = new_row as HighsInt;
    lp.row_lower_.resize(new_row, 0.0);
    lp.row_upper_.resize(new_row, 0.0);
    if have_name {
        lp.row_names_.resize(new_row, Vec::new());
    }
    num_nz = ar_start[new_row];
    let mut a_count: Vec<HighsInt> = vec![0; nc];
    for r in 0..new_row {
        for el in ar_start[r] as usize..ar_start[r + 1] as usize {
            a_count[ar_index[el] as usize] += 1;
        }
    }
    let m = &mut lp.a_matrix_;
    m.start_[0] = 0;
    for c in 0..nc {
        m.start_[c + 1] = m.start_[c] + a_count[c];
        a_count[c] = m.start_[c];
    }
    m.index_.resize(num_nz as usize, 0);
    m.value_.resize(num_nz as usize, 0.0);
    for r in 0..new_row {
        for el in ar_start[r] as usize..ar_start[r + 1] as usize {
            let c = ar_index[el] as usize;
            m.index_[a_count[c] as usize] = r as HighsInt;
            m.value_[a_count[c] as usize] = ar_value[el];
            a_count[c] += 1;
        }
    }
    highs_log_user(log_options, HighsLogType::Warning, "Removed %d rows of count 1\n", &[int(num_row_count_1)]);
}

/// The outputs of `getSubVectors` and `getSubVectorsTranspose`; `None` is a
/// null pointer.
#[derive(Default)]
pub struct SubVectorsOut<'a> {
    pub data0: Option<&'a mut [f64]>,
    pub data1: Option<&'a mut [f64]>,
    pub data2: Option<&'a mut [f64]>,
    pub matrix_start: Option<&'a mut [HighsInt]>,
    pub matrix_index: Option<&'a mut [HighsInt]>,
    pub matrix_value: Option<&'a mut [f64]>,
}

/// `getSubVectors(index_collection, data_dim, data0, data1, data2, matrix,
/// num_sub_vector, sub_vector_data0..2, sub_matrix_num_nz,
/// sub_matrix_start, sub_matrix_index, sub_matrix_value)`: the vectors of
/// the collection, with their slices of the matrix. Domain: an output
/// array only where its data array is given.
#[allow(clippy::too_many_arguments)]
pub fn get_sub_vectors(
    index_collection: &HighsIndexCollection,
    data_dim: HighsInt,
    data0: Option<&[f64]>,
    data1: Option<&[f64]>,
    data2: Option<&[f64]>,
    matrix: &HighsSparseMatrix,
    num_sub_vector: &mut HighsInt,
    out: &mut SubVectorsOut,
    sub_matrix_num_nz: &mut HighsInt,
) {
    let (from_k, to_k) = limits(index_collection);
    let (mut out_from, mut out_to, mut in_from, mut in_to) = (0, 0, 0, -1);
    let mut current_set_entry: HighsInt = 0;
    *num_sub_vector = 0;
    *sub_matrix_num_nz = 0;
    for _k in from_k..=to_k {
        update_out_in_index(index_collection, &mut out_from, &mut out_to, &mut in_from, &mut in_to, &mut current_set_entry);
        for v in out_from..=out_to {
            let (n, vi) = (*num_sub_vector as usize, v as usize);
            if let Some(s) = out.data0.as_deref_mut() {
                s[n] = data0.unwrap()[vi];
            }
            if let Some(s) = out.data1.as_deref_mut() {
                s[n] = data1.unwrap()[vi];
            }
            if let Some(s) = out.data2.as_deref_mut() {
                s[n] = data2.unwrap()[vi];
            }
            if let Some(s) = out.matrix_start.as_deref_mut() {
                s[n] = *sub_matrix_num_nz + matrix.start_[vi] - matrix.start_[out_from as usize];
            }
            *num_sub_vector += 1;
        }
        for el in matrix.start_[out_from as usize]..matrix.start_[(out_to + 1) as usize] {
            let (n, e) = (*sub_matrix_num_nz as usize, el as usize);
            if let Some(s) = out.matrix_index.as_deref_mut() {
                s[n] = matrix.index_[e];
            }
            if let Some(s) = out.matrix_value.as_deref_mut() {
                s[n] = matrix.value_[e];
            }
            *sub_matrix_num_nz += 1;
        }
        if out_to == data_dim - 1 || in_to == data_dim - 1 {
            break;
        }
    }
}

/// `getSubVectorsTranspose(...)`: as `getSubVectors` for the vectors of the
/// collection, taken across the matrix (rows of a column-wise matrix).
#[allow(clippy::too_many_arguments)]
pub fn get_sub_vectors_transpose(
    index_collection: &HighsIndexCollection,
    data_dim: HighsInt,
    data0: Option<&[f64]>,
    data1: Option<&[f64]>,
    data2: Option<&[f64]>,
    matrix: &HighsSparseMatrix,
    num_sub_vector: &mut HighsInt,
    out: &mut SubVectorsOut,
    sub_matrix_num_nz: &mut HighsInt,
) {
    let (from_k, to_k) = limits(index_collection);
    // `out_to_vector = -1` is set again before the loop in the original.
    let (mut out_from, mut out_to, mut in_from, mut in_to): (HighsInt, HighsInt, HighsInt, HighsInt) = (0, -1, 0, -1);
    let mut current_set_entry: HighsInt;
    let mut new_index: Vec<HighsInt> = vec![0; data_dim as usize];
    *num_sub_vector = 0;
    *sub_matrix_num_nz = 0;
    if !index_collection.is_mask_ {
        current_set_entry = 0;
        for k in from_k..=to_k {
            update_out_in_index(index_collection, &mut in_from, &mut in_to, &mut out_from, &mut out_to, &mut current_set_entry);
            if k == from_k {
                for v in 0..in_from {
                    new_index[v as usize] = -1;
                }
            }
            for v in in_from..=in_to {
                new_index[v as usize] = *num_sub_vector;
                *num_sub_vector += 1;
            }
            for v in out_from..=out_to {
                new_index[v as usize] = -1;
            }
            if out_to >= data_dim - 1 {
                break;
            }
        }
    } else {
        for v in 0..data_dim as usize {
            if index_collection.mask_[v] != 0 {
                new_index[v] = *num_sub_vector;
                *num_sub_vector += 1;
            } else {
                new_index[v] = -1;
            }
        }
    }
    let _ = in_to;
    if *num_sub_vector == 0 {
        return;
    }
    for v in 0..data_dim as usize {
        let nv = new_index[v];
        if nv >= 0 {
            let nv = nv as usize;
            if let Some(s) = out.data0.as_deref_mut() {
                s[nv] = data0.unwrap()[v];
            }
            if let Some(s) = out.data1.as_deref_mut() {
                s[nv] = data1.unwrap()[v];
            }
            if let Some(s) = out.data2.as_deref_mut() {
                s[nv] = data2.unwrap()[v];
            }
        }
    }
    let extract_start = out.matrix_start.is_some();
    let extract_index = out.matrix_index.is_some();
    let extract_value = out.matrix_value.is_some();
    let extract_matrix = extract_index || extract_value;
    let n_sub = *num_sub_vector as usize;
    let mut sub_matrix_length: Vec<HighsInt> = vec![0; n_sub];
    let num_vector = matrix.start_.len() as HighsInt - 1;
    for vector in 0..num_vector.max(0) as usize {
        for el in matrix.start_[vector] as usize..matrix.start_[vector + 1] as usize {
            let nv = new_index[matrix.index_[el] as usize];
            if nv >= 0 {
                sub_matrix_length[nv as usize] += 1;
            }
        }
    }
    if !extract_start {
        for v in 0..n_sub {
            *sub_matrix_num_nz += sub_matrix_length[v];
        }
        return;
    }
    let start = out.matrix_start.as_deref_mut().unwrap();
    start[0] = 0;
    for v in 0..n_sub - 1 {
        start[v + 1] = start[v] + sub_matrix_length[v];
        sub_matrix_length[v] = start[v];
    }
    let last = n_sub - 1;
    *sub_matrix_num_nz = start[last] + sub_matrix_length[last];
    if !extract_matrix {
        return;
    }
    sub_matrix_length[last] = start[last];
    for vector in 0..num_vector.max(0) as usize {
        for el in matrix.start_[vector] as usize..matrix.start_[vector + 1] as usize {
            let nv = new_index[matrix.index_[el] as usize];
            if nv >= 0 {
                let row_el = sub_matrix_length[nv as usize] as usize;
                if let Some(s) = out.matrix_index.as_deref_mut() {
                    s[row_el] = vector as HighsInt;
                }
                if let Some(s) = out.matrix_value.as_deref_mut() {
                    s[row_el] = matrix.value_[el];
                }
                sub_matrix_length[nv as usize] += 1;
            }
        }
    }
}
