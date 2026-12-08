//! Port of `highs/model/HighsHessianUtils.{h,cpp}`: assessment and
//! normalisation of Hessians, the triangular and square forms, and user
//! scaling.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HessianFormat, HighsLogType, ObjSense, K_HIGHS_INF, K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::{highs_status_to_string, interpret_call_status, HighsStatus};
use crate::lp_data::hstruct::HighsUserScaleData;
use crate::model::highs_hessian::HighsHessian;
use crate::util::highs_int::HighsInt;
use crate::util::highs_matrix_utils::assess_matrix;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::hf;

fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

/// `assessHessian(hessian, options, col_names)`: dimensions, then duplicates
/// summed, then normalised to the lower triangle, then small and large
/// values, then the diagonal completed.
pub fn assess_hessian(hessian: &mut HighsHessian, options: &HighsOptions, col_names: Option<&[Vec<u8>]>) -> HighsStatus {
    if hessian.is_oracle() {
        return HighsStatus::Ok;
    }
    let log_options = &options.log_options;
    if !hessian.legal_dimensions(log_options) {
        return HighsStatus::Error;
    }
    let mut return_status = hessian.trim_dimensions(log_options);
    if hessian.dim_ == 0 {
        hessian.clear();
        return return_status;
    }
    if hessian.start_[0] != 0 {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            &hf("Hessian has nonzero value (%{H}) for the start of column 0\n"),
            &[hi(hessian.start_[0])],
        );
        return HighsStatus::Error;
    }
    let dim = hessian.dim_;
    let name = hessian.name_.clone();
    let call_status = assess_matrix(
        log_options,
        b"HighsHessian",
        &name,
        dim,
        dim,
        &mut hessian.start_,
        &mut hessian.index_,
        &mut hessian.value_,
        0.0,
        K_HIGHS_INF,
        true,
        col_names,
        col_names,
    );
    return_status = interpret_call_status(log_options, call_status, return_status, "assessMatrix");
    if return_status == HighsStatus::Error {
        return return_status;
    }
    let call_status = normalise_hessian(options, hessian);
    return_status = interpret_call_status(log_options, call_status, return_status, "normaliseHessian");
    if return_status == HighsStatus::Error {
        return return_status;
    }
    let call_status = assess_matrix(
        log_options,
        b"HighsHessian",
        &name,
        dim,
        dim,
        &mut hessian.start_,
        &mut hessian.index_,
        &mut hessian.value_,
        options.small_matrix_value,
        options.large_matrix_value,
        false,
        col_names,
        col_names,
    );
    return_status = interpret_call_status(log_options, call_status, return_status, "assessMatrix");
    if return_status == HighsStatus::Error {
        return return_status;
    }
    let mut hessian_num_nz = hessian.num_nz();
    if hessian_num_nz != 0 {
        complete_hessian_diagonal(options, hessian);
        hessian_num_nz = hessian.num_nz();
    }
    if hessian.index_.len() as HighsInt > hessian_num_nz {
        hessian.index_.resize(hessian_num_nz as usize, 0);
    }
    if hessian.value_.len() as HighsInt > hessian_num_nz {
        hessian.value_.resize(hessian_num_nz as usize, 0.0);
    }
    if return_status != HighsStatus::Ok {
        highs_log_dev(
            log_options,
            HighsLogType::Info,
            "assessHessian returns HighsStatus = %s\n",
            &[Arg::S(highs_status_to_string(return_status).as_bytes())],
        );
    }
    return_status
}

/// `completeHessianDiagonal(options, hessian)`: inserts explicit zeros for
/// missing diagonal entries, so that every column starts with its diagonal.
pub fn complete_hessian_diagonal(options: &HighsOptions, hessian: &mut HighsHessian) {
    let mut num_missing: HighsInt = 0;
    let dim = hessian.dim_;
    let num_nz = hessian.num_nz();
    for i_col in 0..dim {
        let i_el = hessian.start_[i_col as usize];
        if i_el < num_nz {
            if hessian.index_[i_el as usize] != i_col {
                num_missing += 1;
            }
        } else {
            num_missing += 1;
        }
    }
    if num_missing > 0 {
        highs_log_dev(
            &options.log_options,
            HighsLogType::Info,
            "Hessian has dimension %d and %d nonzeros: inserting %d zeros onto the diagonal\n",
            &[int(dim), int(num_nz), int(num_missing)],
        );
    }
    if num_missing == 0 {
        return;
    }
    let new_num_nz = hessian.num_nz() + num_missing;
    let mut to_i_el = new_num_nz;
    hessian.index_.resize(new_num_nz as usize, 0);
    hessian.value_.resize(new_num_nz as usize, 0.0);
    let mut next_start = hessian.num_nz();
    hessian.start_[dim as usize] = to_i_el;
    let mut i_col = dim - 1;
    while i_col >= 0 {
        let c = i_col as usize;
        let mut i_el = next_start - 1;
        while i_el > hessian.start_[c] {
            to_i_el -= 1;
            hessian.index_[to_i_el as usize] = hessian.index_[i_el as usize];
            hessian.value_[to_i_el as usize] = hessian.value_[i_el as usize];
            i_el -= 1;
        }
        let no_diagonal_entry = if hessian.start_[c] < next_start {
            let i_el = hessian.start_[c] as usize;
            to_i_el -= 1;
            hessian.index_[to_i_el as usize] = hessian.index_[i_el];
            hessian.value_[to_i_el as usize] = hessian.value_[i_el];
            hessian.index_[i_el] != i_col
        } else {
            true
        };
        if no_diagonal_entry {
            to_i_el -= 1;
            hessian.index_[to_i_el as usize] = i_col;
            hessian.value_[to_i_el as usize] = 0.0;
        }
        next_start = hessian.start_[c];
        hessian.start_[c] = to_i_el;
        i_col -= 1;
    }
}

/// `okHessianDiagonal(options, hessian, sense)`: no diagonal entry of the
/// wrong sign for the sense.
pub fn ok_hessian_diagonal(options: &HighsOptions, hessian: &HighsHessian, sense: ObjSense) -> bool {
    let mut min_diagonal_value = K_HIGHS_INF;
    let dim = if hessian.is_oracle() { hessian.oracle_.dim_ } else { hessian.dim_ };
    let sense_sign = sense as HighsInt;
    let mut num_illegal: HighsInt = 0;
    for i_col in 0..dim {
        let diagonal_value = sense_sign as f64 * hessian.diag(i_col);
        min_diagonal_value = crate::cxx::min(diagonal_value, min_diagonal_value);
        if diagonal_value < 0.0 {
            num_illegal += 1;
        }
    }
    if num_illegal > 0 {
        if sense == ObjSense::Minimize {
            highs_log_user(
                &options.log_options,
                HighsLogType::Error,
                &hf("Hessian has %{H} diagonal entries in [%g, 0) so is not positive semidefinite for minimization\n"),
                &[hi(num_illegal), Arg::F(min_diagonal_value)],
            );
        } else {
            highs_log_user(
                &options.log_options,
                HighsLogType::Error,
                &hf("Hessian has %{H} diagonal entries in (0, %g] so is not negative semidefinite for maximization\n"),
                &[hi(num_illegal), Arg::F(-min_diagonal_value)],
            );
        }
    }
    num_illegal == 0
}

/// `extractTriangularHessian(options, hessian)`: keeps the lower triangle,
/// diagonal first; a warning if a triangular Hessian had upper entries.
pub fn extract_triangular_hessian(options: &HighsOptions, hessian: &mut HighsHessian) -> HighsStatus {
    if hessian.is_oracle() {
        return HighsStatus::Error;
    }
    let mut return_status = HighsStatus::Ok;
    let dim = hessian.dim_;
    let mut nnz: HighsInt = 0;
    for i_col in 0..dim {
        let c = i_col as usize;
        let nnz0 = nnz;
        for i_el in hessian.start_[c]..hessian.start_[c + 1] {
            let i_row = hessian.index_[i_el as usize];
            if i_row < i_col {
                continue;
            }
            let n = nnz as usize;
            hessian.index_[n] = i_row;
            hessian.value_[n] = hessian.value_[i_el as usize];
            if i_row == i_col && nnz > nnz0 {
                let n0 = nnz0 as usize;
                hessian.index_[n] = hessian.index_[n0];
                hessian.value_[n] = hessian.value_[n0];
                hessian.index_[n0] = i_row;
                hessian.value_[n0] = hessian.value_[i_el as usize];
            }
            nnz += 1;
        }
        hessian.start_[c] = nnz0;
    }
    let num_ignored_nz = hessian.start_[dim as usize] - nnz;
    if num_ignored_nz != 0 {
        if hessian.format_ == HessianFormat::Triangular {
            highs_log_user(
                &options.log_options,
                HighsLogType::Warning,
                &hf("Ignored %{H} entries of Hessian in opposite triangle\n"),
                &[hi(num_ignored_nz)],
            );
            return_status = HighsStatus::Warning;
        }
        hessian.start_[dim as usize] = nnz;
    }
    hessian.format_ = HessianFormat::Triangular;
    return_status
}

/// `triangularToSquareHessian(hessian, start, index, value)`. Domain: a
/// triangular Hessian whose columns start with the diagonal.
pub fn triangular_to_square_hessian(
    hessian: &HighsHessian,
    start: &mut Vec<HighsInt>,
    index: &mut Vec<HighsInt>,
    value: &mut Vec<f64>,
) {
    if hessian.is_oracle() {
        return;
    }
    let dim = hessian.dim_;
    if dim <= 0 {
        *start = vec![0];
        return;
    }
    let d = dim as usize;
    let nnz = hessian.start_[d];
    let square_nnz = nnz + (nnz - dim);
    start.resize(d + 1, 0);
    index.resize(square_nnz as usize, 0);
    value.resize(square_nnz as usize, 0.0);
    let mut length: Vec<HighsInt> = vec![0; d];
    for i_col in 0..d {
        length[i_col] += 1;
        for i_el in hessian.start_[i_col] + 1..hessian.start_[i_col + 1] {
            let i_row = hessian.index_[i_el as usize] as usize;
            length[i_row] += 1;
            length[i_col] += 1;
        }
    }
    start[0] = 0;
    for i_col in 0..d {
        start[i_col + 1] = start[i_col] + length[i_col];
    }
    for i_col in 0..d {
        let i_el = hessian.start_[i_col] as usize;
        let to_el = start[i_col] as usize;
        index[to_el] = hessian.index_[i_el];
        value[to_el] = hessian.value_[i_el];
        start[i_col] += 1;
        for i_el in hessian.start_[i_col] + 1..hessian.start_[i_col + 1] {
            let i_row = hessian.index_[i_el as usize] as usize;
            let to_el = start[i_row] as usize;
            index[to_el] = i_col as HighsInt;
            value[to_el] = hessian.value_[i_el as usize];
            start[i_row] += 1;
            let to_el = start[i_col] as usize;
            index[to_el] = i_row as HighsInt;
            value[to_el] = hessian.value_[i_el as usize];
            start[i_col] += 1;
        }
    }
    start[0] = 0;
    for i_col in 0..d {
        start[i_col + 1] = start[i_col] + length[i_col];
    }
}

/// `normaliseHessian(options, hessian)`: moves the upper triangle to the
/// lower one (summing for a triangular Hessian, checking symmetry for a
/// square one) and puts each column's diagonal first.
pub fn normalise_hessian(options: &HighsOptions, hessian: &mut HighsHessian) -> HighsStatus {
    if hessian.is_oracle() {
        return HighsStatus::Error;
    }
    let dim = hessian.dim_;
    let d = dim.max(0) as usize;
    let triangular = hessian.format_ == HessianFormat::Triangular;
    let square = !triangular;
    let mut upper = HighsSparseMatrix::new();
    let mut upper_length: Vec<HighsInt> = vec![0; d];
    let mut num_upper_nz: HighsInt = 0;
    let mut num_lower_nz: HighsInt = 0;
    for i_col in 0..d {
        for i_el in hessian.start_[i_col]..hessian.start_[i_col + 1] {
            let i_row = hessian.index_[i_el as usize] as usize;
            if i_row < i_col {
                upper_length[i_row] += 1;
                num_upper_nz += 1;
            } else if i_row > i_col {
                num_lower_nz += 1;
            }
        }
    }
    if triangular && num_upper_nz == 0 {
        return HighsStatus::Ok;
    }
    if square && num_upper_nz != num_lower_nz {
        highs_log_user(
            &options.log_options,
            HighsLogType::Error,
            "Hessian has %d / %d lower / upper triangular entries so is not symmetric\n",
            &[int(num_lower_nz), int(num_upper_nz)],
        );
        return HighsStatus::Error;
    }
    if num_upper_nz > 0 {
        num_lower_nz = 0;
        for i_row in 0..d {
            let s = upper.start_[i_row] + upper_length[i_row];
            upper.start_.push(s);
            upper_length[i_row] = upper.start_[i_row];
        }
        upper.index_.resize(num_upper_nz as usize, 0);
        upper.value_.resize(num_upper_nz as usize, 0.0);
        for i_col in 0..d {
            let from_el = hessian.start_[i_col];
            hessian.start_[i_col] = num_lower_nz;
            for i_el in from_el..hessian.start_[i_col + 1] {
                let i_row = hessian.index_[i_el as usize] as usize;
                if i_row < i_col {
                    let u = upper_length[i_row] as usize;
                    upper.index_[u] = i_col as HighsInt;
                    upper.value_[u] = hessian.value_[i_el as usize];
                    upper_length[i_row] += 1;
                } else {
                    let n = num_lower_nz as usize;
                    hessian.index_[n] = i_row as HighsInt;
                    hessian.value_[n] = hessian.value_[i_el as usize];
                    num_lower_nz += 1;
                }
            }
        }
        hessian.start_[d] = num_lower_nz;
    } else {
        upper.start_.resize(d + 1, 0);
    }
    // A triangular Hessian is read from a copy; a square one in place.
    let from_hessian = hessian.clone();
    let mut lower_on_below_diagonal: Vec<f64> = vec![0.0; d];
    let mut upper_off_diagonal: Vec<f64> = vec![0.0; d];
    let mut num_summation: HighsInt = 0;
    let mut num_upper_triangle: HighsInt = 0;
    let mut num_hessian_el: HighsInt = 0;
    let mut num_illegal_asymmetry: HighsInt = 0;
    let mut min_illegal_asymmetry = K_HIGHS_INF;
    let mut max_illegal_asymmetry = 0.0;
    let mut num_ok_asymmetry: HighsInt = 0;
    let mut min_ok_asymmetry = K_HIGHS_INF;
    let mut max_ok_asymmetry = 0.0;
    for i_col in 0..d {
        // In the square case `from_hessian` is `hessian` itself, whose
        // earlier columns have been rewritten: read the current state.
        let fh: &HighsHessian = if triangular { &from_hessian } else { &*hessian };
        let (f_from, f_to) = (fh.start_[i_col], fh.start_[i_col + 1]);
        for i_el in f_from..f_to {
            let i_row = fh.index_[i_el as usize] as usize;
            lower_on_below_diagonal[i_row] = fh.value_[i_el as usize];
        }
        for i_el in upper.start_[i_col]..upper.start_[i_col + 1] {
            let i_row = upper.index_[i_el as usize] as usize;
            upper_off_diagonal[i_row] = upper.value_[i_el as usize];
            if square {
                let asymmetry = (upper_off_diagonal[i_row] - lower_on_below_diagonal[i_row]).abs();
                if asymmetry > K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE {
                    num_illegal_asymmetry += 1;
                    min_illegal_asymmetry = crate::cxx::min(asymmetry, min_illegal_asymmetry);
                    max_illegal_asymmetry = crate::cxx::max(asymmetry, max_illegal_asymmetry);
                } else if asymmetry != 0.0 {
                    num_ok_asymmetry += 1;
                    min_ok_asymmetry = crate::cxx::min(asymmetry, min_ok_asymmetry);
                    max_ok_asymmetry = crate::cxx::max(asymmetry, max_ok_asymmetry);
                    let average = (upper_off_diagonal[i_row] + lower_on_below_diagonal[i_row]) * 0.5;
                    upper_off_diagonal[i_row] = average;
                    lower_on_below_diagonal[i_row] = average;
                }
            } else {
                num_upper_triangle += 1;
                if lower_on_below_diagonal[i_row] != 0.0 {
                    num_summation += 1;
                }
                lower_on_below_diagonal[i_row] += upper_off_diagonal[i_row];
                upper_off_diagonal[i_row] = 0.0;
            }
        }
        // The column's entries, read before the column is rewritten.
        let from_el = if triangular { from_hessian.start_[i_col] } else { hessian.start_[i_col] };
        let f_end = if triangular { from_hessian.start_[i_col + 1] } else { hessian.start_[i_col + 1] };
        let f_rows: Vec<HighsInt> = (from_el..f_end)
            .map(|e| if triangular { from_hessian.index_[e as usize] } else { hessian.index_[e as usize] })
            .collect();
        hessian.start_[i_col] = num_hessian_el;
        let mut emit = |h: &mut HighsHessian, i_row: usize, lower: &mut Vec<f64>| {
            if lower[i_row] != 0.0 {
                let n = num_hessian_el as usize;
                h.index_[n] = i_row as HighsInt;
                h.value_[n] = lower[i_row];
                num_hessian_el += 1;
                lower[i_row] = 0.0;
            }
        };
        emit(hessian, i_col, &mut lower_on_below_diagonal);
        for (k, &r) in f_rows.iter().enumerate() {
            // In place (square), an emitted entry may have overwritten a
            // later one of the same column: read each when it is reached.
            let i_row = if triangular { r } else { hessian.index_[(from_el + k as HighsInt) as usize] };
            emit(hessian, i_row as usize, &mut lower_on_below_diagonal);
        }
        for i_el in upper.start_[i_col]..upper.start_[i_col + 1] {
            let i_row = upper.index_[i_el as usize] as usize;
            emit(hessian, i_row, &mut lower_on_below_diagonal);
            upper_off_diagonal[i_row] = 0.0;
        }
    }
    hessian.start_[d] = num_hessian_el;
    hessian.format_ = HessianFormat::Triangular;
    hessian.index_.resize(num_hessian_el as usize, 0);
    hessian.value_.resize(num_hessian_el as usize, 0.0);
    let mut warning_found = false;
    let mut error_found = false;
    let plural = |n: HighsInt| Arg::S(if n == 1 { b"y" } else { b"ies" });
    let tol = Arg::F(K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE);
    if num_ok_asymmetry != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Info,
            "Square Hessian contains %d non-symmetr%s in [%.2g, %.2g] within tolerance of %.1g\n",
            &[int(num_ok_asymmetry), plural(num_ok_asymmetry), Arg::F(min_ok_asymmetry), Arg::F(max_ok_asymmetry), tol],
        );
    }
    if num_illegal_asymmetry != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Error,
            "Square Hessian contains %d non-symmetr%s in [%.2g, %.2g] exceeding tolerance of %.1g\n",
            &[
                int(num_illegal_asymmetry),
                plural(num_illegal_asymmetry),
                Arg::F(min_illegal_asymmetry),
                Arg::F(max_illegal_asymmetry),
                tol,
            ],
        );
        error_found = true;
    }
    if num_upper_triangle != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Warning,
            "Triangular Hessian contains %d entr%s in upper triangle: added to lower triangle, requiring %d non-trivial summation%s\n",
            &[
                int(num_upper_triangle),
                plural(num_upper_triangle),
                int(num_summation),
                Arg::S(if num_summation == 1 { b"" } else { b"s" }),
            ],
        );
        warning_found = true;
    }
    if error_found {
        HighsStatus::Error
    } else if warning_found {
        HighsStatus::Warning
    } else {
        HighsStatus::Ok
    }
}

/// `completeHessian(full_dim, hessian)`: zero diagonal columns appended up
/// to `full_dim`.
pub fn complete_hessian(full_dim: HighsInt, hessian: &mut HighsHessian) {
    if hessian.is_oracle() || hessian.dim_ == full_dim {
        return;
    }
    let mut nnz = hessian.num_nz();
    hessian.exact_resize();
    for i_col in hessian.dim_..full_dim {
        hessian.index_.push(i_col);
        hessian.value_.push(0.0);
        nnz += 1;
        hessian.start_.push(nnz);
    }
    hessian.dim_ = full_dim;
}

/// `reportHessian(log_options, dim, num_nz, start, index, value)`.
pub fn report_hessian(
    log_options: &HighsLogOptions,
    dim: HighsInt,
    num_nz: HighsInt,
    start: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
) {
    if dim <= 0 {
        return;
    }
    let info = HighsLogType::Info;
    highs_log_user(log_options, info, "Hessian Index              Value\n", &[]);
    for col in 0..dim {
        highs_log_user(log_options, info, &hf("    %8{H} Start   %10{H}\n"), &[hi(col), hi(start[col as usize])]);
        let to_el = if col < dim - 1 { start[col as usize + 1] } else { num_nz };
        for el in start[col as usize]..to_el {
            highs_log_user(
                log_options,
                info,
                &hf("          %8{H} %12g\n"),
                &[hi(index[el as usize]), Arg::F(value[el as usize])],
            );
        }
    }
    highs_log_user(log_options, info, &hf("             Start   %10{H}\n"), &[hi(num_nz)]);
}

/// `userScaleHessian(hessian, data, apply)`: counts the values that the
/// user's objective and bound scaling would make infinite, and applies it.
pub fn user_scale_hessian(hessian: &mut HighsHessian, data: &mut HighsUserScaleData, apply: bool) {
    if hessian.is_oracle() {
        return;
    }
    data.num_infinite_hessian_values = 0;
    if hessian.dim_ == 0 {
        return;
    }
    let user_objective_scale = data.user_objective_scale;
    let user_bound_scale = data.user_bound_scale;
    if user_objective_scale == 0 && user_bound_scale == 0 {
        return;
    }
    let objective_scale_value = crate::cxx::libm::pow(2.0, user_objective_scale as f64);
    let bound_scale_value = crate::cxx::libm::pow(2.0, -user_bound_scale as f64);
    for i_el in 0..hessian.start_[hessian.dim_ as usize] as usize {
        let value = hessian.value_[i_el] * objective_scale_value * bound_scale_value;
        if value.abs() > data.infinite_cost {
            data.num_infinite_hessian_values += 1;
        }
        if apply {
            hessian.value_[i_el] = value;
        }
    }
}
