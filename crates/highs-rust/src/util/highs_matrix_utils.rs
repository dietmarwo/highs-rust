//! Port of `highs/util/HighsMatrixUtils.{h,cpp}`: assessment of packed
//! matrices (start, index, value) and of their vector sizes.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_int_to_plural, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::hf;
use std::collections::HashMap;

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

/// `int(x)` for a `%d` argument.
fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

/// `assessMatrix(...)` without a partition.
#[allow(clippy::too_many_arguments)]
pub fn assess_matrix(
    log_options: &HighsLogOptions,
    class_name: &[u8],
    matrix_name: &[u8],
    vec_dim: HighsInt,
    num_vec: HighsInt,
    matrix_start: &mut Vec<HighsInt>,
    matrix_index: &mut Vec<HighsInt>,
    matrix_value: &mut Vec<f64>,
    small_matrix_value: f64,
    large_matrix_value: f64,
    sum_duplicates: bool,
    col_names: Option<&[Vec<u8>]>,
    row_names: Option<&[Vec<u8>]>,
) -> HighsStatus {
    let mut matrix_p_end: Vec<HighsInt> = Vec::new();
    assess_matrix_partitioned(
        log_options,
        class_name,
        matrix_name,
        vec_dim,
        num_vec,
        false,
        matrix_start,
        &mut matrix_p_end,
        matrix_index,
        matrix_value,
        small_matrix_value,
        large_matrix_value,
        sum_duplicates,
        col_names,
        row_names,
    )
}

/// `assessMatrix(...)` with the partition flag: checks the starts, removes
/// entries at or below `small_matrix_value` (a warning) and counts those at
/// or above `large_matrix_value` (an error), finds or sums duplicates, and
/// trims the vectors to their used size.
///
/// The message for unset dimensions prints the vector dimension as the
/// number of vectors and vice versa, as the original does.
#[allow(clippy::too_many_arguments)]
pub fn assess_matrix_partitioned(
    log_options: &HighsLogOptions,
    class_name: &[u8],
    matrix_name: &[u8],
    vec_dim: HighsInt,
    num_vec: HighsInt,
    partitioned: bool,
    matrix_start: &mut Vec<HighsInt>,
    matrix_p_end: &mut Vec<HighsInt>,
    matrix_index: &mut Vec<HighsInt>,
    matrix_value: &mut Vec<f64>,
    small_matrix_value: f64,
    large_matrix_value: f64,
    sum_duplicates: bool,
    col_names: Option<&[Vec<u8>]>,
    row_names: Option<&[Vec<u8>]>,
) -> HighsStatus {
    if !legal_matrix_dimensions(
        log_options,
        class_name,
        matrix_name,
        num_vec,
        partitioned,
        matrix_start,
        matrix_p_end,
        matrix_index,
        matrix_value,
    ) {
        return HighsStatus::Error;
    }
    let err = HighsLogType::Error;
    let cn = Arg::S(class_name);
    let mn = Arg::S(matrix_name);
    if (vec_dim == 0 || num_vec == 0) && matrix_start.len() > 1 && !matrix_index.is_empty() && !matrix_value.is_empty() {
        highs_log_user(
            log_options,
            err,
            "%s %s number of vectors (%d) and vector dimension (%d) with (start, index, value) sizes of (%d, %d, %d)\n",
            &[
                cn,
                mn,
                int(vec_dim),
                int(num_vec),
                Arg::I(matrix_start.len() as i32 as i64),
                Arg::I(matrix_index.len() as i32 as i64),
                Arg::I(matrix_value.len() as i32 as i64),
            ],
        );
        highs_log_user(
            log_options,
            err,
            "   Suggests that the number of vectors and/or vector dimension have not been set\n",
            &[],
        );
        return HighsStatus::Error;
    }
    // H38: the original indexes `col_names` by the vector and `row_names`
    // by the component whatever the format, so for a rowwise matrix the
    // names are swapped, and an index beyond the shorter name vector reads
    // past it (a segfault, an abort or a garbage name). The port keeps the
    // swap and records the read past the end as undefined behaviour.
    let name_at = |names: &[Vec<u8>], i: HighsInt| -> Vec<u8> {
        match names.get(i as usize) {
            Some(n) => n.clone(),
            None => {
                crate::cxx::ub::note("H38: assessMatrix reads a name past the end of its vector");
                Vec::new()
            }
        }
    };
    let possible_col_name = |ix: HighsInt| -> Vec<u8> {
        let mut name = Vec::new();
        if let Some(names) = col_names {
            name.extend_from_slice(b" (col ");
            name.extend_from_slice(&name_at(names, ix));
            name.push(b')');
        }
        name
    };
    let possible_row_name = |component: HighsInt| -> Vec<u8> {
        let mut name = Vec::new();
        if let Some(names) = row_names {
            name.extend_from_slice(b" (row ");
            name.extend_from_slice(&name_at(names, component));
            name.push(b')');
        }
        name
    };
    let mut error_found = false;
    let mut warning_found = false;

    let num_nz = matrix_start[num_vec as usize];
    if matrix_start[0] != 0 {
        highs_log_user(
            log_options,
            err,
            &hf("%s %s matrix start vector begins with %{H} rather than 0\n"),
            &[cn, mn, hi(matrix_start[0])],
        );
        return HighsStatus::Error;
    }
    let mut previous_start = matrix_start[0];
    let mut this_start = matrix_start[0];
    let mut this_p_end: HighsInt = 0;
    for ix in 0..num_vec {
        this_start = matrix_start[ix as usize];
        if this_start < previous_start {
            highs_log_user(
                log_options,
                err,
                &hf("%s %s matrix packed vector %{H} has illegal start of %{H} < %{H} = previous start\n"),
                &[cn, mn, hi(ix), hi(this_start), hi(previous_start)],
            );
            return HighsStatus::Error;
        }
        if partitioned {
            this_p_end = matrix_p_end[ix as usize];
            if this_p_end < this_start {
                highs_log_user(
                    log_options,
                    err,
                    &hf("%s %s matrix packed vector %{H} has illegal partition end of %{H} < %{H} =  start\n"),
                    &[cn, mn, hi(ix), hi(this_p_end), hi(this_start)],
                );
                return HighsStatus::Error;
            }
        }
        previous_start = this_start;
    }
    if this_start > num_nz {
        highs_log_user(
            log_options,
            err,
            &hf("%s %s matrix packed vector %{H} has illegal start of %{H} > %{H} = number of nonzeros\n"),
            &[cn, mn, hi(num_vec), hi(this_start), hi(num_nz)],
        );
        return HighsStatus::Error;
    }
    if partitioned && this_p_end > num_nz {
        highs_log_user(
            log_options,
            err,
            &hf("%s %s matrix packed vector %{H} has illegal partition end of %{H} > %{H} = number of nonzeros\n"),
            &[cn, mn, hi(num_vec), hi(this_p_end), hi(num_nz)],
        );
        return HighsStatus::Error;
    }
    let mut new_num_nz: HighsInt = 0;
    let mut num_small_value: HighsInt = 0;
    let mut max_small_value = 0.0;
    let mut min_small_value = f64::INFINITY;
    let mut num_large_value: HighsInt = 0;
    let mut max_large_value = 0.0;
    let mut min_large_value = f64::INFINITY;
    let mut num_duplicate: HighsInt = 0;
    const ILLEGAL_EL: HighsInt = -1;
    let mut highs_hash: HighsHashTable<HighsInt> = HighsHashTable::new();
    let mut index_el_map: HashMap<HighsInt, HighsInt> = HashMap::new();

    // `okMatrixValueMagnitude(el)`.
    let mut ok_magnitude = |abs_value: f64| -> bool {
        if abs_value >= large_matrix_value {
            if max_large_value < abs_value {
                max_large_value = abs_value;
            }
            if min_large_value > abs_value {
                min_large_value = abs_value;
            }
            num_large_value += 1;
            return false;
        }
        if abs_value <= small_matrix_value {
            if max_small_value < abs_value {
                max_small_value = abs_value;
            }
            if min_small_value > abs_value {
                min_small_value = abs_value;
            }
            num_small_value += 1;
            return false;
        }
        true
    };

    for ix in 0..num_vec {
        let mut from_el = matrix_start[ix as usize];
        let mut to_el = matrix_start[ix as usize + 1];
        // Packed vectors from a sorted CSC or CSR have no duplicates.
        // Unordered vectors keep the reference's first-duplicate check.
        let use_highs_hash = !sum_duplicates
            && !matrix_index
                .get(from_el as usize..to_el as usize)
                .is_some_and(|indices| indices.windows(2).all(|pair| pair[0] < pair[1]));
        matrix_start[ix as usize] = new_num_nz;
        for el in from_el..to_el {
            let component = matrix_index[el as usize];
            if component < 0 {
                highs_log_user(
                    log_options,
                    err,
                    &hf("%s %s matrix packed vector %{H}%s, entry %{H}, is illegal index %{H}\n"),
                    &[cn, mn, hi(ix), Arg::S(&possible_col_name(ix)), hi(el), hi(component)],
                );
                return HighsStatus::Error;
            }
            if component >= vec_dim {
                highs_log_user(
                    log_options,
                    err,
                    &hf("%s %s matrix packed vector %{H}%s, entry %{H}, is illegal index %12{H} >= %{H} = vector dimension\n"),
                    &[cn, mn, hi(ix), Arg::S(&possible_col_name(ix)), hi(el), hi(component), hi(vec_dim)],
                );
                return HighsStatus::Error;
            }
            if !sum_duplicates && !ok_magnitude(matrix_value[el as usize].abs()) {
                continue;
            }
            let mut previous_el = ILLEGAL_EL;
            let found = if use_highs_hash {
                highs_hash.find(&component).is_some()
            } else if sum_duplicates {
                match index_el_map.get(&component) {
                    None => false,
                    Some(&e) => {
                        previous_el = e;
                        true
                    }
                }
            } else {
                false
            };
            if found {
                if sum_duplicates {
                    num_duplicate += 1;
                    let v = matrix_value[el as usize];
                    matrix_value[previous_el as usize] += v;
                    continue;
                }
                highs_log_user(
                    log_options,
                    err,
                    &hf("%s %s matrix packed vector %{H}%s, has duplicate entries for index %{H}%s\n"),
                    &[cn, mn, hi(ix), Arg::S(&possible_col_name(ix)), hi(component), Arg::S(&possible_row_name(component))],
                );
                return HighsStatus::Error;
            }
            if use_highs_hash {
                highs_hash.insert(component, ());
            } else if sum_duplicates {
                // `std::unordered_map::insert` keeps an existing entry.
                index_el_map.entry(component).or_insert(new_num_nz);
            }
            matrix_index[new_num_nz as usize] = matrix_index[el as usize];
            matrix_value[new_num_nz as usize] = matrix_value[el as usize];
            new_num_nz += 1;
        }
        if sum_duplicates {
            from_el = matrix_start[ix as usize];
            to_el = new_num_nz;
            new_num_nz = matrix_start[ix as usize];
            for el in from_el..to_el {
                if !ok_magnitude(matrix_value[el as usize].abs()) {
                    continue;
                }
                matrix_index[new_num_nz as usize] = matrix_index[el as usize];
                matrix_value[new_num_nz as usize] = matrix_value[el as usize];
                new_num_nz += 1;
            }
        }
        if use_highs_hash {
            highs_hash.clear();
        } else if sum_duplicates {
            index_el_map.clear();
        }
    }
    if num_duplicate != 0 {
        highs_log_user(
            log_options,
            HighsLogType::Info,
            &hf("%s %s matrix contains %{H} duplicate entr%s: summed\n"),
            &[cn, mn, hi(num_duplicate), Arg::S(highs_int_to_plural(num_duplicate, true).as_bytes())],
        );
    }
    if num_large_value != 0 {
        highs_log_user(
            log_options,
            err,
            &hf("%s %s matrix contains %{H} |value| in [%.2g, %.2g] at/above tolerance of %g\n"),
            &[cn, mn, hi(num_large_value), Arg::F(min_large_value), Arg::F(max_large_value), Arg::F(large_matrix_value)],
        );
        error_found = true;
    }
    if max_small_value > 0.0 {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            &hf("%s %s matrix contains %{H} |value| in [%.2g, %.2g] at/below tolerance of %g: ignored\n"),
            &[cn, mn, hi(num_small_value), Arg::F(min_small_value), Arg::F(max_small_value), Arg::F(small_matrix_value)],
        );
        warning_found = true;
    }
    if partitioned && num_nz > new_num_nz {
        let loss = num_nz - new_num_nz;
        highs_log_user(
            log_options,
            err,
            "Partitioned matrix with %d entries has lost %d entr%s\n",
            &[int(num_nz), int(loss), Arg::S(highs_int_to_plural(loss, true).as_bytes())],
        );
        error_found = true;
    }
    if num_nz < new_num_nz {
        let gain = new_num_nz - num_nz;
        highs_log_user(
            log_options,
            err,
            "Matrix with %d entries has gained %d entr%s\n",
            &[int(num_nz), int(gain), Arg::S(highs_int_to_plural(gain, true).as_bytes())],
        );
        error_found = true;
    }
    matrix_start[num_vec as usize] = new_num_nz;

    let log_trimming = |trimmed: HighsInt, name: &str, warning_found: &mut bool| {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "Trimmed %d excess entr%s from %s %s data member %s\n",
            &[
                int(trimmed),
                Arg::S(highs_int_to_plural(trimmed, true).as_bytes()),
                Arg::S(matrix_name),
                Arg::S(class_name),
                Arg::S(name.as_bytes()),
            ],
        );
        *warning_found = true;
    };
    let mut trimmed = matrix_start.len() as HighsInt - num_vec - 1;
    if trimmed != 0 {
        matrix_start.resize(num_vec as usize + 1, 0);
        log_trimming(trimmed, "start_", &mut warning_found);
    }
    trimmed = matrix_index.len() as HighsInt - num_nz;
    if trimmed != 0 {
        log_trimming(trimmed, "index_", &mut warning_found);
    }
    matrix_index.resize(new_num_nz as usize, 0);
    trimmed = matrix_value.len() as HighsInt - num_nz;
    if trimmed != 0 {
        log_trimming(trimmed, "value_", &mut warning_found);
    }
    matrix_value.resize(new_num_nz as usize, 0.0);

    if error_found {
        HighsStatus::Error
    } else if warning_found {
        HighsStatus::Warning
    } else {
        HighsStatus::Ok
    }
}

/// `legalMatrixDimensions(...)`: every size check is made and logged.
#[allow(clippy::too_many_arguments)]
pub fn legal_matrix_dimensions(
    log_options: &HighsLogOptions,
    class_name: &[u8],
    matrix_name: &[u8],
    num_vec: HighsInt,
    partitioned: bool,
    start: &[HighsInt],
    p_end: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
) -> bool {
    let err = HighsLogType::Error;
    let cn = Arg::S(class_name);
    let mn = Arg::S(matrix_name);
    let mut ok = true;
    let legal_num_vec = num_vec >= 0;
    if !legal_num_vec {
        highs_log_user(
            log_options,
            err,
            "Matrix dimension validation for %s %s fails on number of vectors = %d < 0\n",
            &[cn, mn, int(num_vec)],
        );
    }
    ok = legal_num_vec && ok;
    let legal_start_size = start.len() as HighsInt >= num_vec + 1;
    if !legal_start_size {
        highs_log_user(
            log_options,
            err,
            "Matrix dimension validation for %s %s fails on start size = %d < %d = num vectors + 1\n",
            &[cn, mn, Arg::I(start.len() as i32 as i64), int(num_vec + 1)],
        );
    }
    ok = legal_start_size && ok;
    if partitioned {
        let legal_p_end_size = p_end.len() as HighsInt >= num_vec;
        if !legal_p_end_size {
            highs_log_user(
                log_options,
                err,
                "Matrix dimension validation for %s %s fails on p_end size = %d < %d = num vectors\n",
                &[cn, mn, Arg::I(p_end.len() as i32 as i64), int(num_vec + 1)],
            );
        }
        ok = p_end.len() as HighsInt >= num_vec && ok;
    }
    let num_nz = if legal_start_size { start[num_vec as usize] } else { 0 };
    if num_nz >= 0 {
        let legal_index_size = index.len() as HighsInt >= num_nz;
        if !legal_index_size {
            highs_log_user(
                log_options,
                err,
                "Matrix dimension validation for %s %s fails on index size = %d < %d = number of nonzeros\n",
                &[cn, mn, Arg::I(index.len() as i32 as i64), int(num_nz)],
            );
        }
        ok = legal_index_size && ok;
        let legal_value_size = value.len() as HighsInt >= num_nz;
        if !legal_value_size {
            highs_log_user(
                log_options,
                err,
                "Matrix dimension validation for %s %s fails on value size = %d < %d = number of nonzeros\n",
                &[cn, mn, Arg::I(value.len() as i32 as i64), int(num_nz)],
            );
        }
        ok = legal_value_size && ok;
    } else {
        highs_log_user(
            log_options,
            err,
            "Matrix dimension validation for %s %s fails on number of nonzeros = %d < 0\n",
            &[cn, mn, int(num_nz)],
        );
        ok = false;
    }
    ok
}

/// `trimMatrixDimensions(...)`. Domain: `num_vec >= 0` and
/// `start.len() >= num_vec + 1` (asserted in the original).
#[allow(clippy::too_many_arguments)]
pub fn trim_matrix_dimensions(
    log_options: &HighsLogOptions,
    class_name: &[u8],
    matrix_name: &[u8],
    num_vec: HighsInt,
    partitioned: bool,
    start: &mut Vec<HighsInt>,
    p_end: &mut Vec<HighsInt>,
    index: &mut Vec<HighsInt>,
    value: &mut Vec<f64>,
) -> HighsStatus {
    let mut status = HighsStatus::Ok;
    let mut log_trimming = |trimmed: HighsInt, name: &str| {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "Trimmed %d excess entr%s from %s %s data member %s\n",
            &[
                int(trimmed),
                Arg::S(highs_int_to_plural(trimmed, true).as_bytes()),
                Arg::S(matrix_name),
                Arg::S(class_name),
                Arg::S(name.as_bytes()),
            ],
        );
        status = HighsStatus::Warning;
    };
    let mut trimmed = start.len() as HighsInt - num_vec - 1;
    if trimmed != 0 {
        start.resize(num_vec as usize + 1, 0);
        log_trimming(trimmed, "start_");
    }
    let num_nz = start[num_vec as usize];
    if partitioned {
        trimmed = p_end.len() as HighsInt - num_vec;
        if trimmed != 0 {
            p_end.resize(num_vec as usize, 0);
            log_trimming(trimmed, "p_end_");
        }
    }
    trimmed = index.len() as HighsInt - num_nz;
    if trimmed != 0 {
        index.resize(num_nz as usize, 0);
        log_trimming(trimmed, "index_");
    }
    trimmed = value.len() as HighsInt - num_nz;
    if trimmed != 0 {
        value.resize(num_nz as usize, 0.0);
        log_trimming(trimmed, "value_");
    }
    status
}
