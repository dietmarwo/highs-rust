//! Port of the parts of `highs/util/HighsUtils.{h,cpp}` that Phases 3 and 4
//! need: `highsSparseTranspose` (matrix format change) and
//! `wordIsFiniteDouble` (number parsing in the file readers).
//!
//! The rest of `HighsUtils` (index collections, value distributions,
//! residuals, `handleExceptionIsOom`) is ported with the layers that call it
//! (see `docs/logs/phases2-4.md`, "Remaining").

use crate::cxx::cstdlib::c_strtod;
use crate::util::highs_int::HighsInt;

// `enum DoubleStatus` (HighsUtils.h).
pub const K_DOUBLE_STATUS_FINITE: HighsInt = 0;
pub const K_DOUBLE_STATUS_INFINITE: HighsInt = 1;
pub const K_DOUBLE_STATUS_NAN: HighsInt = 2;
pub const K_DOUBLE_STATUS_ILLEGAL: HighsInt = 3;

/// `highsSparseTranspose(numRow, numCol, Astart, Aindex, Avalue, ARstart,
/// ARindex, ARvalue)`: the row-wise copy of a column-wise matrix.
///
/// `ARstart.resize(numRow + 1, 0)` keeps any existing leading entries, as
/// `std::vector::resize` does; only `ARstart[0]` is read before it is
/// written, and callers pass a vector whose first entry is 0.
#[allow(clippy::too_many_arguments)]
pub fn highs_sparse_transpose(
    num_row: HighsInt,
    num_col: HighsInt,
    a_start: &[HighsInt],
    a_index: &[HighsInt],
    a_value: &[f64],
    ar_start: &mut Vec<HighsInt>,
    ar_index: &mut Vec<HighsInt>,
    ar_value: &mut Vec<f64>,
) {
    let num_row_u = num_row as usize;
    let mut iwork: Vec<HighsInt> = vec![0; num_row_u];
    ar_start.resize(num_row_u + 1, 0);
    let a_count_x = a_start[num_col as usize];
    ar_index.resize(a_count_x as usize, 0);
    ar_value.resize(a_count_x as usize, 0.0);
    for k in 0..a_count_x as usize {
        debug_assert!(a_index[k] < num_row);
        iwork[a_index[k] as usize] += 1;
    }
    for i in 1..=num_row_u {
        ar_start[i] = ar_start[i - 1] + iwork[i - 1];
    }
    for i in 0..num_row_u {
        iwork[i] = ar_start[i];
    }
    for i_col in 0..num_col as usize {
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            let i_put = iwork[i_row] as usize;
            iwork[i_row] += 1;
            ar_index[i_put] = i_col as HighsInt;
            ar_value[i_put] = a_value[k];
        }
    }
}

/// `wordIsFiniteDouble(word, value)`: trims blanks and tabs, replaces the
/// first `D` (or, failing that, the first `d`) by `E`, then parses with C
/// `strtod`. The status is illegal unless `strtod` consumes the whole string
/// up to its first NUL. An empty word parses as a finite 0, as in the
/// original.
pub fn word_is_finite_double(word: &[u8], value: &mut f64) -> HighsInt {
    const WHITESPACE: &[u8] = b" \t";
    let trim_whitespace = |s: &[u8]| -> Vec<u8> {
        let begin = match s.iter().position(|c| !WHITESPACE.contains(c)) {
            Some(b) => b,
            None => return Vec::new(),
        };
        let end = s.iter().rposition(|c| !WHITESPACE.contains(c)).expect("a non-blank character");
        s[begin..=end].to_vec()
    };
    let d_d_2_e = |w: &mut Vec<u8>| {
        if let Some(ix) = w.iter().position(|&c| c == b'D') {
            w[ix] = b'E';
        } else if let Some(ix) = w.iter().position(|&c| c == b'd') {
            w[ix] = b'E';
        }
    };
    let mut local_word = trim_whitespace(word);
    d_d_2_e(&mut local_word);
    let (v, consumed) = c_strtod(&local_word);
    *value = v;
    // `endptr[0] == '\0'`: the C string ends at the first NUL.
    let c_len = local_word.iter().position(|&b| b == 0).unwrap_or(local_word.len());
    if consumed == c_len {
        if v.is_finite() {
            return K_DOUBLE_STATUS_FINITE;
        }
        if v.is_nan() {
            return K_DOUBLE_STATUS_NAN;
        }
        return K_DOUBLE_STATUS_INFINITE;
    }
    K_DOUBLE_STATUS_ILLEGAL
}

/// `highs_isInfinity(val)`: `val >= kHighsInf`.
pub fn highs_is_infinity(val: f64) -> bool {
    val >= crate::lp_data::hconst::K_HIGHS_INF
}

// ------------------------------------------------- index collections (5a) --

use crate::cxx::printf::{printf, Arg};
use crate::util::highs_int::HIGHSINT_FORMAT;

pub const K_INDEX_COLLECTION_CREATE_OK: HighsInt = 0;
pub const K_INDEX_COLLECTION_CREATE_ILLEGAL_INTERVAL: HighsInt = 1;
pub const K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_SIZE: HighsInt = 1;
pub const K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_DIMENSION: HighsInt = 2;
pub const K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_ORDER: HighsInt = 3;
pub const K_INDEX_COLLECTION_CREATE_ILLEGAL_MASK_SIZE: HighsInt = 1;

/// `HighsIndexCollection`: an interval, a set or a mask of indices.
#[derive(Clone, Debug, PartialEq)]
pub struct HighsIndexCollection {
    pub dimension_: HighsInt,
    pub is_interval_: bool,
    pub from_: HighsInt,
    pub to_: HighsInt,
    pub is_set_: bool,
    pub set_num_entries_: HighsInt,
    pub set_: Vec<HighsInt>,
    pub is_mask_: bool,
    pub mask_: Vec<HighsInt>,
}

impl Default for HighsIndexCollection {
    fn default() -> Self {
        HighsIndexCollection {
            dimension_: -1,
            is_interval_: false,
            from_: -1,
            to_: -2,
            is_set_: false,
            set_num_entries_: -1,
            set_: Vec::new(),
            is_mask_: false,
            mask_: Vec::new(),
        }
    }
}

/// `create(index_collection, from_col, to_col, dimension)`: an interval.
pub fn create_interval(ic: &mut HighsIndexCollection, from_col: HighsInt, to_col: HighsInt, dimension: HighsInt) -> HighsInt {
    if from_col < 0 {
        return K_INDEX_COLLECTION_CREATE_ILLEGAL_INTERVAL;
    }
    if to_col >= dimension {
        return K_INDEX_COLLECTION_CREATE_ILLEGAL_INTERVAL;
    }
    ic.dimension_ = dimension;
    ic.is_interval_ = true;
    ic.from_ = from_col;
    ic.to_ = to_col;
    K_INDEX_COLLECTION_CREATE_OK
}

/// `create(index_collection, num_set_entries, set, dimension)`: a set. The
/// fields are set before the checks, as in the original; a bad entry
/// returns `-(position + 1)`.
pub fn create_set(ic: &mut HighsIndexCollection, set: &[HighsInt], dimension: HighsInt) -> HighsInt {
    let num_set_entries = set.len() as HighsInt;
    if dimension < 0 {
        return K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_DIMENSION;
    }
    ic.dimension_ = dimension;
    ic.is_set_ = true;
    ic.set_ = set.to_vec();
    ic.set_num_entries_ = num_set_entries;
    if !crate::util::highs_sort::increasing_set_ok_int(&ic.set_, 1, 0, true) {
        return K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_ORDER;
    }
    for (ix, &s) in set.iter().enumerate() {
        if s < 0 || s >= dimension {
            return -(ix as HighsInt + 1);
        }
    }
    K_INDEX_COLLECTION_CREATE_OK
}

/// `create(index_collection, mask, dimension)`: a mask of `dimension`
/// entries.
pub fn create_mask(ic: &mut HighsIndexCollection, mask: &[HighsInt], dimension: HighsInt) -> HighsInt {
    if dimension < 0 {
        return K_INDEX_COLLECTION_CREATE_ILLEGAL_MASK_SIZE;
    }
    ic.dimension_ = dimension;
    ic.is_mask_ = true;
    ic.mask_ = mask[..dimension as usize].to_vec();
    K_INDEX_COLLECTION_CREATE_OK
}

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

/// `ok(index_collection)`: messages go to standard output with `printf`.
pub fn index_collection_ok(ic: &HighsIndexCollection) -> bool {
    let f = HIGHSINT_FORMAT;
    if ic.is_interval_ {
        if ic.is_set_ {
            printf("Index collection is both interval and set\n", &[]);
            return false;
        }
        if ic.is_mask_ {
            printf("Index collection is both interval and mask\n", &[]);
            return false;
        }
        if ic.from_ < 0 {
            printf(&format!("Index interval lower limit is %{f} < 0\n"), &[hi(ic.from_)]);
            return false;
        }
        if ic.to_ > ic.dimension_ - 1 {
            printf(&format!("Index interval upper limit is %{f} > %{f}\n"), &[hi(ic.to_), hi(ic.dimension_ - 1)]);
            return false;
        }
    } else if ic.is_set_ {
        if ic.is_mask_ {
            printf("Index collection is both set and mask\n", &[]);
            return false;
        }
        if ic.set_.is_empty() {
            printf("Index set is NULL\n", &[]);
            return false;
        }
        let entry_upper = ic.dimension_ - 1;
        let mut prev_set_entry: HighsInt = -1;
        for k in 0..ic.set_num_entries_.max(0) as usize {
            let s = ic.set_[k];
            if s < 0 || s > entry_upper {
                printf(
                    &format!("Index set entry set[%{f}] = %{f} is out of bounds [0, %{f}]\n"),
                    &[hi(k as HighsInt), hi(s), hi(entry_upper)],
                );
                return false;
            }
            if s <= prev_set_entry {
                printf(
                    &format!("Index set entry set[%{f}] = %{f} is not greater than previous entry %{f}\n"),
                    &[hi(k as HighsInt), hi(s), hi(prev_set_entry)],
                );
                return false;
            }
            prev_set_entry = s;
        }
    } else if ic.is_mask_ {
        if ic.mask_.is_empty() {
            printf("Index mask is NULL\n", &[]);
            return false;
        }
    } else {
        printf("Undefined index collection\n", &[]);
        return false;
    }
    true
}

/// `limits(index_collection, from_k, to_k)`.
pub fn limits(ic: &HighsIndexCollection) -> (HighsInt, HighsInt) {
    if ic.is_interval_ {
        (ic.from_, ic.to_)
    } else if ic.is_set_ {
        (0, ic.set_num_entries_ - 1)
    } else if ic.is_mask_ {
        (0, ic.dimension_ - 1)
    } else {
        // `assert(1 == 0)`: the outputs are left unchanged in the original.
        unreachable!("limits of an undefined index collection")
    }
}

/// `updateOutInIndex(index_collection, out_from_ix, out_to_ix, in_from_ix,
/// in_to_ix, current_set_entry)`: the next block of indices to delete
/// (`out`) and the block to keep after it (`in`). For a mask, the search
/// starts after the previous `in_to_ix`.
pub fn update_out_in_index(
    ic: &HighsIndexCollection,
    out_from_ix: &mut HighsInt,
    out_to_ix: &mut HighsInt,
    in_from_ix: &mut HighsInt,
    in_to_ix: &mut HighsInt,
    current_set_entry: &mut HighsInt,
) {
    if ic.is_interval_ {
        *out_from_ix = ic.from_;
        *out_to_ix = ic.to_;
        *in_from_ix = ic.to_ + 1;
        *in_to_ix = ic.dimension_ - 1;
    } else if ic.is_set_ {
        *out_from_ix = ic.set_[*current_set_entry as usize];
        *out_to_ix = *out_from_ix;
        *current_set_entry += 1;
        let current_set_entry0 = *current_set_entry;
        for set_entry in current_set_entry0..ic.set_num_entries_ {
            let ix = ic.set_[set_entry as usize];
            if ix > *out_to_ix + 1 {
                break;
            }
            *out_to_ix = ic.set_[*current_set_entry as usize];
            *current_set_entry += 1;
        }
        *in_from_ix = *out_to_ix + 1;
        if *current_set_entry < ic.set_num_entries_ {
            *in_to_ix = ic.set_[*current_set_entry as usize] - 1;
        } else {
            *in_to_ix = ic.dimension_ - 1;
        }
    } else {
        *out_from_ix = *in_to_ix + 1;
        *out_to_ix = ic.dimension_ - 1;
        for ix in *in_to_ix + 1..ic.dimension_ {
            if ic.mask_[ix as usize] == 0 {
                *out_to_ix = ix - 1;
                break;
            }
        }
        *in_from_ix = *out_to_ix + 1;
        *in_to_ix = ic.dimension_ - 1;
        for ix in *out_to_ix + 1..ic.dimension_ {
            if ic.mask_[ix as usize] != 0 {
                *in_to_ix = ix - 1;
                break;
            }
        }
    }
}

/// `dataSize(index_collection)`.
pub fn data_size(ic: &HighsIndexCollection) -> HighsInt {
    if ic.is_set_ {
        ic.set_num_entries_
    } else if ic.is_interval_ {
        ic.to_ - ic.from_ + 1
    } else {
        ic.dimension_
    }
}

/// `getNorm2(values)`: the sum of squares, in order.
pub fn get_norm2(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &v in values {
        sum += v * v;
    }
    sum
}

/// `highsRelativeDifference(v0, v1)`.
pub fn highs_relative_difference(v0: f64, v1: f64) -> f64 {
    (v0 - v1).abs() / crate::cxx::max(v0, crate::cxx::max(v1, 1.0))
}

/// `nearestPowerOfTwoScale(value)`: `2^-e` where `value = m·2^e` with
/// `|m|` in `(0.5, 1]`. (The original's check of the decomposition is an
/// `assert`, compiled out in the reference.)
pub fn nearest_power_of_two_scale(value: f64) -> f64 {
    let (mut check_x, mut exp_scale) = crate::cxx::math::frexp(value);
    if check_x.abs() == 0.5 {
        check_x *= 2.0;
        exp_scale -= 1;
    }
    let _ = check_x;
    crate::cxx::math::ldexp(1.0, -exp_scale)
}

/// `termIsZero(val, lb, ub, epsilon)`.
pub fn term_is_zero(val: f64, lb: f64, ub: f64, epsilon: f64) -> bool {
    let abs_val = val.abs();
    if abs_val <= f64::MIN_POSITIVE {
        return true;
    }
    abs_val <= epsilon && abs_val * crate::cxx::max(lb.abs(), ub.abs()) <= epsilon
}

// ----------------------------------------------- analysis and statistics --

use crate::cxx::cast::{f64_to_highs_int, f64_to_i32};
use crate::cxx::libm;
use crate::io::highs_io::{highs_format_to_string, highs_log_dev, highs_report_dev_info_bytes, HighsLogOptions};
use crate::lp_data::hconst::{HighsLogType, K_HIGHS_I_INF, K_HIGHS_INF};

/// A format string with `{H}` replaced by `HIGHSINT_FORMAT`.
pub(crate) fn hf(s: &str) -> String {
    s.replace("{H}", HIGHSINT_FORMAT)
}

fn dev_line(log_options: Option<&HighsLogOptions>, line: &[u8]) {
    highs_report_dev_info_bytes(log_options, line);
}

/// `analyseVectorValues(log_options, message, vecDim, vec,
/// analyseValueList, model_name)` for doubles: a developer report of the
/// magnitudes, infinities and (optionally) the first ten distinct values.
pub fn analyse_vector_values(
    log_options: Option<&HighsLogOptions>,
    message: &[u8],
    vec_dim: HighsInt,
    vec: &[f64],
    analyse_value_list: bool,
    model_name: &[u8],
) {
    if vec_dim == 0 {
        return;
    }
    let log10 = libm::log(10.0);
    const N_VK: HighsInt = 20;
    let mut n_nz: HighsInt = 0;
    let mut n_pos_inf_v: HighsInt = 0;
    let mut n_neg_inf_v: HighsInt = 0;
    let mut pos_vk: Vec<HighsInt> = vec![0; N_VK as usize + 1];
    let mut neg_vk: Vec<HighsInt> = vec![0; N_VK as usize + 1];
    const VLS_MX_Z: HighsInt = 10;
    let mut vls_k: Vec<HighsInt> = vec![0; VLS_MX_Z as usize];
    let mut vls_v: Vec<f64> = vec![0.0; VLS_MX_Z as usize];
    const PLUS_ONE_IX: usize = 0;
    const MINUS_ONE_IX: usize = 1;
    let mut excess_vls_v = false;
    let mut vls_z: HighsInt = 2;
    vls_v[PLUS_ONE_IX] = 1.0;
    vls_v[MINUS_ONE_IX] = -1.0;
    let mut min_abs_value = K_HIGHS_INF;
    let mut max_abs_value = 0.0;
    for ix in 0..vec_dim as usize {
        let v = vec[ix];
        let abs_v = v.abs();
        // `if (absV)`: NaN counts as nonzero here.
        if abs_v != 0.0 {
            min_abs_value = crate::cxx::min(abs_v, min_abs_value);
            max_abs_value = crate::cxx::max(abs_v, max_abs_value);
        }
        if abs_v > 0.0 {
            n_nz += 1;
            if highs_is_infinity(-v) {
                n_neg_inf_v += 1;
            } else if highs_is_infinity(v) {
                n_pos_inf_v += 1;
            } else {
                let log10_v: HighsInt = if abs_v == 1.0 {
                    0
                } else if abs_v == 10.0 {
                    1
                } else if abs_v == 100.0 {
                    2
                } else if abs_v == 1000.0 {
                    3
                } else {
                    f64_to_highs_int(libm::log(abs_v) / log10)
                };
                if log10_v >= 0 {
                    pos_vk[log10_v.min(N_VK) as usize] += 1;
                } else {
                    neg_vk[(-log10_v).min(N_VK) as usize] += 1;
                }
            }
        }
        if analyse_value_list {
            if v == 1.0 {
                vls_k[PLUS_ONE_IX] += 1;
            } else if v == -1.0 {
                vls_k[MINUS_ONE_IX] += 1;
            } else {
                let mut fd_ix: HighsInt = -1;
                for jx in 2..vls_z {
                    if v == vls_v[jx as usize] {
                        fd_ix = jx;
                        break;
                    }
                }
                if fd_ix == -1 {
                    if vls_z < VLS_MX_Z {
                        fd_ix = vls_z;
                        vls_v[fd_ix as usize] = v;
                        vls_k[fd_ix as usize] += 1;
                        vls_z += 1;
                    } else {
                        excess_vls_v = true;
                    }
                } else {
                    vls_k[fd_ix as usize] += 1;
                }
            }
        }
    }
    if n_nz == 0 {
        min_abs_value = 0.0;
    }
    // The stringstream: the message is repeated, and "%%" stays as two
    // characters because the text is passed as a `%s` argument.
    let mut ss: Vec<u8> = Vec::new();
    ss.extend_from_slice(message);
    ss.extend_from_slice(b" of dimension ");
    ss.extend_from_slice(vec_dim.to_string().as_bytes());
    if n_nz < vec_dim {
        ss.extend_from_slice(message);
        ss.extend_from_slice(b" with ");
        ss.extend_from_slice(n_nz.to_string().as_bytes());
        ss.extend_from_slice(b" nonzeros (");
        let pct = f64_to_i32(1e2 * n_nz as f64 / vec_dim as f64);
        ss.extend_from_slice(pct.to_string().as_bytes());
        ss.extend_from_slice(b"%%)");
    }
    dev_line(
        log_options,
        &highs_format_to_string(
            "%s: values in [%.2g, %.2g]\n",
            &[Arg::S(&ss), Arg::F(min_abs_value), Arg::F(max_abs_value)],
        ),
    );
    if n_neg_inf_v > 0 {
        dev_line(log_options, &highs_format_to_string(&hf("%12{H} values are -Inf\n"), &[hi(n_neg_inf_v)]));
    }
    if n_pos_inf_v > 0 {
        dev_line(log_options, &highs_format_to_string(&hf("%12{H} values are +Inf\n"), &[hi(n_pos_inf_v)]));
    }
    let k = N_VK;
    let v_k = pos_vk[k as usize];
    if v_k > 0 {
        dev_line(
            log_options,
            &highs_format_to_string(&hf("%12{H} values satisfy 10^(%3{H}) <= v < Inf\n"), &[hi(v_k), hi(k)]),
        );
    }
    let fmt_range = hf("%12{H} values satisfy 10^(%3{H}) <= v < 10^(%3{H})\n");
    let mut k = N_VK - 1;
    while k >= 0 {
        let v_k = pos_vk[k as usize];
        if v_k > 0 {
            dev_line(log_options, &highs_format_to_string(&fmt_range, &[hi(v_k), hi(k - 1), hi(k)]));
        }
        k -= 1;
    }
    for k in 1..=N_VK {
        let v_k = neg_vk[k as usize];
        if v_k > 0 {
            dev_line(log_options, &highs_format_to_string(&fmt_range, &[hi(v_k), hi(-k - 1), hi(-k)]));
        }
    }
    let v_k = vec_dim - n_nz;
    if v_k > 0 {
        dev_line(log_options, &highs_format_to_string(&hf("%12{H} values are zero\n"), &[hi(v_k)]));
    }
    if analyse_value_list {
        dev_line(log_options, &highs_format_to_string("           Value distribution:", &[]));
        if excess_vls_v {
            dev_line(log_options, &highs_format_to_string(&hf(" More than %{H} different values"), &[hi(vls_z)]));
        }
        dev_line(log_options, &highs_format_to_string("\n            Value        Count\n", &[]));
        for ix in 0..vls_z as usize {
            if vls_k[ix] == 0 {
                continue;
            }
            let pct = f64_to_highs_int((100.0 * vls_k[ix] as f64) / vec_dim as f64 + 0.5);
            dev_line(
                log_options,
                &highs_format_to_string(
                    &hf("     %12g %12{H} (%3{H}%%)\n"),
                    &[Arg::F(vls_v[ix]), hi(vls_k[ix]), hi(pct)],
                ),
            );
        }
        dev_line(
            log_options,
            &highs_format_to_string(&hf("grep_value_distrib,%s,%{H}"), &[Arg::S(model_name), hi(vls_z)]),
        );
        dev_line(log_options, &highs_format_to_string(",", &[]));
        if excess_vls_v {
            dev_line(log_options, &highs_format_to_string("!", &[]));
        }
        for ix in 0..vls_z as usize {
            dev_line(log_options, &highs_format_to_string(",%g", &[Arg::F(vls_v[ix])]));
        }
        dev_line(log_options, &highs_format_to_string("\n", &[]));
    }
}

/// `analyseVectorValues(log_options, message, vecDim, vec, model_name)` for
/// integers: the first ten distinct values, sorted. `%d` receives
/// `HighsInt` values here, so a 64-bit build prints their low 32 bits (H28).
pub fn analyse_vector_values_int(
    log_options: Option<&HighsLogOptions>,
    message: &[u8],
    vec_dim: HighsInt,
    vec: &[HighsInt],
    _model_name: &[u8],
) {
    if vec_dim == 0 {
        return;
    }
    const VLS_MX_Z: HighsInt = 10;
    let mut vls: Vec<(HighsInt, HighsInt)> = Vec::new();
    let mut excess_vls_v = false;
    let mut vls_z: HighsInt = 0;
    let mut min_value: HighsInt = K_HIGHS_I_INF;
    let mut max_value: HighsInt = 0;
    let mut n_nz: HighsInt = 0;
    for ix in 0..vec_dim as usize {
        let v = vec[ix];
        min_value = v.min(min_value);
        max_value = v.max(max_value);
        if v != 0 {
            n_nz += 1;
        }
        let mut fd_ix: HighsInt = -1;
        for jx in 0..vls_z {
            if v == vls[jx as usize].0 {
                fd_ix = jx;
                break;
            }
        }
        if fd_ix == -1 {
            if vls_z < VLS_MX_Z {
                vls.push((v, 1));
                vls_z += 1;
            } else {
                excess_vls_v = true;
            }
        } else {
            vls[fd_ix as usize].1 += 1;
        }
    }
    crate::cxx::algo::std_sort(&mut vls, |a, b| a < b);
    let i32a = |v: HighsInt| Arg::I(v as i32 as i64);
    dev_line(
        log_options,
        &highs_format_to_string(
            "%s of dimension %d with %d nonzeros (%3d%%) in [%d, %d]\n",
            &[
                Arg::S(message),
                i32a(vec_dim),
                i32a(n_nz),
                i32a(100i64.wrapping_mul(n_nz as i64) as HighsInt / vec_dim),
                i32a(min_value),
                i32a(max_value),
            ],
        ),
    );
    dev_line(log_options, &highs_format_to_string("           Value distribution:", &[]));
    if excess_vls_v {
        dev_line(log_options, &highs_format_to_string(&hf(" More than %{H} different values"), &[hi(vls_z)]));
    }
    dev_line(log_options, &highs_format_to_string("\n            Value        Count\n", &[]));
    for ix in 0..vls_z as usize {
        if vls[ix].1 == 0 {
            continue;
        }
        let pct = f64_to_highs_int((100.0 * vls[ix].1 as f64) / vec_dim as f64 + 0.5);
        dev_line(
            log_options,
            &highs_format_to_string("     %12d %12d (%3d%%)\n", &[i32a(vls[ix].0), i32a(vls[ix].1), i32a(pct)]),
        );
    }
}

/// `analyseMatrixSparsity(log_options, message, numCol, numRow, Astart,
/// Aindex)`. Domain: `num_row >= 1` when `num_col >= 1` (the original reads
/// `rowCatK[-1]` and divides by zero otherwise).
pub fn analyse_matrix_sparsity(
    log_options: &HighsLogOptions,
    message: &[u8],
    num_col: HighsInt,
    num_row: HighsInt,
    a_start: &[HighsInt],
    a_index: &[HighsInt],
) {
    if num_col == 0 {
        return;
    }
    let mut row_count: Vec<HighsInt> = vec![0; num_row as usize];
    let mut col_count: Vec<HighsInt> = vec![0; num_col as usize];
    for col in 0..num_col as usize {
        col_count[col] = a_start[col + 1] - a_start[col];
        for el in a_start[col]..a_start[col + 1] {
            row_count[a_index[el as usize] as usize] += 1;
        }
    }
    analyse_vector_values_int(Some(log_options), b"Column counts", num_col, &col_count, b"");
    analyse_vector_values_int(Some(log_options), b"Row counts", num_row, &row_count, b"");

    const MAX_CAT: usize = 10;
    let mut cat_v: Vec<HighsInt> = vec![0; MAX_CAT + 1];
    let mut row_cat_k: Vec<HighsInt> = vec![0; MAX_CAT + 1];
    let mut col_cat_k: Vec<HighsInt> = vec![0; MAX_CAT + 1];
    cat_v[1] = 1;
    for cat in 2..MAX_CAT + 1 {
        cat_v[cat] = 2 * cat_v[cat - 1];
    }
    let mut max_row_count: HighsInt = 0;
    let mut max_col_count: HighsInt = 0;
    let category = |count: HighsInt| -> usize {
        for cat in 0..MAX_CAT - 1 {
            if count < cat_v[cat + 1] {
                return cat;
            }
        }
        MAX_CAT
    };
    for col in 0..num_col as usize {
        max_col_count = crate::cxx::max(col_count[col], max_col_count);
        col_cat_k[category(col_count[col])] += 1;
    }
    for row in 0..num_row as usize {
        max_row_count = crate::cxx::max(row_count[row], max_row_count);
        row_cat_k[category(row_count[row])] += 1;
    }
    highs_log_dev(log_options, HighsLogType::Info, "\n%s\n\n", &[Arg::S(message)]);
    let report = |cat_k: &[HighsInt], dim: HighsInt, what: &str| {
        let mut last_rp_cat: i64 = -1;
        for cat in 0..MAX_CAT + 1 {
            if cat_k[cat] != 0 {
                last_rp_cat = cat as i64;
            }
        }
        if cat_k[MAX_CAT] != 0 {
            last_rp_cat = MAX_CAT as i64;
        }
        let pct_of = |count: HighsInt| -> HighsInt {
            let mut v = (100i64.wrapping_mul(count as i64) as HighsInt) as f64;
            v = v / dim as f64 + 0.5;
            f64_to_highs_int(v)
        };
        let range_fmt = hf(&format!("%12{{H}} (%3{{H}}%%) {what} of count in [%3{{H}}, %3{{H}}]\n"));
        for cat in 0..last_rp_cat.max(0) as usize {
            highs_log_dev(
                log_options,
                HighsLogType::Info,
                &range_fmt,
                &[hi(cat_k[cat]), hi(pct_of(cat_k[cat])), hi(cat_v[cat]), hi(cat_v[cat + 1] - 1)],
            );
        }
        // `cat_k[-1]` in the original when nothing was counted (no rows):
        // noted, and the report is skipped.
        let Ok(cat) = usize::try_from(last_rp_cat) else {
            crate::cxx::ub::note("analyseMatrixSparsity reads catK[-1] for an empty dimension");
            return;
        };
        let pct = pct_of(cat_k[cat]);
        if cat == MAX_CAT {
            highs_log_dev(
                log_options,
                HighsLogType::Info,
                &hf(&format!("%12{{H}} (%3{{H}}%%) {what} of count in [%3{{H}}, inf]\n")),
                &[hi(cat_k[cat]), hi(pct), hi(cat_v[cat])],
            );
        } else {
            highs_log_dev(
                log_options,
                HighsLogType::Info,
                &range_fmt,
                &[hi(cat_k[cat]), hi(pct), hi(cat_v[cat]), hi(cat_v[cat + 1] - 1)],
            );
        }
    };
    report(&col_cat_k, num_col, "columns");
    highs_log_dev(
        log_options,
        HighsLogType::Info,
        &hf("Max count is %{H} / %{H}\n\n"),
        &[hi(max_col_count), hi(num_row)],
    );
    report(&row_cat_k, num_row, "   rows");
    highs_log_dev(log_options, HighsLogType::Info, &hf("Max count is %{H} / %{H}\n"), &[hi(max_row_count), hi(num_col)]);
}

/// `HighsValueDistribution`. The scalars have no initialisers in the
/// original; they are zero here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsValueDistribution {
    pub distribution_name_: Vec<u8>,
    pub value_name_: Vec<u8>,
    pub num_count_: HighsInt,
    pub num_zero_: HighsInt,
    pub num_one_: HighsInt,
    pub min_value_: f64,
    pub max_value_: f64,
    pub limit_: Vec<f64>,
    pub count_: Vec<HighsInt>,
    pub sum_count_: HighsInt,
}

/// `initialiseValueDistribution(...)`. Domain: `base_value_limit > 1`
/// (asserted in the original).
pub fn initialise_value_distribution(
    distribution_name: &[u8],
    value_name: &[u8],
    min_value_limit: f64,
    max_value_limit: f64,
    base_value_limit: f64,
    value_distribution: &mut HighsValueDistribution,
) -> bool {
    value_distribution.distribution_name_ = distribution_name.to_vec();
    value_distribution.value_name_ = value_name.to_vec();
    if min_value_limit <= 0.0 {
        return false;
    }
    if max_value_limit < min_value_limit {
        return false;
    }
    let num_count: HighsInt = if min_value_limit == max_value_limit {
        1
    } else {
        if base_value_limit <= 0.0 {
            return false;
        }
        let log_ratio = libm::log(max_value_limit / min_value_limit);
        let log_base_value_limit = libm::log(base_value_limit);
        f64_to_highs_int(log_ratio / log_base_value_limit + 1.0)
    };
    value_distribution.count_ = vec![0; (num_count + 1) as usize];
    value_distribution.limit_ = vec![0.0; num_count as usize];
    value_distribution.limit_[0] = min_value_limit;
    for i in 1..num_count as usize {
        value_distribution.limit_[i] = base_value_limit * value_distribution.limit_[i - 1];
    }
    value_distribution.num_count_ = num_count;
    value_distribution.num_zero_ = 0;
    value_distribution.num_one_ = 0;
    value_distribution.min_value_ = K_HIGHS_INF;
    value_distribution.max_value_ = 0.0;
    value_distribution.sum_count_ = 0;
    true
}

/// `updateValueDistribution(value, value_distribution)`.
pub fn update_value_distribution(value: f64, vd: &mut HighsValueDistribution) -> bool {
    if vd.num_count_ < 0 {
        return false;
    }
    vd.sum_count_ += 1;
    let abs_value = value.abs();
    vd.min_value_ = crate::cxx::min(abs_value, vd.min_value_);
    vd.max_value_ = crate::cxx::max(abs_value, vd.max_value_);
    if abs_value == 0.0 {
        vd.num_zero_ += 1;
        return true;
    }
    if abs_value == 1.0 {
        vd.num_one_ += 1;
        return true;
    }
    for i in 0..vd.num_count_ as usize {
        if abs_value < vd.limit_[i] {
            vd.count_[i] += 1;
            return true;
        }
    }
    vd.count_[vd.num_count_ as usize] += 1;
    true
}

/// `doublePercentage(of, in)`.
pub fn double_percentage(of: HighsInt, in_: HighsInt) -> f64 {
    (100.0 * of as f64) / in_ as f64
}

/// `integerPercentage(of, in)`.
pub fn integer_percentage(of: HighsInt, in_: HighsInt) -> HighsInt {
    let double_percentage = (100.0 * of as f64) / in_ as f64 + 0.4999;
    f64_to_highs_int(double_percentage)
}

/// `logValueDistribution(log_options, value_distribution, mu)`.
pub fn log_value_distribution(log_options: &HighsLogOptions, vd: &HighsValueDistribution, mu: HighsInt) -> bool {
    if vd.sum_count_ <= 0 {
        return false;
    }
    let num_count = vd.num_count_;
    if num_count < 0 {
        return false;
    }
    let info = HighsLogType::Info;
    let dev = |fmt: &str, args: &[Arg]| highs_log_dev(log_options, info, fmt, args);
    if !vd.distribution_name_.is_empty() {
        dev("\n%s\n", &[Arg::S(&vd.distribution_name_)]);
    }
    let value_name: &[u8] = &vd.value_name_;
    let mut not_reported_ones = true;
    let mut sum_count = vd.num_zero_ + vd.num_one_;
    let min_value = vd.min_value_;
    for i in 0..(num_count + 1) as usize {
        sum_count += vd.count_[i];
    }
    if sum_count == 0 {
        return false;
    }
    dev("Min value = %g\n", &[Arg::F(min_value)]);
    let corr1 = hf("  corresponding to  %10{H} / %10{H}\n");
    dev("     Minimum %svalue is %10.4g", &[Arg::S(value_name), Arg::F(min_value)]);
    if mu > 0 {
        dev(&corr1, &[hi(f64_to_highs_int(min_value * mu as f64)), hi(mu)]);
    } else {
        dev("\n", &[]);
    }
    dev("     Maximum %svalue is %10.4g", &[Arg::S(value_name), Arg::F(vd.max_value_)]);
    if mu > 0 {
        dev(&corr1, &[hi(f64_to_highs_int(vd.max_value_ * mu as f64)), hi(mu)]);
    } else {
        dev("\n", &[]);
    }
    let mut sum_report_count: HighsInt = 0;
    let pct = |count: HighsInt| f64_to_highs_int(double_percentage(count, sum_count));
    let ones_fmt = hf("%12{H} %svalues (%3{H}%%) are             %10.4g");
    let mut count = vd.num_zero_;
    if count != 0 {
        dev(
            &hf("%12{H} %svalues (%3{H}%%) are %10.4g\n"),
            &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(0.0)],
        );
        sum_report_count += count;
    }
    count = vd.count_[0];
    if count != 0 {
        dev(
            &hf("%12{H} %svalues (%3{H}%%) in (%10.4g, %10.4g)"),
            &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(0.0), Arg::F(vd.limit_[0])],
        );
        sum_report_count += count;
        if mu > 0 {
            dev(
                &hf(" corresponding to (%10{H}, %10{H})\n"),
                &[hi(0), hi(f64_to_highs_int(vd.limit_[0] * mu as f64))],
            );
        } else {
            dev("\n", &[]);
        }
    }
    for i in 1..num_count as usize {
        if not_reported_ones && vd.limit_[i - 1] >= 1.0 {
            count = vd.num_one_;
            if count != 0 {
                dev(&ones_fmt, &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(1.0)]);
                sum_report_count += count;
                if mu > 0 {
                    dev(&hf(" corresponding to %10{H}\n"), &[hi(mu)]);
                } else {
                    dev("\n", &[]);
                }
            }
            not_reported_ones = false;
        }
        count = vd.count_[i];
        if count != 0 {
            dev(
                &hf("%12{H} %svalues (%3{H}%%) in [%10.4g, %10.4g)"),
                &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(vd.limit_[i - 1]), Arg::F(vd.limit_[i])],
            );
            sum_report_count += count;
            if mu > 0 {
                dev(
                    &hf(" corresponding to [%10{H}, %10{H})\n"),
                    &[
                        hi(f64_to_highs_int(vd.limit_[i - 1] * mu as f64)),
                        hi(f64_to_highs_int(vd.limit_[i] * mu as f64)),
                    ],
                );
            } else {
                dev("\n", &[]);
            }
        }
    }
    let corr_ones = hf("  corresponding to  %10{H}\n");
    if not_reported_ones && vd.limit_[(num_count - 1) as usize] >= 1.0 {
        count = vd.num_one_;
        if count != 0 {
            dev(&ones_fmt, &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(1.0)]);
            sum_report_count += count;
            if mu > 0 {
                dev(&corr_ones, &[hi(mu)]);
            } else {
                dev("\n", &[]);
            }
        }
        not_reported_ones = false;
    }
    count = vd.count_[num_count as usize];
    if count != 0 {
        dev(
            &hf("%12{H} %svalues (%3{H}%%) in [%10.4g,        inf)"),
            &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(vd.limit_[(num_count - 1) as usize])],
        );
        sum_report_count += count;
        if mu > 0 {
            dev(
                &hf(" corresponding to [%10{H},        inf)\n"),
                &[hi(f64_to_highs_int(vd.limit_[(num_count - 1) as usize] * mu as f64))],
            );
        } else {
            dev("\n", &[]);
        }
    }
    if not_reported_ones {
        count = vd.num_one_;
        if count != 0 {
            dev(&ones_fmt, &[hi(count), Arg::S(value_name), hi(pct(count)), Arg::F(1.0)]);
            sum_report_count += count;
            if mu > 0 {
                dev(&corr_ones, &[hi(mu)]);
            } else {
                dev("\n", &[]);
            }
        }
    }
    dev(&hf("%12{H} %svalues\n"), &[hi(sum_count), Arg::S(value_name)]);
    if sum_report_count != sum_count {
        dev(
            &hf("ERROR: %{H} = sum_report_count != sum_count = %{H}\n"),
            &[hi(sum_report_count), hi(sum_count)],
        );
    }
    true
}

pub const AWFUL_REGRESSION_ERROR: f64 = 2.0;
pub const BAD_REGRESSION_ERROR: f64 = 0.2;
pub const FAIR_REGRESSION_ERROR: f64 = 0.02;

/// `HighsScatterData`. The fields have no initialisers in the original, and
/// `initialiseScatterData` leaves the regression coefficients and errors
/// unset (H27); they are zero here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsScatterData {
    pub max_num_point_: HighsInt,
    pub num_point_: HighsInt,
    pub last_point_: HighsInt,
    pub value0_: Vec<f64>,
    pub value1_: Vec<f64>,
    pub have_regression_coeff_: bool,
    pub linear_coeff0_: f64,
    pub linear_coeff1_: f64,
    pub linear_regression_error_: f64,
    pub log_coeff0_: f64,
    pub log_coeff1_: f64,
    pub log_regression_error_: f64,
    pub num_error_comparison_: HighsInt,
    pub num_awful_linear_: HighsInt,
    pub num_awful_log_: HighsInt,
    pub num_bad_linear_: HighsInt,
    pub num_bad_log_: HighsInt,
    pub num_fair_linear_: HighsInt,
    pub num_fair_log_: HighsInt,
    pub num_better_linear_: HighsInt,
    pub num_better_log_: HighsInt,
}

/// `initialiseScatterData(max_num_point, scatter_data)`.
pub fn initialise_scatter_data(max_num_point: HighsInt, sd: &mut HighsScatterData) -> bool {
    if max_num_point < 1 {
        return false;
    }
    sd.max_num_point_ = max_num_point;
    sd.num_point_ = 0;
    sd.last_point_ = -1;
    sd.value0_.resize(max_num_point as usize, 0.0);
    sd.value1_.resize(max_num_point as usize, 0.0);
    sd.have_regression_coeff_ = false;
    sd.num_error_comparison_ = 0;
    sd.num_awful_linear_ = 0;
    sd.num_awful_log_ = 0;
    sd.num_bad_linear_ = 0;
    sd.num_bad_log_ = 0;
    sd.num_fair_linear_ = 0;
    sd.num_fair_log_ = 0;
    sd.num_better_linear_ = 0;
    sd.num_better_log_ = 0;
    true
}

/// `updateScatterData(value0, value1, scatter_data)`: a ring buffer.
pub fn update_scatter_data(value0: f64, value1: f64, sd: &mut HighsScatterData) -> bool {
    if value0 <= 0.0 || value1 <= 0.0 {
        return false;
    }
    sd.num_point_ += 1;
    sd.last_point_ += 1;
    if sd.last_point_ == sd.max_num_point_ {
        sd.last_point_ = 0;
    }
    sd.value0_[sd.last_point_ as usize] = value0;
    sd.value1_[sd.last_point_ as usize] = value1;
    true
}

/// `regressScatterData(scatter_data)`: linear and log-log least squares.
/// The first pass starts at `last_point_` and the second stops before it,
/// as in the original.
pub fn regress_scatter_data(sd: &mut HighsScatterData) -> bool {
    if sd.num_point_ < 5 {
        return true;
    }
    let mut sum_log_x = 0.0;
    let mut sum_log_y = 0.0;
    let mut sum_log_xlog_x = 0.0;
    let mut sum_log_xlog_y = 0.0;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xx = 0.0;
    let mut sum_xy = 0.0;
    let mut point_num: HighsInt = 0;
    for pass in 0..2 {
        let (from_point, to_point) = if pass == 0 {
            (sd.last_point_, crate::cxx::min(sd.num_point_, sd.max_num_point_))
        } else {
            (0, sd.last_point_)
        };
        for point in from_point..to_point {
            point_num += 1;
            let x = sd.value0_[point as usize];
            let y = sd.value1_[point as usize];
            sum_x += x;
            sum_y += y;
            sum_xx += x * x;
            sum_xy += x * y;
            let log_x = libm::log(x);
            let log_y = libm::log(y);
            sum_log_x += log_x;
            sum_log_y += log_y;
            sum_log_xlog_x += log_x * log_x;
            sum_log_xlog_y += log_x * log_y;
        }
    }
    let double_num = 1.0 * point_num as f64;
    let mut det = double_num * sum_xx - sum_x * sum_x;
    if det.abs() < 1e-8 {
        return true;
    }
    sd.linear_coeff0_ = (sum_xx * sum_y - sum_x * sum_xy) / det;
    sd.linear_coeff1_ = (-sum_x * sum_y + double_num * sum_xy) / det;
    det = double_num * sum_log_xlog_x - sum_log_x * sum_log_x;
    if det.abs() < 1e-8 {
        return true;
    }
    sd.log_coeff0_ = (sum_log_xlog_x * sum_log_y - sum_log_x * sum_log_xlog_y) / det;
    sd.log_coeff0_ = libm::exp(sd.log_coeff0_);
    sd.log_coeff1_ = (-sum_log_x * sum_log_y + double_num * sum_log_xlog_y) / det;
    sd.have_regression_coeff_ = true;
    if sd.num_point_ < sd.max_num_point_ {
        return true;
    }
    sd.num_error_comparison_ += 1;
    compute_scatter_data_regression_error(sd, false);
    let linear_error = sd.linear_regression_error_;
    let log_error = sd.log_regression_error_;
    // `report_awful_error` is a compile-time `false` in the original.
    if linear_error > AWFUL_REGRESSION_ERROR || log_error > AWFUL_REGRESSION_ERROR {
        if linear_error > AWFUL_REGRESSION_ERROR {
            sd.num_awful_linear_ += 1;
        }
        if log_error > AWFUL_REGRESSION_ERROR {
            sd.num_awful_log_ += 1;
        }
    }
    if linear_error > BAD_REGRESSION_ERROR {
        sd.num_bad_linear_ += 1;
    }
    if log_error > BAD_REGRESSION_ERROR {
        sd.num_bad_log_ += 1;
    }
    if linear_error > FAIR_REGRESSION_ERROR {
        sd.num_fair_linear_ += 1;
    }
    if log_error > FAIR_REGRESSION_ERROR {
        sd.num_fair_log_ += 1;
    }
    if linear_error < log_error {
        sd.num_better_linear_ += 1;
    } else if linear_error > log_error {
        sd.num_better_log_ += 1;
    }
    true
}

/// `predictFromScatterData(scatter_data, value0, predicted_value1,
/// log_regression)`.
pub fn predict_from_scatter_data(
    sd: &HighsScatterData,
    value0: f64,
    predicted_value1: &mut f64,
    log_regression: bool,
) -> bool {
    if !sd.have_regression_coeff_ {
        return false;
    }
    if log_regression {
        *predicted_value1 = sd.log_coeff0_ * libm::pow(value0, sd.log_coeff1_);
    } else {
        *predicted_value1 = sd.linear_coeff0_ + sd.linear_coeff1_ * value0;
    }
    true
}

/// `computeScatterDataRegressionError(scatter_data, print)`.
pub fn compute_scatter_data_regression_error(sd: &mut HighsScatterData, print: bool) -> bool {
    if !sd.have_regression_coeff_ {
        return false;
    }
    if sd.num_point_ < sd.max_num_point_ {
        return false;
    }
    let row_fmt = hf("%5{H} %10.4g %10.4g %10.4g %10.4g\n");
    let mut errors = [0.0f64; 2];
    for (pass, log_regression) in [(0usize, true), (1usize, false)] {
        if print {
            if log_regression {
                printf("Log regression\nPoint     Value0     Value1 PredValue1      Error\n", &[]);
            } else {
                printf("Linear regression\nPoint     Value0     Value1 PredValue1      Error\n", &[]);
            }
        }
        let mut sum_error = 0.0;
        for point in 0..sd.max_num_point_ {
            let value0 = sd.value0_[point as usize];
            let value1 = sd.value1_[point as usize];
            let mut predicted_value1 = 0.0;
            if predict_from_scatter_data(sd, value0, &mut predicted_value1, log_regression) {
                let error = (predicted_value1 - value1).abs();
                if print {
                    printf(
                        &row_fmt,
                        &[hi(point), Arg::F(value0), Arg::F(value1), Arg::F(predicted_value1), Arg::F(error)],
                    );
                }
                sum_error += error;
            }
        }
        if print {
            printf("                                       %10.4g\n", &[Arg::F(sum_error)]);
        }
        errors[pass] = sum_error;
    }
    sd.log_regression_error_ = errors[0];
    sd.linear_regression_error_ = errors[1];
    true
}

/// `printScatterData(name, scatter_data)`. Before any regression the
/// coefficients printed are uninitialised in the original (H27).
pub fn print_scatter_data(name: &[u8], sd: &HighsScatterData) -> bool {
    if sd.num_point_ == 0 {
        return true;
    }
    let mut point_num: HighsInt = 0;
    printf("%s scatter data\n", &[Arg::S(name)]);
    let to_point = crate::cxx::min(sd.num_point_, sd.max_num_point_);
    let row_fmt = hf("%{H},%10.4g,%10.4g,%{H}\n");
    for point in sd.last_point_ + 1..to_point {
        point_num += 1;
        printf(
            &row_fmt,
            &[hi(point), Arg::F(sd.value0_[point as usize]), Arg::F(sd.value1_[point as usize]), hi(point_num)],
        );
    }
    for point in 0..=sd.last_point_ {
        point_num += 1;
        printf(
            &row_fmt,
            &[hi(point), Arg::F(sd.value0_[point as usize]), Arg::F(sd.value1_[point as usize]), hi(point_num)],
        );
    }
    printf(
        "Linear regression coefficients,%10.4g,%10.4g\n",
        &[Arg::F(sd.linear_coeff0_), Arg::F(sd.linear_coeff1_)],
    );
    printf(
        "Log    regression coefficients,%10.4g,%10.4g\n",
        &[Arg::F(sd.log_coeff0_), Arg::F(sd.log_coeff1_)],
    );
    true
}

/// `printScatterDataRegressionComparison(name, scatter_data)`.
pub fn print_scatter_data_regression_comparison(name: &[u8], sd: &HighsScatterData) {
    if sd.num_error_comparison_ == 0 {
        return;
    }
    printf("\n%s scatter data regression\n", &[Arg::S(name)]);
    printf(&hf("%10{H} regression error comparisons\n"), &[hi(sd.num_error_comparison_)]);
    let rows: [(&str, HighsInt, f64); 6] = [
        ("awful  linear", sd.num_awful_linear_, AWFUL_REGRESSION_ERROR),
        ("awful  log   ", sd.num_awful_log_, AWFUL_REGRESSION_ERROR),
        ("bad    linear", sd.num_bad_linear_, BAD_REGRESSION_ERROR),
        ("bad    log   ", sd.num_bad_log_, BAD_REGRESSION_ERROR),
        ("fair   linear", sd.num_fair_linear_, FAIR_REGRESSION_ERROR),
        ("fair   log   ", sd.num_fair_log_, FAIR_REGRESSION_ERROR),
    ];
    for (what, count, limit) in rows {
        printf(&hf(&format!("%10{{H}} regression {what} (>%10.4g)\n")), &[hi(count), Arg::F(limit)]);
    }
    printf(&hf("%10{H} regression better linear\n"), &[hi(sd.num_better_linear_)]);
    printf(&hf("%10{H} regression better log\n"), &[hi(sd.num_better_log_)]);
}

/// `fractionality(input, &intval)`: `|input - round(input)|` and the
/// rounded value (C `round`: halves away from zero).
pub fn fractionality(input: f64) -> (f64, f64) {
    let val = input.round();
    ((input - val).abs(), val)
}

/// `infeasibility(lower, value, upper, tolerance)`: the infeasibility
/// beyond the tolerance, and the residual for sums and maxima (no more than
/// the tolerance when there is no infeasibility).
pub fn infeasibility(lower: f64, value: f64, upper: f64, tolerance: f64) -> (f64, f64) {
    let mut residual = 0.0;
    let mut infeasibility = 0.0;
    if value < lower - tolerance {
        infeasibility = lower - value;
    }
    if value > upper + tolerance {
        infeasibility = value - upper;
    }
    if tolerance > 0.0 {
        if value < lower {
            residual = lower - value;
        }
        if value > upper {
            residual = value - upper;
        }
    } else {
        residual = infeasibility;
    }
    if infeasibility == 0.0 {
        residual = crate::cxx::min(residual, tolerance);
    }
    (infeasibility, residual)
}
