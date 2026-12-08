//! Port of `highs/util/HFactorDebug.cpp`: the debug reports of `HFactor`.
//!
//! Several reports run to `num_row` over vectors sized by `num_basic`
//! (`permute`, `iwork`, `basic_index`, the kernel's `mc_start`). When there
//! are fewer basic variables than rows the original reads past their ends;
//! the port notes that with `cxx::ub` and prints 0 for such entries.

use crate::cxx::printf::Arg;
use crate::cxx::ub;
use crate::io::highs_io::{highs_log_dev, HighsLogOptions};
use crate::lp_data::hconst::{HighsLogType, K_HIGHS_DEBUG_LEVEL_CHEAP, K_HIGHS_DEBUG_LEVEL_NONE, K_HIGHS_INF};
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::hf;

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

/// `v[i]`, noting a read past the end.
fn at_i(v: &[HighsInt], i: HighsInt) -> HighsInt {
    match v.get(i as usize) {
        Some(&x) if i >= 0 => x,
        _ => {
            ub::note("HFactorDebug reads an integer past the end of its vector");
            0
        }
    }
}

fn at_d(v: &[f64], i: HighsInt) -> f64 {
    match v.get(i as usize) {
        Some(&x) if i >= 0 => x,
        _ => {
            ub::note("HFactorDebug reads a value past the end of its vector");
            0.0
        }
    }
}

const W: HighsLogType = HighsLogType::Warning;

fn row_of(log_options: &HighsLogOptions, label: &str, n: HighsInt, f: impl Fn(HighsInt) -> HighsInt) {
    highs_log_dev(log_options, W, label, &[]);
    let fmt = hf(" %2{H}");
    for i in 0..n {
        highs_log_dev(log_options, W, &fmt, &[hi(f(i))]);
    }
}

/// `debugReportRankDeficiency(call_id, ...)`.
#[allow(clippy::too_many_arguments)]
pub fn debug_report_rank_deficiency(
    call_id: HighsInt,
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
    num_row: HighsInt,
    permute: &[HighsInt],
    iwork: &[HighsInt],
    basic_index: &[HighsInt],
    rank_deficiency: HighsInt,
    row_with_no_pivot: &[HighsInt],
    col_with_no_pivot: &[HighsInt],
) {
    if highs_debug_level == K_HIGHS_DEBUG_LEVEL_NONE as HighsInt {
        return;
    }
    if call_id == 0 {
        if num_row > 123 {
            return;
        }
        highs_log_dev(log_options, W, "buildRankDeficiency0:", &[]);
        row_of(log_options, "\nIndex  ", num_row, |i| i);
        row_of(log_options, "\nPerm   ", num_row, |i| at_i(permute, i));
        row_of(log_options, "\nIwork  ", num_row, |i| at_i(iwork, i));
        row_of(log_options, "\nBaseI  ", num_row, |i| at_i(basic_index, i));
        highs_log_dev(log_options, W, "\n", &[]);
    } else if call_id == 1 {
        if rank_deficiency > 100 {
            return;
        }
        highs_log_dev(log_options, W, "buildRankDeficiency1:", &[]);
        row_of(log_options, "\nIndex  ", rank_deficiency, |i| i);
        row_of(log_options, "\nrow_with_no_pivot  ", rank_deficiency, |i| at_i(row_with_no_pivot, i));
        row_of(log_options, "\ncol_with_no_pivot  ", rank_deficiency, |i| at_i(col_with_no_pivot, i));
        highs_log_dev(log_options, W, "\n", &[]);
        if num_row > 123 {
            return;
        }
        row_of(log_options, "Index  ", num_row, |i| i);
        row_of(log_options, "\nIwork  ", num_row, |i| at_i(iwork, i));
        highs_log_dev(log_options, W, "\n", &[]);
    } else if call_id == 2 {
        if num_row > 123 {
            return;
        }
        highs_log_dev(log_options, W, "buildRankDeficiency2:", &[]);
        row_of(log_options, "\nIndex  ", num_row, |i| i);
        row_of(log_options, "\nPerm   ", num_row, |i| at_i(permute, i));
        highs_log_dev(log_options, W, "\n", &[]);
    }
}

/// `debugReportRankDeficientASM(...)`.
#[allow(clippy::too_many_arguments)]
pub fn debug_report_rank_deficient_asm(
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
    _num_row: HighsInt,
    mc_start: &[HighsInt],
    mc_count_a: &[HighsInt],
    mc_index: &[HighsInt],
    mc_value: &[f64],
    iwork: &[HighsInt],
    rank_deficiency: HighsInt,
    col_with_no_pivot: &[HighsInt],
    row_with_no_pivot: &[HighsInt],
) {
    if highs_debug_level == K_HIGHS_DEBUG_LEVEL_NONE as HighsInt {
        return;
    }
    if rank_deficiency > 10 {
        return;
    }
    let rd = rank_deficiency.max(0) as usize;
    let mut asm = vec![0.0; rd * rd];
    for j in 0..rank_deficiency {
        let asm_col = at_i(col_with_no_pivot, j);
        let start = at_i(mc_start, asm_col);
        let end = start + at_i(mc_count_a, asm_col);
        for en in start..end {
            let asm_row = at_i(mc_index, en);
            let i = -at_i(iwork, asm_row) - 1;
            if i < 0 || i >= rank_deficiency {
                highs_log_dev(
                    log_options,
                    W,
                    &hf("STRANGE: 0 > i = %{H} || %{H} = i >= rank_deficiency = %{H}\n"),
                    &[hi(i), hi(i), hi(rank_deficiency)],
                );
            } else {
                if at_i(row_with_no_pivot, i) != asm_row {
                    highs_log_dev(
                        log_options,
                        W,
                        &hf("STRANGE: %{H} = row_with_no_pivot[i] != ASMrow = %{H}\n"),
                        &[hi(at_i(row_with_no_pivot, i)), hi(asm_row)],
                    );
                }
                let value = at_d(mc_value, en);
                highs_log_dev(log_options, W, &hf("Setting ASM(%2{H}, %2{H}) = %11.4g\n"), &[hi(i), hi(j), Arg::F(value)]);
                asm[(i + j * rank_deficiency) as usize] = value;
            }
        }
    }
    highs_log_dev(log_options, W, "ASM:                    ", &[]);
    for j in 0..rank_deficiency {
        highs_log_dev(log_options, W, &hf(" %11{H}"), &[hi(j)]);
    }
    highs_log_dev(log_options, W, "\n                        ", &[]);
    for j in 0..rank_deficiency {
        highs_log_dev(log_options, W, &hf(" %11{H}"), &[hi(at_i(col_with_no_pivot, j))]);
    }
    highs_log_dev(log_options, W, "\n                        ", &[]);
    for _ in 0..rank_deficiency {
        highs_log_dev(log_options, W, "------------", &[]);
    }
    highs_log_dev(log_options, W, "\n", &[]);
    for i in 0..rank_deficiency {
        highs_log_dev(log_options, W, &hf("%11{H} %11{H}|"), &[hi(i), hi(at_i(row_with_no_pivot, i))]);
        for j in 0..rank_deficiency {
            highs_log_dev(log_options, W, " %11.4g", &[Arg::F(asm[(i + j * rank_deficiency) as usize])]);
        }
        highs_log_dev(log_options, W, "\n", &[]);
    }
}

/// `debugReportMarkSingC(call_id, ...)`.
pub fn debug_report_mark_sing_c(
    call_id: HighsInt,
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
    num_row: HighsInt,
    iwork: &[HighsInt],
    basic_index: &[HighsInt],
) {
    if highs_debug_level == K_HIGHS_DEBUG_LEVEL_NONE as HighsInt {
        return;
    }
    if num_row > 123 {
        return;
    }
    if call_id == 0 {
        highs_log_dev(log_options, W, "\nMarkSingC1", &[]);
        row_of(log_options, "\nIndex  ", num_row, |i| i);
        row_of(log_options, "\niwork  ", num_row, |i| at_i(iwork, i));
        row_of(log_options, "\nBaseI  ", num_row, |i| at_i(basic_index, i));
    } else if call_id == 1 {
        highs_log_dev(log_options, W, "\nMarkSingC2", &[]);
        row_of(log_options, "\nIndex  ", num_row, |i| i);
        row_of(log_options, "\nNwBaseI", num_row, |i| at_i(basic_index, i));
        highs_log_dev(log_options, W, "\n", &[]);
    }
}

/// `debugLogRankDeficiency(...)`.
#[allow(clippy::too_many_arguments)]
pub fn debug_log_rank_deficiency(
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
    rank_deficiency: HighsInt,
    basis_matrix_num_el: HighsInt,
    invert_num_el: HighsInt,
    kernel_dim: HighsInt,
    kernel_num_el: HighsInt,
    nwork: HighsInt,
) {
    if highs_debug_level == K_HIGHS_DEBUG_LEVEL_NONE as HighsInt {
        return;
    }
    if rank_deficiency == 0 {
        return;
    }
    highs_log_dev(
        log_options,
        W,
        &hf("Rank deficiency %1{H}: basis_matrix (%{H} el); INVERT (%{H} el); kernel (%{H} dim; %{H} el): nwork = %{H}\n"),
        &[hi(rank_deficiency), hi(basis_matrix_num_el), hi(invert_num_el), hi(kernel_dim), hi(kernel_num_el), hi(nwork)],
    );
}

/// `debugPivotValueAnalysis(...)` (its only call is commented out in the
/// original).
pub fn debug_pivot_value_analysis(highs_debug_level: HighsInt, log_options: &HighsLogOptions, num_row: HighsInt, u_pivot_value: &[f64]) {
    if highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
        return;
    }
    let mut min_pivot = K_HIGHS_INF;
    let mut mean_pivot = 0.0;
    let mut max_pivot = 0.0;
    for i_row in 0..num_row {
        let abs_pivot = at_d(u_pivot_value, i_row).abs();
        min_pivot = crate::cxx::min(abs_pivot, min_pivot);
        max_pivot = crate::cxx::max(abs_pivot, max_pivot);
        mean_pivot += crate::cxx::libm::log(abs_pivot);
    }
    mean_pivot = crate::cxx::libm::exp(mean_pivot / num_row as f64);
    if highs_debug_level > K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt || min_pivot < 1e-8 {
        highs_log_dev(
            log_options,
            HighsLogType::Error,
            &hf("InvertPivotAnalysis: %{H} pivots: Min %g; Mean %g; Max %g\n"),
            &[hi(num_row), Arg::F(min_pivot), Arg::F(mean_pivot), Arg::F(max_pivot)],
        );
    }
}
