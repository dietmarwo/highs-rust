//! Port of `highs/lp_data/HighsModelUtils.{h,cpp}`: model bounds analysis,
//! status strings, name checks and normalisation, and the solution writers
//! (raw, sparse, partial, pretty, Glpsol and old raw).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use crate::model::highs_hessian::HighsHessian;
use crate::util::highs_utils::{hf, highs_is_infinity};
use crate::util::stringutil::{trim, K_DEFAULT_NON_CHARS};

/// `findModelObjectiveName(lp, hessian)`: the current objective name if not
/// empty; otherwise `Obj` (or `NoObj` without costs or Hessian), with the
/// pass number appended until it differs from every trimmed row name.
pub fn find_model_objective_name(lp: &HighsLp, hessian: Option<&HighsHessian>) -> Vec<u8> {
    if !lp.objective_name_.is_empty() {
        return lp.objective_name_.clone();
    }
    let mut objective_name: Vec<u8>;
    let mut has_objective = false;
    for i_col in 0..lp.num_col_.max(0) as usize {
        if lp.col_cost_[i_col] != 0.0 {
            has_objective = true;
            break;
        }
    }
    if !has_objective {
        if let Some(h) = hessian {
            has_objective = h.dim_ != 0;
        }
    }
    let mut pass: i64 = 0;
    loop {
        objective_name = if has_objective { b"Obj".to_vec() } else { b"NoObj".to_vec() };
        if lp.row_names_.is_empty() {
            break;
        }
        if pass != 0 {
            objective_name.extend_from_slice(pass.to_string().as_bytes());
        }
        let mut ok_objective_name = true;
        for i_row in 0..lp.num_row_.max(0) as usize {
            let mut trimmed_name = lp.row_names_[i_row].clone();
            trim(&mut trimmed_name, K_DEFAULT_NON_CHARS);
            if objective_name == trimmed_name {
                ok_objective_name = false;
                break;
            }
        }
        if ok_objective_name {
            break;
        }
        pass += 1;
    }
    debug_assert!(!objective_name.is_empty());
    objective_name
}

/// `hasNamesWithSpaces(log_options, col, names)`. The count is passed to
/// `%d` as a `HighsInt`.
pub fn has_names_with_spaces_in(log_options: &HighsLogOptions, col: bool, names: &[Vec<u8>]) -> bool {
    let mut num_names_with_spaces: HighsInt = 0;
    for name in names {
        if name.contains(&b' ') {
            num_names_with_spaces += 1;
        }
    }
    if num_names_with_spaces != 0 {
        highs_log_dev(
            log_options,
            HighsLogType::Info,
            "There are %d %s names with spaces\n",
            &[Arg::I(num_names_with_spaces as i64), Arg::S(if col { b"column" } else { b"row" })],
        );
    }
    num_names_with_spaces > 0
}

/// `hasNamesWithSpaces(log_options, lp)`: columns first, then rows only if
/// no column name has a space.
pub fn has_names_with_spaces(log_options: &HighsLogOptions, lp: &HighsLp) -> bool {
    if has_names_with_spaces_in(log_options, true, &lp.col_names_) {
        return true;
    }
    has_names_with_spaces_in(log_options, false, &lp.row_names_)
}

/// `maxNameLength(names)`.
pub fn max_name_length_of(names: &[Vec<u8>]) -> HighsInt {
    let mut max_name_length: HighsInt = 0;
    for name in names {
        max_name_length = crate::cxx::max(name.len() as HighsInt, max_name_length);
    }
    max_name_length
}

/// `maxNameLength(lp)`.
pub fn max_name_length(lp: &HighsLp) -> HighsInt {
    crate::cxx::max(max_name_length_of(&lp.col_names_), max_name_length_of(&lp.row_names_))
}

// ------------------------------------------------------------- Phase 5 --

/// `analyseModelBounds(log_options, message, numBd, lower, upper)`: counts
/// of free, lower-, upper-bounded, boxed and fixed bounds (developer log).
pub fn analyse_model_bounds(
    log_options: &crate::io::highs_io::HighsLogOptions,
    message: &[u8],
    num_bd: crate::util::highs_int::HighsInt,
    lower: &[f64],
    upper: &[f64],
) {
    use crate::cxx::printf::Arg;
    use crate::io::highs_io::highs_log_dev;
    use crate::lp_data::hconst::HighsLogType;
    use crate::util::highs_utils::{hf, highs_is_infinity};
    if num_bd == 0 {
        return;
    }
    let (mut fr, mut lb, mut ub, mut bx, mut fx) = (0i64, 0i64, 0i64, 0i64, 0i64);
    for ix in 0..num_bd as usize {
        if highs_is_infinity(-lower[ix]) {
            if highs_is_infinity(upper[ix]) {
                fr += 1;
            } else {
                ub += 1;
            }
        } else if highs_is_infinity(upper[ix]) {
            lb += 1;
        } else if lower[ix] < upper[ix] {
            bx += 1;
        } else {
            fx += 1;
        }
    }
    let n = num_bd as i64;
    let info = HighsLogType::Info;
    highs_log_dev(log_options, info, &hf("Analysing %{H} %s bounds\n"), &[Arg::I(n), Arg::S(message)]);
    // `(100 * count) / numBd` in HighsInt arithmetic.
    let pct = |c: i64| -> i64 {
        let p = (100 as crate::util::highs_int::HighsInt).wrapping_mul(c as crate::util::highs_int::HighsInt);
        (p / num_bd) as i64
    };
    for (count, label) in [(fr, "   Free:  "), (lb, "   LB:    "), (ub, "   UB:    "), (bx, "   Boxed: "), (fx, "   Fixed: ")] {
        if count > 0 {
            highs_log_dev(log_options, info, &hf(&format!("{label}%7{{H}} (%3{{H}}%%)\n")), &[Arg::I(count), Arg::I(pct(count))]);
        }
    }
    highs_log_dev(log_options, info, "grep_CharMl,%s,Free,LB,UB,Boxed,Fixed\n", &[Arg::S(message)]);
    highs_log_dev(
        log_options,
        info,
        &hf("grep_CharMl,%{H},%{H},%{H},%{H},%{H},%{H}\n"),
        &[Arg::I(n), Arg::I(fr), Arg::I(lb), Arg::I(ub), Arg::I(bx), Arg::I(fx)],
    );
}

// ---------------------------------------------------- strings and writers --

use crate::io::highs_io::{
    get_filename_ext, highs_double_to_string, highs_fprintf_string, highs_format_to_string, highs_gap_to_string, highs_log_user,
    HighsFileType, LogStream,
};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_solution::{get_lp_kkt_failures, HighsPrimalDualErrors};
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::{HighsBasis, HighsNameHash, HighsSolution, StatusString};
use crate::model::highs_model::HighsModel;
use crate::util::highs_cdouble::HighsCDouble;

/// `kLegalLpFileColRowNameFirstChar` (as bytes: the two quotation marks
/// are UTF-8, so their bytes are legal one by one).
pub const K_LEGAL_LP_FILE_COL_ROW_NAME_FIRST_CHAR: &[u8] =
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.!\"#$%&(),.;?@_\xe2\x80\x98\xe2\x80\x99{}~";
/// `kLegalLpFileColRowNameChar`.
pub const K_LEGAL_LP_FILE_COL_ROW_NAME_CHAR: &[u8] = K_LEGAL_LP_FILE_COL_ROW_NAME_FIRST_CHAR;

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

/// `statusToString(status, lower, upper)`.
pub fn status_to_string(status: HighsBasisStatus, lower: f64, upper: f64) -> &'static str {
    match status {
        HighsBasisStatus::Lower => {
            if lower == upper {
                "FX"
            } else {
                "LB"
            }
        }
        HighsBasisStatus::Basic => "BS",
        HighsBasisStatus::Upper => {
            if lower == upper {
                "FX"
            } else {
                "UB"
            }
        }
        HighsBasisStatus::Zero => "FR",
        HighsBasisStatus::Nonbasic => "NB",
    }
}

/// `typeToString(type)`.
pub fn type_to_string(type_: HighsVarType) -> &'static str {
    match type_ {
        HighsVarType::Continuous => "Continuous",
        HighsVarType::Integer => "Integer   ",
        HighsVarType::SemiContinuous => "Semi-conts",
        HighsVarType::SemiInteger => "Semi-int  ",
        HighsVarType::ImplicitInteger => "ImpliedInt",
    }
}

/// `writeModelBoundSolution(file, log_options, columns, dim, lower, upper,
/// names, have_primal, primal, have_dual, dual, have_basis, status,
/// integrality)`: the pretty listing of columns or rows.
#[allow(clippy::too_many_arguments)]
pub fn write_model_bound_solution(
    file: Option<&LogStream>,
    log_options: &HighsLogOptions,
    columns: bool,
    dim: HighsInt,
    lower: &[f64],
    upper: &[f64],
    names: &[Vec<u8>],
    have_primal: bool,
    primal: &[f64],
    have_dual: bool,
    dual: &[f64],
    have_basis: bool,
    status: &[HighsBasisStatus],
    integrality: Option<&[HighsVarType]>,
) {
    let have_integrality = integrality.is_some();
    highs_fprintf_string(file, log_options, if columns { b"Columns\n" } else { b"Rows\n" });
    let mut ss: Vec<u8> = b"    Index Status        Lower        Upper       Primal         Dual".to_vec();
    if have_integrality {
        ss.extend_from_slice(b"  Type      ");
    }
    ss.extend_from_slice(b"  Name\n");
    highs_fprintf_string(file, log_options, &ss);
    for ix in 0..dim as usize {
        let status_string = if have_basis { status_to_string(status[ix], lower[ix], upper[ix]) } else { "" };
        let mut ss = highs_format_to_string(
            &hf("%9{H}   %4s %12.6g %12.6g"),
            &[hi(ix as HighsInt), Arg::S(status_string.as_bytes()), Arg::F(lower[ix]), Arg::F(upper[ix])],
        );
        if have_primal {
            ss.extend(highs_format_to_string(" %12.6g", &[Arg::F(primal[ix])]));
        } else {
            ss.extend_from_slice(b"             ");
        }
        if have_dual {
            ss.extend(highs_format_to_string(" %12.6g", &[Arg::F(dual[ix])]));
        } else {
            ss.extend_from_slice(b"             ");
        }
        if let Some(t) = integrality {
            ss.extend(highs_format_to_string("  %s", &[Arg::S(type_to_string(t[ix]).as_bytes())]));
        }
        ss.extend(highs_format_to_string("  %-s\n", &[Arg::S(&names[ix])]));
        highs_fprintf_string(file, log_options, &ss);
    }
}

/// `writeModelObjective(file, log_options, model, primal_solution)`.
pub fn write_model_objective(file: Option<&LogStream>, log_options: &HighsLogOptions, model: &HighsModel, primal_solution: &[f64]) {
    let mut objective_value: HighsCDouble = model.lp_.objective_cdouble_value(primal_solution);
    objective_value += model.hessian_.objective_cdouble_value(primal_solution);
    write_objective_value(file, log_options, f64::from(objective_value));
}

/// `writeLpObjective(file, log_options, lp, primal_solution)`.
pub fn write_lp_objective(file: Option<&LogStream>, log_options: &HighsLogOptions, lp: &HighsLp, primal_solution: &[f64]) {
    let objective_value = lp.objective_cdouble_value(primal_solution);
    write_objective_value(file, log_options, f64::from(objective_value));
}

/// `writeObjectiveValue(file, log_options, objective_value)`.
pub fn write_objective_value(file: Option<&LogStream>, log_options: &HighsLogOptions, objective_value: f64) {
    let obj_string = highs_double_to_string(objective_value, K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE);
    let s = highs_format_to_string("Objective %s\n", &[Arg::S(obj_string.as_bytes())]);
    highs_fprintf_string(file, log_options, &s);
}

/// `writeMipBoundGap(file, log_options, mip_dual_bound, mip_gap)`.
pub fn write_mip_bound_gap(file: Option<&LogStream>, log_options: &HighsLogOptions, mip_dual_bound: f64, mip_gap: f64) {
    let t = K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE;
    let s = highs_format_to_string("Objective_bound %s\n", &[Arg::S(highs_double_to_string(mip_dual_bound, t).as_bytes())]);
    highs_fprintf_string(file, log_options, &s);
    let s = highs_format_to_string("MIP_rel_gap %s\n", &[Arg::S(highs_double_to_string(mip_gap, t).as_bytes())]);
    highs_fprintf_string(file, log_options, &s);
}

/// `writePrimalSolution(file, log_options, lp, primal_solution, sparse,
/// partial)`: the column values, all of them or (sparse, partial) the
/// nonzero ones with their indices. The original's `fflush(file)` changes
/// nothing observable here.
pub fn write_primal_solution(
    file: Option<&LogStream>,
    log_options: &HighsLogOptions,
    lp: &HighsLp,
    primal_solution: &[f64],
    sparse: bool,
    partial: bool,
) {
    let have_col_names = !lp.col_names_.is_empty();
    let sparse_or_partial = sparse || partial;
    let mut num_nonzero_primal_value: HighsInt = 0;
    if sparse_or_partial {
        for c in 0..lp.num_col_ as usize {
            if primal_solution[c] != 0.0 {
                num_nonzero_primal_value += 1;
            }
        }
    }
    let num_col_field = if sparse_or_partial { -num_nonzero_primal_value } else { lp.num_col_ };
    let qualifier: Vec<u8> = if sparse_or_partial {
        let mut q = b" ".to_vec();
        q.extend_from_slice(if sparse { K_HIGHS_SPARSE_STRING } else { K_HIGHS_PARTIAL_STRING }.as_bytes());
        q
    } else {
        Vec::new()
    };
    let ss = highs_format_to_string("# Columns %d%s\n", &[int(num_col_field), Arg::S(&qualifier)]);
    highs_fprintf_string(file, log_options, &ss);
    for ix in 0..lp.num_col_ as usize {
        if sparse_or_partial && primal_solution[ix] == 0.0 {
            continue;
        }
        let val_string = highs_double_to_string(primal_solution[ix], K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE);
        let name: &[u8] = if have_col_names { &lp.col_names_[ix] } else { b"NoName" };
        let mut ss = highs_format_to_string("%-s %s", &[Arg::S(name), Arg::S(val_string.as_bytes())]);
        if sparse_or_partial {
            ss.extend(highs_format_to_string(" %d", &[Arg::I(ix as i32 as i64)]));
        }
        ss.push(b'\n');
        highs_fprintf_string(file, log_options, &ss);
    }
}

/// `writeModelSolution(file, log_options, model, model_status, solution,
/// info, sparse, partial)`: the raw (or sparse, partial) solution file.
/// Domain: names of the LP's dimensions.
#[allow(clippy::too_many_arguments)]
pub fn write_model_solution(
    file: Option<&LogStream>,
    log_options: &HighsLogOptions,
    model: &HighsModel,
    model_status: HighsModelStatus,
    solution: &HighsSolution,
    info: &HighsInfo,
    sparse: bool,
    partial: bool,
) {
    let lp = &model.lp_;
    let have_primal = solution.value_valid;
    let have_dual = solution.dual_valid;
    let t = K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE;
    let w = |s: &[u8]| highs_fprintf_string(file, log_options, s);
    w(b"Model status\n");
    w(&highs_format_to_string("%s\n", &[Arg::S(util_model_status_to_string(model_status).as_bytes())]));
    w(b"\n# Primal solution values\n");
    if !have_primal || info.primal_solution_status == K_SOLUTION_STATUS_NONE as HighsInt {
        w(b"None\n");
    } else {
        if info.primal_solution_status == K_SOLUTION_STATUS_FEASIBLE as HighsInt {
            w(b"Feasible\n");
        } else {
            w(b"Infeasible\n");
        }
        write_model_objective(file, log_options, model, &solution.col_value);
        if model.is_mip() && have_primal && info.mip_gap < K_HIGHS_INF {
            write_mip_bound_gap(file, log_options, info.mip_dual_bound, info.mip_gap);
        }
        write_primal_solution(file, log_options, lp, &solution.col_value, sparse, partial);
        if sparse || partial {
            return;
        }
        w(&highs_format_to_string(&hf("# Rows %{H}\n"), &[hi(lp.num_row_)]));
        for ix in 0..lp.num_row_ as usize {
            let v = highs_double_to_string(solution.row_value[ix], t);
            w(&highs_format_to_string("%-s %s\n", &[Arg::S(&lp.row_names_[ix]), Arg::S(v.as_bytes())]));
        }
    }
    w(b"\n# Dual solution values\n");
    if !have_dual || info.dual_solution_status == K_SOLUTION_STATUS_NONE as HighsInt {
        w(b"None\n");
    } else {
        if info.dual_solution_status == K_SOLUTION_STATUS_FEASIBLE as HighsInt {
            w(b"Feasible\n");
        } else {
            w(b"Infeasible\n");
        }
        w(&highs_format_to_string(&hf("# Columns %{H}\n"), &[hi(lp.num_col_)]));
        for ix in 0..lp.num_col_ as usize {
            let v = highs_double_to_string(solution.col_dual[ix], t);
            w(&highs_format_to_string("%-s %s\n", &[Arg::S(&lp.col_names_[ix]), Arg::S(v.as_bytes())]));
        }
        w(&highs_format_to_string(&hf("# Rows %{H}\n"), &[hi(lp.num_row_)]));
        for ix in 0..lp.num_row_ as usize {
            let v = highs_double_to_string(solution.row_dual[ix], t);
            w(&highs_format_to_string("%-s %s\n", &[Arg::S(&lp.row_names_[ix]), Arg::S(v.as_bytes())]));
        }
    }
}

/// `replaceSpacesByUnderscores(name)`: whether there was a space.
pub fn replace_spaces_by_underscores(name: &mut [u8]) -> bool {
    let mut found = false;
    for c in name.iter_mut() {
        if *c == b' ' {
            *c = b'_';
            found = true;
        }
    }
    found
}

/// `hasIllegalNameForLpFile(names)`: a byte outside the legal set, or a
/// first byte outside the legal first bytes.
pub fn has_illegal_name_for_lp_file(names: &[Vec<u8>]) -> bool {
    names.iter().any(|name| {
        name.iter().any(|c| !K_LEGAL_LP_FILE_COL_ROW_NAME_CHAR.contains(c))
            || name.first().is_some_and(|c| !K_LEGAL_LP_FILE_COL_ROW_NAME_FIRST_CHAR.contains(c))
    })
}

/// `normaliseNames(log_options, lp, type)`: column names, then row names.
pub fn normalise_names(log_options: &HighsLogOptions, lp: &mut HighsLp, type_: HighsFileType) -> HighsStatus {
    let return_status = normalise_names_of(
        log_options,
        true,
        lp.num_col_,
        &mut lp.col_name_prefix_,
        &mut lp.col_name_suffix_,
        &mut lp.col_names_,
        &mut lp.col_hash_,
        type_,
    );
    let call_status = normalise_names_of(
        log_options,
        false,
        lp.num_row_,
        &mut lp.row_name_prefix_,
        &mut lp.row_name_suffix_,
        &mut lp.row_names_,
        &mut lp.row_hash_,
        type_,
    );
    if call_status != HighsStatus::Ok {
        return call_status;
    }
    return_status
}

/// `normaliseNames(log_options, column, num_name_required, name_prefix,
/// name_suffix, names, name_hash, type)`: blank names get unique names,
/// spaces in MPS names become underscores; missing, duplicated (or, for
/// LP files, illegal) names are all replaced by minimal names.
#[allow(clippy::too_many_arguments)]
pub fn normalise_names_of(
    log_options: &HighsLogOptions,
    column: bool,
    num_name_required: HighsInt,
    name_prefix: &mut Vec<u8>,
    name_suffix: &mut HighsInt,
    names: &mut Vec<Vec<u8>>,
    name_hash: &mut HighsNameHash,
    type_: HighsFileType,
) -> HighsStatus {
    if num_name_required <= 0 {
        return HighsStatus::Ok;
    }
    let max_name_length = max_name_length_of(names);
    let mut invalid_names = max_name_length == 0;
    names.resize(num_name_required as usize, Vec::new());
    let mut num_blank: HighsInt = 0;
    let mut num_names_with_spaces: HighsInt = 0;
    let from_name_suffix = *name_suffix;
    if !invalid_names {
        invalid_names = type_ == HighsFileType::Lp && has_illegal_name_for_lp_file(names);
        if !invalid_names {
            for name in names.iter_mut() {
                if name.is_empty() {
                    num_blank += 1;
                    *name_prefix =
                        if column { K_HIGHS_UNIQUE_COL_NAME_PREFIX } else { K_HIGHS_UNIQUEROW_NAME_PREFIX }.as_bytes().to_vec();
                    let mut n = name_prefix.clone();
                    n.extend_from_slice(name_suffix.to_string().as_bytes());
                    *name_suffix += 1;
                    *name = n;
                } else if type_ == HighsFileType::Mps && replace_spaces_by_underscores(name) {
                    num_names_with_spaces += 1;
                }
            }
        }
    }
    invalid_names = invalid_names || name_hash.has_duplicate(names);
    name_hash.name2index.clear();
    let what: &[u8] = if column { b"column" } else { b"row" };
    if !invalid_names {
        if num_blank != 0 || num_names_with_spaces != 0 {
            if num_blank != 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::Warning,
                    "Replaced %d blank %-6s name%s by one%s with prefix \"%s\", beginning with suffix %d\n",
                    &[
                        int(num_blank),
                        Arg::S(what),
                        Arg::S(if num_blank == 1 { b"" } else { b"s" }),
                        Arg::S(if num_blank == 1 { b"" } else { b"s" }),
                        Arg::S(name_prefix),
                        int(from_name_suffix),
                    ],
                );
            }
            if num_names_with_spaces != 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::Warning,
                    "Replaced spaces in %d %-6s name%s by underscores\n",
                    &[int(num_names_with_spaces), Arg::S(what), Arg::S(if num_names_with_spaces == 1 { b"" } else { b"s" })],
                );
            }
            return HighsStatus::Warning;
        }
        return HighsStatus::Ok;
    }
    *name_prefix = if column { K_HIGHS_MINIMAL_COL_NAME_PREFIX } else { K_HIGHS_MINIMALROW_NAME_PREFIX }.as_bytes().to_vec();
    *name_suffix = 0;
    highs_log_user(
        log_options,
        HighsLogType::Warning,
        "%s names are not present, or contain %sduplicates: using names with prefix \"%s\", beginning with suffix %d\n",
        &[
            Arg::S(if column { b"Column" } else { b"Row   " }),
            Arg::S(if type_ == HighsFileType::Lp { b"invalid characters or " } else { b"" }),
            Arg::S(name_prefix),
            int(*name_suffix),
        ],
    );
    for name in names.iter_mut() {
        let mut n = name_prefix.clone();
        n.extend_from_slice(name_suffix.to_string().as_bytes());
        *name_suffix += 1;
        *name = n;
    }
    HighsStatus::Warning
}

/// `getFileType(filename)`: by the extension, case ignored.
pub fn get_file_type(filename: &str) -> HighsFileType {
    let mut ext = get_filename_ext(filename).into_bytes();
    crate::util::stringutil::tolower(&mut ext);
    match ext.as_slice() {
        b"mps" => HighsFileType::Mps,
        b"lp" => HighsFileType::Lp,
        _ => HighsFileType::Minimal,
    }
}

/// `writeSolutionFile(file, options, model, basis, solution, info,
/// model_status, style)`. Domain: names of the LP's dimensions.
#[allow(clippy::too_many_arguments)]
pub fn write_solution_file(
    file: Option<&LogStream>,
    options: &HighsOptions,
    model: &HighsModel,
    basis: &HighsBasis,
    solution: &HighsSolution,
    info: &HighsInfo,
    model_status: HighsModelStatus,
    style: HighsInt,
) {
    let have_primal = solution.value_valid;
    let have_dual = solution.dual_valid;
    let have_basis = basis.valid;
    let lp = &model.lp_;
    let lo = &options.log_options;
    if style == K_SOLUTION_STYLE_OLD_RAW as HighsInt {
        write_old_raw_solution(file, lo, lp, basis, solution);
    } else if style == K_SOLUTION_STYLE_PRETTY as HighsInt {
        let integrality = if lp.integrality_.is_empty() { None } else { Some(lp.integrality_.as_slice()) };
        write_model_bound_solution(
            file,
            lo,
            true,
            lp.num_col_,
            &lp.col_lower_,
            &lp.col_upper_,
            &lp.col_names_,
            have_primal,
            &solution.col_value,
            have_dual,
            &solution.col_dual,
            have_basis,
            &basis.col_status,
            integrality,
        );
        write_model_bound_solution(
            file,
            lo,
            false,
            lp.num_row_,
            &lp.row_lower_,
            &lp.row_upper_,
            &lp.row_names_,
            have_primal,
            &solution.row_value,
            have_dual,
            &solution.row_dual,
            have_basis,
            &basis.row_status,
            None,
        );
        highs_fprintf_string(file, lo, b"\n");
        highs_fprintf_string(
            file,
            lo,
            &highs_format_to_string("Model status: %s\n\n", &[Arg::S(util_model_status_to_string(model_status).as_bytes())]),
        );
        let obj_string = highs_double_to_string(info.objective_function_value, K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE);
        highs_fprintf_string(file, lo, &highs_format_to_string("Objective value: %s\n", &[Arg::S(obj_string.as_bytes())]));
        if model.is_mip() && have_primal && info.mip_gap < K_HIGHS_INF {
            let bound = highs_double_to_string(info.mip_dual_bound, K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE);
            let gap = highs_gap_to_string(info.mip_gap);
            let mut ss = highs_format_to_string("Objective bound: %s\n", &[Arg::S(bound.as_bytes())]);
            ss.extend(highs_format_to_string("MIP rel gap: %s%%\n", &[Arg::S(gap.as_bytes())]));
            highs_fprintf_string(file, lo, &ss);
        }
    } else if style == K_SOLUTION_STYLE_GLPSOL_RAW as HighsInt || style == K_SOLUTION_STYLE_GLPSOL_PRETTY as HighsInt {
        if model.is_qp() {
            highs_log_user(lo, HighsLogType::Error, "Cannot write QP solution in Glpsol format\n", &[]);
            return;
        }
        let raw = style == K_SOLUTION_STYLE_GLPSOL_RAW as HighsInt;
        write_glpsol_solution(file, options, lp, basis, solution, model_status, info, raw);
    } else {
        let sparse = style == K_SOLUTION_STYLE_SPARSE as HighsInt;
        let partial = style == K_SOLUTION_STYLE_PARTIAL as HighsInt;
        write_model_solution(file, lo, model, model_status, solution, info, sparse, partial);
    }
}

/// `writeGlpsolCostRow(file, log_options, raw, is_mip, row_id,
/// objective_name, objective_function_value)`.
#[allow(clippy::too_many_arguments)]
pub fn write_glpsol_cost_row(
    file: Option<&LogStream>,
    log_options: &HighsLogOptions,
    raw: bool,
    is_mip: bool,
    row_id: HighsInt,
    objective_name: &[u8],
    objective_function_value: f64,
) {
    let mut ss: Vec<u8>;
    if raw {
        let double_string = highs_double_to_string(objective_function_value, K_GLPSOL_SOLUTION_VALUE_TO_STRING_TOLERANCE);
        ss = highs_format_to_string(
            "i %d %s%s%s\n",
            &[
                int(row_id),
                Arg::S(if is_mip { b"" } else { b"b " }),
                Arg::S(double_string.as_bytes()),
                Arg::S(if is_mip { b"" } else { b" 0" }),
            ],
        );
    } else {
        ss = highs_format_to_string("%6d ", &[int(row_id)]);
        if objective_name.len() <= 12 {
            ss.extend(highs_format_to_string("%-12s ", &[Arg::S(objective_name)]));
        } else {
            ss.extend(highs_format_to_string("%s\n%20s", &[Arg::S(objective_name), Arg::S(b"")]));
        }
        ss.extend(highs_format_to_string(if is_mip { "   " } else { "B  " }, &[]));
        ss.extend(highs_format_to_string("%13.6g %13s %13s \n", &[Arg::F(objective_function_value), Arg::S(b""), Arg::S(b"")]));
    }
    highs_fprintf_string(file, log_options, &ss);
}

/// The Glpsol status text and character of a basis status.
fn glpsol_status(status: HighsBasisStatus, lower: f64, upper: f64) -> (&'static [u8], &'static [u8]) {
    match status {
        HighsBasisStatus::Basic => (b"B ", b"b"),
        HighsBasisStatus::Lower => {
            if lower == upper {
                (b"NS", b"s")
            } else {
                (b"NL", b"l")
            }
        }
        HighsBasisStatus::Upper => {
            if lower == upper {
                (b"NS", b"s")
            } else {
                (b"NU", b"u")
            }
        }
        HighsBasisStatus::Zero => (b"NF", b"f"),
        HighsBasisStatus::Nonbasic => (b"??", b"?"),
    }
}

/// One row or column line of a Glpsol report after its identifier.
#[allow(clippy::too_many_arguments)]
fn glpsol_value_line(
    ss: &mut Vec<u8>,
    raw: bool,
    status_text: &[u8],
    status_char: &[u8],
    value: f64,
    lower: f64,
    upper: f64,
    have_dual: bool,
    dual: f64,
    not_basic: bool,
) {
    const PRINT_AS_ZERO: f64 = 1e-9;
    let t = K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE;
    if raw {
        ss.extend(highs_format_to_string("%s ", &[Arg::S(status_char)]));
        ss.extend(highs_format_to_string("%s ", &[Arg::S(highs_double_to_string(value, t).as_bytes())]));
    } else {
        ss.extend(highs_format_to_string("%s ", &[Arg::S(status_text)]));
        ss.extend(highs_format_to_string("%13.6g ", &[Arg::F(if value.abs() <= PRINT_AS_ZERO { 0.0 } else { value })]));
        if lower > -K_HIGHS_INF {
            ss.extend(highs_format_to_string("%13.6g ", &[Arg::F(lower)]));
        } else {
            ss.extend(highs_format_to_string("%13s ", &[Arg::S(b"")]));
        }
        if lower != upper && upper < K_HIGHS_INF {
            ss.extend(highs_format_to_string("%13.6g ", &[Arg::F(upper)]));
        } else {
            ss.extend(highs_format_to_string("%13s ", &[Arg::S(if lower == upper { b"=" } else { b"" })]));
        }
    }
    if have_dual {
        if raw {
            ss.extend(highs_format_to_string("%s", &[Arg::S(highs_double_to_string(dual, t).as_bytes())]));
        } else if not_basic {
            if dual.abs() <= PRINT_AS_ZERO {
                ss.extend(highs_format_to_string("%13s", &[Arg::S(b"< eps")]));
            } else {
                ss.extend(highs_format_to_string("%13.6g ", &[Arg::F(dual)]));
            }
        }
    }
    ss.extend(highs_format_to_string("\n", &[]));
}

/// The quality verdict of a Glpsol KKT measure.
fn glpsol_quality(relative_error_value: f64, wrong: &'static [u8]) -> &'static [u8] {
    if relative_error_value <= 1e-9 {
        b"High quality"
    } else if relative_error_value <= 1e-6 {
        b"Medium quality"
    } else if relative_error_value <= 1e-3 {
        b"Low quality"
    } else {
        wrong
    }
}

/// `writeGlpsolSolution(file, options, lp, basis, solution, model_status,
/// info, raw)`: the solution in the format of GLPK's `glpsol`, raw or
/// pretty (with its KKT report). Domain: names of the LP's dimensions, a
/// column-wise matrix.
#[allow(clippy::too_many_arguments)]
pub fn write_glpsol_solution(
    file: Option<&LogStream>,
    options: &HighsOptions,
    lp: &HighsLp,
    basis: &HighsBasis,
    solution: &HighsSolution,
    model_status: HighsModelStatus,
    info: &HighsInfo,
    raw: bool,
) {
    let have_value = solution.value_valid;
    let have_dual = solution.dual_valid;
    let have_basis = basis.valid;
    let lo = &options.log_options;
    let w = |s: &[u8]| highs_fprintf_string(file, lo, s);
    let mut num_nz = lp.num_nz();
    for c in 0..lp.num_col_ as usize {
        if lp.col_cost_[c] != 0.0 {
            num_nz += 1;
        }
    }
    let empty_cost_row = num_nz == lp.num_nz();
    let has_objective = !empty_cost_row;
    let cost_row_option = options.glpsol_cost_row_location;
    let mut cost_row_location: HighsInt = 0;
    let artificial_cost_row = lp.objective_name_ == b"R0000000";
    if artificial_cost_row {
        highs_log_user(
            lo,
            HighsLogType::Warning,
            "The cost row name of \"%s\" is assumed to be artificial and will not be reported in the Glpsol solution file\n",
            &[Arg::S(&lp.objective_name_)],
        );
    }
    if cost_row_option <= K_GLPSOL_COST_ROW_LOCATION_LAST as HighsInt || cost_row_option > lp.num_row_ {
        cost_row_location = lp.num_row_ + 1;
    } else if cost_row_option == K_GLPSOL_COST_ROW_LOCATION_NONE as HighsInt {
    } else if cost_row_option == K_GLPSOL_COST_ROW_LOCATION_NONE_IF_EMPTY as HighsInt {
        if !(empty_cost_row && artificial_cost_row) {
            if lp.cost_row_location_ >= 0 {
                cost_row_location = lp.cost_row_location_ + 1;
            } else {
                cost_row_location = lp.num_row_ + 1;
                highs_log_user(
                    lo,
                    HighsLogType::Warning,
                    "The cost row for the Glpsol solution file is reported last since there is no indication of where it should be\n",
                    &[],
                );
            }
        }
    } else {
        cost_row_location = cost_row_option;
    }
    let num_row = lp.num_row_;
    let num_col = lp.num_col_;
    let delta_num_row = (cost_row_location > 0) as HighsInt;
    let glpsol_num_row = num_row + delta_num_row;
    if cost_row_location <= 0 {
        num_nz = lp.num_nz();
    }
    let (mut num_integer, mut num_binary): (HighsInt, HighsInt) = (0, 0);
    let mut is_mip = false;
    if lp.integrality_.len() == lp.num_col_ as usize {
        for c in 0..num_col as usize {
            if lp.integrality_[c] != HighsVarType::Continuous {
                is_mip = true;
                num_integer += 1;
                if lp.col_lower_[c] == 0.0 && lp.col_upper_[c] == 1.0 {
                    num_binary += 1;
                }
            }
        }
    }
    let mut line_prefix: &[u8] = if raw { b"c " } else { b"" };
    w(&highs_format_to_string("%s%-12s%s\n", &[Arg::S(line_prefix), Arg::S(b"Problem:"), Arg::S(&lp.model_name_)]));
    w(&highs_format_to_string("%s%-12s%d\n", &[Arg::S(line_prefix), Arg::S(b"Rows:"), int(glpsol_num_row)]));
    let mut ss = highs_format_to_string("%s%-12s%d", &[Arg::S(line_prefix), Arg::S(b"Columns:"), int(num_col)]);
    if !raw && is_mip {
        ss.extend(highs_format_to_string(" (%d integer, %d binary)", &[int(num_integer), int(num_binary)]));
    }
    ss.extend(highs_format_to_string("\n", &[]));
    w(&ss);
    w(&highs_format_to_string("%s%-12s%d\n", &[Arg::S(line_prefix), Arg::S(b"Non-zeros:"), int(num_nz)]));
    let (model_status_text, solution_status_char): (&[u8], &[u8]) = match model_status {
        HighsModelStatus::Optimal => {
            if is_mip {
                (b"INTEGER OPTIMAL", b"o")
            } else {
                (b"OPTIMAL", b"?")
            }
        }
        HighsModelStatus::Infeasible => {
            if is_mip {
                (b"INTEGER EMPTY", b"n")
            } else {
                (b"INFEASIBLE (FINAL)", b"?")
            }
        }
        HighsModelStatus::Unbounded => (b"UNBOUNDED", if is_mip { b"u" } else { b"?" }),
        _ => {
            if info.primal_solution_status == K_SOLUTION_STATUS_FEASIBLE as HighsInt {
                if is_mip {
                    (b"INTEGER NON-OPTIMAL", b"f")
                } else {
                    (b"FEASIBLE", b"?")
                }
            } else {
                (b"UNDEFINED", if is_mip { b"u" } else { b"?" })
            }
        }
    };
    w(&highs_format_to_string("%s%-12s%s\n", &[Arg::S(line_prefix), Arg::S(b"Status:"), Arg::S(model_status_text)]));
    if !info.valid {
        return;
    }
    let objective_name = lp.objective_name_.clone();
    let has_objective_name = !lp.objective_name_.is_empty();
    let mut name_eq = objective_name.clone();
    name_eq.extend_from_slice(b" = ");
    w(&highs_format_to_string(
        "%s%-12s%s%.10g (%s)\n",
        &[
            Arg::S(line_prefix),
            Arg::S(b"Objective:"),
            Arg::S(if !(has_objective && has_objective_name) { b"" } else { &name_eq }),
            Arg::F(if has_objective { info.objective_function_value } else { 0.0 }),
            Arg::S(if lp.sense_ == ObjSense::Minimize { b"MINimum" } else { b"MAXimum" }),
        ],
    ));
    if raw {
        line_prefix = b"c";
    }
    w(&highs_format_to_string("%s\n", &[Arg::S(line_prefix)]));
    let status_letter = |status: HighsInt| -> &'static str {
        if status == K_SOLUTION_STATUS_NONE as HighsInt {
            "u"
        } else if status == K_SOLUTION_STATUS_INFEASIBLE as HighsInt {
            "i"
        } else if status == K_SOLUTION_STATUS_FEASIBLE as HighsInt {
            "f"
        } else {
            "?"
        }
    };
    if raw {
        let mut ss =
            highs_format_to_string("s %s %d %d ", &[Arg::S(if is_mip { b"mip" } else { b"bas" }), int(glpsol_num_row), int(num_col)]);
        if is_mip {
            ss.extend(highs_format_to_string("%s", &[Arg::S(solution_status_char)]));
        } else {
            ss.extend(highs_format_to_string(status_letter(info.primal_solution_status), &[]));
            ss.extend(highs_format_to_string(" ", &[]));
            ss.extend(highs_format_to_string(status_letter(info.dual_solution_status), &[]));
        }
        let double_value = if has_objective { info.objective_function_value } else { 0.0 };
        let double_string = highs_double_to_string(double_value, K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE);
        ss.extend(highs_format_to_string(" %s\n", &[Arg::S(double_string.as_bytes())]));
        w(&ss);
    }
    if !have_value {
        return;
    }
    let header = |what: &str| {
        let mut ss = highs_format_to_string(
            &format!("   No. {what}  %s   Activity     Lower bound   Upper bound"),
            &[Arg::S(if have_basis { b"St" } else { b"  " })],
        );
        if have_dual {
            ss.extend(highs_format_to_string("    Marginal", &[]));
        }
        ss.extend(highs_format_to_string("\n", &[]));
        w(&ss);
        let mut ss = highs_format_to_string(
            "------ ------------ %s ------------- ------------- -------------",
            &[Arg::S(if have_basis { b"--" } else { b"  " })],
        );
        if have_dual {
            ss.extend(highs_format_to_string(" -------------", &[]));
        }
        ss.extend(highs_format_to_string("\n", &[]));
        w(&ss);
    };
    if !raw {
        header("  Row name ");
    }
    let t = K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE;
    let mut row_id: HighsInt = 0;
    for r in 0..num_row as usize {
        row_id += 1;
        if row_id == cost_row_location {
            write_glpsol_cost_row(file, lo, raw, is_mip, row_id, &objective_name, info.objective_function_value);
            row_id += 1;
        }
        let mut ss: Vec<u8>;
        if raw {
            ss = highs_format_to_string("i %d ", &[int(row_id)]);
            if is_mip {
                let v = if have_value { solution.row_value[r] } else { 0.0 };
                ss.extend(highs_format_to_string("%s\n", &[Arg::S(highs_double_to_string(v, t).as_bytes())]));
                w(&ss);
                continue;
            }
        } else {
            ss = highs_format_to_string("%6d ", &[int(row_id)]);
            let row_name = &lp.row_names_[r];
            if row_name.len() <= 12 {
                ss.extend(highs_format_to_string("%-12s ", &[Arg::S(row_name)]));
            } else {
                ss.extend(highs_format_to_string("%s\n", &[Arg::S(row_name)]));
                w(&ss);
                ss = b"                    ".to_vec();
            }
        }
        let (lower, upper) = (lp.row_lower_[r], lp.row_upper_[r]);
        let value = if have_value { solution.row_value[r] } else { 0.0 };
        let dual = if have_dual { solution.row_dual[r] } else { 0.0 };
        let (status_text, status_char): (&[u8], &[u8]) =
            if have_basis { glpsol_status(basis.row_status[r], lower, upper) } else { (b"  ", b"") };
        let not_basic = have_basis && basis.row_status[r] != HighsBasisStatus::Basic;
        glpsol_value_line(&mut ss, raw, status_text, status_char, value, lower, upper, have_dual, dual, not_basic);
        w(&ss);
    }
    if cost_row_location == num_row + 1 {
        row_id += 1;
        write_glpsol_cost_row(file, lo, raw, is_mip, row_id, &objective_name, info.objective_function_value);
    }
    if !raw {
        w(b"\n");
        header("Column name");
    }
    if raw {
        line_prefix = b"j ";
    }
    for c in 0..num_col as usize {
        let mut ss: Vec<u8>;
        if raw {
            ss = highs_format_to_string("%s%d ", &[Arg::S(line_prefix), int(c as HighsInt + 1)]);
            if is_mip {
                let v = if have_value { solution.col_value[c] } else { 0.0 };
                ss.extend(highs_format_to_string("%s\n", &[Arg::S(highs_double_to_string(v, t).as_bytes())]));
                w(&ss);
                continue;
            }
        } else {
            ss = highs_format_to_string("%6d ", &[int(c as HighsInt + 1)]);
            let col_name = &lp.col_names_[c];
            if col_name.len() <= 12 {
                ss.extend(highs_format_to_string("%-12s ", &[Arg::S(col_name)]));
            } else {
                ss.extend(highs_format_to_string("%s\n", &[Arg::S(col_name)]));
                w(&ss);
                ss = b"                    ".to_vec();
            }
        }
        let (lower, upper) = (lp.col_lower_[c], lp.col_upper_[c]);
        let value = if have_value { solution.col_value[c] } else { 0.0 };
        let dual = if have_dual { solution.col_dual[c] } else { 0.0 };
        let (status_text, status_char): (&[u8], &[u8]) = if have_basis {
            glpsol_status(basis.col_status[c], lower, upper)
        } else if is_mip && lp.integrality_[c] != HighsVarType::Continuous {
            (b"* ", b"")
        } else {
            (b"  ", b"")
        };
        let not_basic = have_basis && basis.col_status[c] != HighsBasisStatus::Basic;
        glpsol_value_line(&mut ss, raw, status_text, status_char, value, lower, upper, have_dual, dual, not_basic);
        w(&ss);
    }
    if raw {
        w(b"e o f\n");
        return;
    }
    let mut errors = HighsPrimalDualErrors::default();
    let mut local_info = HighsInfo::default();
    get_lp_kkt_failures(options, lp, solution, basis, &mut local_info, Some(&mut errors), true);
    w(b"\n");
    if is_mip {
        w(b"Integer feasibility conditions:\n");
    } else {
        w(b"Karush-Kuhn-Tucker optimality conditions:\n");
    }
    w(b"\n");
    let indices = |e: &crate::lp_data::highs_solution::HighsError| -> (f64, HighsInt, f64, HighsInt) {
        let mut ai = e.absolute_index + 1;
        let mut ri = e.relative_index + 1;
        if e.absolute_value == 0.0 {
            ai = 0;
        }
        if e.relative_value == 0.0 {
            ri = 0;
        }
        (e.absolute_value, ai, e.relative_value, ri)
    };
    let (av, ai, rv, ri) = indices(&errors.glpsol_max_primal_residual);
    w(&highs_format_to_string("KKT.PE: max.abs.err = %.2e on row %d\n", &[Arg::F(av), int(if ai == 0 { 0 } else { ai })]));
    w(&highs_format_to_string("        max.rel.err = %.2e on row %d\n", &[Arg::F(rv), int(if ai == 0 { 0 } else { ri })]));
    let mut ss = highs_format_to_string("%8s%s\n", &[Arg::S(b""), Arg::S(glpsol_quality(rv, b"PRIMAL SOLUTION IS WRONG"))]);
    ss.push(b'\n');
    w(&ss);
    let on = |index: HighsInt| -> (&'static [u8], HighsInt) {
        let on_col = index > 0 && index <= num_col;
        (if on_col { b"column" } else { b"row" }, if index <= num_col { index } else { index - num_col })
    };
    let (av, ai, rv, ri) = indices(&errors.glpsol_max_primal_infeasibility);
    let (what, ix) = on(ai);
    w(&highs_format_to_string("KKT.PB: max.abs.err = %.2e on %s %d\n", &[Arg::F(av), Arg::S(what), int(ix)]));
    let (what, ix) = on(ri);
    w(&highs_format_to_string("        max.rel.err = %.2e on %s %d\n", &[Arg::F(rv), Arg::S(what), int(ix)]));
    let mut ss = highs_format_to_string("%8s%s\n", &[Arg::S(b""), Arg::S(glpsol_quality(rv, b"PRIMAL SOLUTION IS INFEASIBLE"))]);
    ss.push(b'\n');
    w(&ss);
    if have_dual {
        let (av, ai, rv, ri) = indices(&errors.glpsol_max_dual_residual);
        let mut ss = highs_format_to_string("KKT.DE: max.abs.err = %.2e on column %d\n", &[Arg::F(av), int(ai)]);
        ss.extend(highs_format_to_string("        max.rel.err = %.2e on column %d\n", &[Arg::F(rv), int(ri)]));
        ss.extend(highs_format_to_string("%8s%s\n", &[Arg::S(b""), Arg::S(glpsol_quality(rv, b"DUAL SOLUTION IS WRONG"))]));
        ss.push(b'\n');
        w(&ss);
        let (av, ai, rv, ri) = indices(&errors.glpsol_max_dual_infeasibility);
        let (what, ix) = on(ai);
        w(&highs_format_to_string("KKT.DB: max.abs.err = %.2e on %s %d\n", &[Arg::F(av), Arg::S(what), int(ix)]));
        let (what, ix) = on(ri);
        w(&highs_format_to_string("        max.rel.err = %.2e on %s %d\n", &[Arg::F(rv), Arg::S(what), int(ix)]));
        let mut ss = highs_format_to_string("%8s%s\n", &[Arg::S(b""), Arg::S(glpsol_quality(rv, b"DUAL SOLUTION IS INFEASIBLE"))]);
        ss.push(b'\n');
        w(&ss);
    }
    w(b"End of output\n");
}

/// `writeOldRawSolution(file, log_options, lp, basis, solution)`.
pub fn write_old_raw_solution(
    file: Option<&LogStream>,
    log_options: &HighsLogOptions,
    lp: &HighsLp,
    basis: &HighsBasis,
    solution: &HighsSolution,
) {
    let have_value = solution.value_valid;
    let have_dual = solution.dual_valid;
    let have_basis = basis.valid;
    if !have_value && !have_dual && !have_basis {
        return;
    }
    let w = |s: &[u8]| highs_fprintf_string(file, log_options, s);
    w(&highs_format_to_string(
        &hf("%{H} %{H} : Number of columns and rows for primal or dual solution or basis\n"),
        &[hi(lp.num_col_), hi(lp.num_row_)],
    ));
    let tf = |b: bool| if b { "T" } else { "F" };
    let mut ss = highs_format_to_string(tf(have_value), &[]);
    ss.extend(highs_format_to_string(" Primal solution\n", &[]));
    w(&ss);
    let mut ss = highs_format_to_string(tf(have_dual), &[]);
    ss.extend(highs_format_to_string(" Dual solution\n", &[]));
    w(&ss);
    let mut ss = highs_format_to_string(tf(have_basis), &[]);
    ss.extend(highs_format_to_string(" Basis\n", &[]));
    w(&ss);
    let line = |value: Option<f64>, dual: Option<f64>, status: Option<HighsBasisStatus>| {
        let mut ss = Vec::new();
        if let Some(v) = value {
            ss.extend(highs_format_to_string("%.15g ", &[Arg::F(v)]));
        }
        if let Some(d) = dual {
            ss.extend(highs_format_to_string("%.15g ", &[Arg::F(d)]));
        }
        if let Some(s) = status {
            ss.extend(highs_format_to_string(&hf("%{H}"), &[hi(s as HighsInt)]));
        }
        ss.extend(highs_format_to_string("\n", &[]));
        w(&ss);
    };
    w(b"Columns\n");
    for c in 0..lp.num_col_ as usize {
        line(
            have_value.then(|| solution.col_value[c]),
            have_dual.then(|| solution.col_dual[c]),
            have_basis.then(|| basis.col_status[c]),
        );
    }
    w(b"Rows\n");
    for r in 0..lp.num_row_ as usize {
        line(
            have_value.then(|| solution.row_value[r]),
            have_dual.then(|| solution.row_dual[r]),
            have_basis.then(|| basis.row_status[r]),
        );
    }
}

/// `checkedVarHighsNonbasicStatus(ideal_status, lower, upper)`.
pub fn checked_var_highs_nonbasic_status(ideal_status: HighsBasisStatus, lower: f64, upper: f64) -> HighsBasisStatus {
    if ideal_status == HighsBasisStatus::Lower || ideal_status == HighsBasisStatus::Zero {
        if highs_is_infinity(-lower) {
            if highs_is_infinity(upper) {
                HighsBasisStatus::Zero
            } else {
                HighsBasisStatus::Upper
            }
        } else {
            HighsBasisStatus::Lower
        }
    } else if highs_is_infinity(upper) {
        if highs_is_infinity(-lower) {
            HighsBasisStatus::Zero
        } else {
            HighsBasisStatus::Lower
        }
    } else {
        HighsBasisStatus::Upper
    }
}

/// `utilSolutionStatusToString(solution_status)`.
pub fn util_solution_status_to_string(solution_status: HighsInt) -> &'static str {
    match solution_status {
        x if x == K_SOLUTION_STATUS_NONE as HighsInt => "None",
        x if x == K_SOLUTION_STATUS_INFEASIBLE as HighsInt => "Infeasible",
        x if x == K_SOLUTION_STATUS_FEASIBLE as HighsInt => "Feasible",
        _ => "Unrecognised solution status",
    }
}

/// `utilBasisStatusToString(basis_status)`.
pub fn util_basis_status_to_string(basis_status: HighsBasisStatus) -> StatusString {
    let (full, s2) = match basis_status {
        HighsBasisStatus::Lower => ("At lower/fixed bound", "LO"),
        HighsBasisStatus::Basic => ("Basic", "BS"),
        HighsBasisStatus::Upper => ("At upper bound", "UP"),
        HighsBasisStatus::Zero => ("Free at zero", "ZE"),
        HighsBasisStatus::Nonbasic => ("Nonbasic", "NB"),
    };
    StatusString { full_: full.as_bytes().to_vec(), s2_: s2.as_bytes().to_vec() }
}

/// `utilBasisValidityToString(basis_validity)`.
pub fn util_basis_validity_to_string(basis_validity: HighsInt) -> &'static str {
    if basis_validity != 0 {
        "Valid"
    } else {
        "Not valid"
    }
}

/// `utilModelStatusToString(model_status)`.
pub fn util_model_status_to_string(model_status: HighsModelStatus) -> &'static str {
    use HighsModelStatus as M;
    match model_status {
        M::Notset => "Not Set",
        M::LoadError => "Load error",
        M::ModelError => "Model error",
        M::PresolveError => "Presolve error",
        M::SolveError => "Solve error",
        M::PostsolveError => "Postsolve error",
        M::ModelEmpty => "Empty",
        M::MemoryLimit => "Memory limit reached",
        M::Optimal => "Optimal",
        M::Infeasible => "Infeasible",
        M::UnboundedOrInfeasible => "Primal infeasible or unbounded",
        M::Unbounded => "Unbounded",
        M::ObjectiveBound => "Bound on objective reached",
        M::ObjectiveTarget => "Target for objective reached",
        M::TimeLimit => "Time limit reached",
        M::IterationLimit => "Iteration limit reached",
        M::SolutionLimit => "Solution limit reached",
        M::Interrupt => "Interrupted by user",
        M::HighsInterrupt => "Interrupted by HiGHS",
        M::Unknown => "Unknown",
    }
}

/// `utilPresolveRuleTypeToString(rule_type)`.
pub fn util_presolve_rule_type_to_string(rule_type: HighsInt) -> &'static str {
    const NAMES: [&str; 24] = [
        "Empty row",
        "Singleton row",
        "Redundant row",
        "Empty column",
        "Fixed column",
        "Dominated column",
        "Forcing row",
        "Forcing column",
        "Free column substitution",
        "Doubleton equation",
        "Dependent equations",
        "Dependent free columns",
        "Aggregator",
        "Parallel rows and columns",
        "Sparsify",
        "Probing",
        "Enumeration",
        "Dual fixing",
        "Zero cost singleton",
        "Column stuffing",
        "Dual-fixing probing",
        "Initial sweep",
        "Fourier-Motzkin",
        "Weakly dominated column",
    ];
    if (K_PRESOLVE_RULE_EMPTY_ROW as HighsInt..=K_PRESOLVE_RULE_WEAKLY_DOMINATED_COL as HighsInt).contains(&rule_type) {
        NAMES[rule_type as usize]
    } else {
        "????"
    }
}

/// `utilPostsolveStatusToString(postsolve_status)`.
pub fn util_postsolve_status_to_string(postsolve_status: HighsPostsolveStatus) -> &'static str {
    match postsolve_status {
        HighsPostsolveStatus::NotPresolved => "Not presolved",
        HighsPostsolveStatus::NoPrimalSolutionError => "Primal solution error",
        HighsPostsolveStatus::SolutionRecovered => "Solution recovered",
        HighsPostsolveStatus::BasisError => "Basis error",
    }
}

/// `highsStatusFromHighsModelStatus(model_status)`.
pub fn highs_status_from_highs_model_status(model_status: HighsModelStatus) -> HighsStatus {
    use HighsModelStatus as M;
    match model_status {
        M::Notset | M::LoadError | M::ModelError | M::PresolveError | M::SolveError | M::PostsolveError | M::MemoryLimit => {
            HighsStatus::Error
        }
        M::ModelEmpty | M::Optimal | M::Infeasible | M::UnboundedOrInfeasible | M::Unbounded | M::ObjectiveBound | M::ObjectiveTarget => {
            HighsStatus::Ok
        }
        M::TimeLimit | M::IterationLimit | M::SolutionLimit | M::Interrupt | M::HighsInterrupt | M::Unknown => HighsStatus::Warning,
    }
}
