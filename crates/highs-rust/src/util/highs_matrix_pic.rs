//! Port of `highs/util/HighsMatrixPic.{h,cpp}`: a PBM picture of a matrix's
//! sparsity pattern (`writeLpMatrixPicToFile`, `writeHessianPicToFile`,
//! `writeMatrixPicToFile`, `writeRmatrixPicToFile`).
//!
//! As in the original, a failure to open the output file is not checked:
//! the function still logs and returns `kOk`.

use crate::cxx::printf::Arg;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_hessian::HighsHessian;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};

/// `writeLpMatrixPicToFile(options, fileprefix, lp)`.
pub fn write_lp_matrix_pic_to_file(options: &HighsOptions, fileprefix: &[u8], lp: &HighsLp) -> HighsStatus {
    write_matrix_pic_to_file(options, fileprefix, lp.num_row_, lp.num_col_, &lp.a_matrix_.start_, &lp.a_matrix_.index_)
}

/// `writeHessianPicToFile(options, fileprefix, hessian)`.
pub fn write_hessian_pic_to_file(options: &HighsOptions, fileprefix: &[u8], hessian: &HighsHessian) -> HighsStatus {
    write_matrix_pic_to_file(options, fileprefix, hessian.dim_, hessian.dim_, &hessian.start_, &hessian.index_)
}

/// `writeMatrixPicToFile(options, fileprefix, numRow, numCol, Astart, Aindex)`.
pub fn write_matrix_pic_to_file(
    options: &HighsOptions,
    fileprefix: &[u8],
    num_row: HighsInt,
    num_col: HighsInt,
    a_start: &[HighsInt],
    a_index: &[HighsInt],
) -> HighsStatus {
    if num_row == 0 || num_col == 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Error,
            "Cannot generate image of matrix with a zero dimension\n",
            &[],
        );
        return HighsStatus::Error;
    }
    let (nr, nc) = (num_row as usize, num_col as usize);
    // Domain: a column-wise matrix of these dimensions. The original reads
    // and writes outside its arrays otherwise (a row-wise matrix passed by
    // `Highs::matrixImage` after `setMatrixFormat`): noted, not written.
    let in_domain = a_start.len() > nc
        && (a_start[nc] as usize) <= a_index.len()
        && a_start[..=nc].windows(2).all(|w| 0 <= w[0] && w[0] <= w[1])
        && a_index[..a_start[nc].max(0) as usize].iter().all(|&i| 0 <= i && (i as usize) < nr);
    if !in_domain {
        crate::cxx::ub::note("writeMatrixPicToFile reads outside the matrix (not column-wise of these dimensions)");
        return HighsStatus::Error;
    }
    let num_nz = a_start[nc] as usize;
    let mut ar_length: Vec<HighsInt> = vec![0; nr];
    let mut ar_start: Vec<HighsInt> = vec![0; nr + 1];
    let mut ar_index: Vec<HighsInt> = vec![0; num_nz];
    for i_el in 0..num_nz {
        ar_length[a_index[i_el] as usize] += 1;
    }
    ar_start[0] = 0;
    for i_row in 0..nr {
        ar_start[i_row + 1] = ar_start[i_row] + ar_length[i_row];
    }
    for i_col in 0..nc {
        for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[i_el] as usize;
            ar_index[ar_start[i_row] as usize] = i_col as HighsInt;
            ar_start[i_row] += 1;
        }
    }
    ar_start[0] = 0;
    for i_row in 0..nr {
        ar_start[i_row + 1] = ar_start[i_row] + ar_length[i_row];
    }
    write_rmatrix_pic_to_file(options, fileprefix, num_row, num_col, &ar_start, &ar_index)
}

/// `writeRmatrixPicToFile(options, fileprefix, numRow, numCol, ARstart,
/// ARindex)`.
pub fn write_rmatrix_pic_to_file(
    options: &HighsOptions,
    fileprefix: &[u8],
    num_row: HighsInt,
    num_col: HighsInt,
    ar_start: &[HighsInt],
    ar_index: &[HighsInt],
) -> HighsStatus {
    if fileprefix.is_empty() {
        return HighsStatus::Error;
    }
    let filename = [fileprefix, b".pbm"].concat();
    const BORDER_WIDTH: HighsInt = 1;
    const MAX_NUM_PIXEL_WIDE: HighsInt = 1600;
    const MAX_NUM_PIXEL_DEEP: HighsInt = 900;
    const MAX_NUM_MATRIX_PIXEL_WIDE: HighsInt = MAX_NUM_PIXEL_WIDE - 2 * BORDER_WIDTH;
    const MAX_NUM_MATRIX_PIXEL_DEEP: HighsInt = MAX_NUM_PIXEL_DEEP - 2 * BORDER_WIDTH;
    let mut num_col_per_pixel: HighsInt = 1;
    let mut num_row_per_pixel: HighsInt = 1;
    if num_col > MAX_NUM_MATRIX_PIXEL_WIDE {
        num_col_per_pixel = num_col / MAX_NUM_MATRIX_PIXEL_WIDE;
        if num_col_per_pixel * MAX_NUM_MATRIX_PIXEL_WIDE < num_col {
            num_col_per_pixel += 1;
        }
    }
    if num_row > MAX_NUM_MATRIX_PIXEL_DEEP {
        num_row_per_pixel = num_row / MAX_NUM_MATRIX_PIXEL_DEEP;
        if num_row_per_pixel * MAX_NUM_MATRIX_PIXEL_DEEP < num_row {
            num_row_per_pixel += 1;
        }
    }
    let dim_per_pixel = crate::cxx::max(num_col_per_pixel, num_row_per_pixel);
    let mut num_pixel_wide = num_col / dim_per_pixel;
    if dim_per_pixel * num_pixel_wide < num_col {
        num_pixel_wide += 1;
    }
    let mut num_pixel_deep = num_row / dim_per_pixel;
    if dim_per_pixel * num_pixel_deep < num_row {
        num_pixel_deep += 1;
    }
    num_pixel_wide += 2;
    num_pixel_deep += 2;
    let fmt = format!(
        "Representing matrix sparsity pattern %{f}x%{f} .pbm file, mapping entries in square of size %{f} onto one pixel\n",
        f = HIGHSINT_FORMAT
    );
    highs_log_user(
        &options.log_options,
        HighsLogType::Info,
        &fmt,
        &[Arg::I(num_pixel_wide as i64), Arg::I(num_pixel_deep as i64), Arg::I(dim_per_pixel as i64)],
    );
    let mut out: Vec<u8> = Vec::new();
    let mut value: Vec<HighsInt> = vec![0; num_pixel_wide as usize];
    out.extend_from_slice(b"P1\n");
    out.extend_from_slice(format!("{num_pixel_wide} {num_pixel_deep}\n").as_bytes());
    for _ in 0..num_pixel_wide {
        out.extend_from_slice(b"1 ");
    }
    out.push(b'\n');
    let mut from_row: HighsInt = 0;
    loop {
        let to_row = crate::cxx::min(from_row + dim_per_pixel, num_row);
        for i_row in from_row as usize..to_row as usize {
            for i_el in ar_start[i_row] as usize..ar_start[i_row + 1] as usize {
                let pixel = (ar_index[i_el] / dim_per_pixel) as usize;
                value[pixel] = 1;
            }
        }
        out.extend_from_slice(b"1 ");
        for pixel in 0..(num_pixel_wide - 2) as usize {
            out.extend_from_slice(format!("{} ", value[pixel]).as_bytes());
        }
        out.extend_from_slice(b"1 \n");
        for v in value.iter_mut().take((num_pixel_wide - 2) as usize) {
            *v = 0;
        }
        if to_row == num_row {
            break;
        }
        from_row = to_row;
    }
    for _ in 0..num_pixel_wide {
        out.extend_from_slice(b"1 ");
    }
    out.push(b'\n');
    use std::os::unix::ffi::OsStrExt;
    let len = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
    if let Ok(mut f) = std::fs::File::create(std::ffi::OsStr::from_bytes(&filename[..len])) {
        use std::io::Write;
        let _ = f.write_all(&out);
    }
    HighsStatus::Ok
}
