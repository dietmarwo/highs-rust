//! Port of `highs/lp_data/HighsDebug.{h,cpp}`.

use crate::lp_data::hconst::HighsDebugStatus;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

/// `debugDebugToHighsStatus(debug_status)`.
pub fn debug_debug_to_highs_status(debug_status: HighsDebugStatus) -> HighsStatus {
    use HighsDebugStatus as D;
    match debug_status {
        D::NotChecked | D::Ok | D::SmallError => HighsStatus::Ok,
        D::Warning | D::LargeError => HighsStatus::Warning,
        D::Error | D::ExcessiveError | D::LogicalError => HighsStatus::Error,
    }
}

/// `debugWorseStatus(status0, status1)`: the larger of the two.
pub fn debug_worse_status(status0: HighsDebugStatus, status1: HighsDebugStatus) -> HighsDebugStatus {
    if (status0 as HighsInt) < (status1 as HighsInt) {
        status1
    } else {
        status0
    }
}

/// `debugVectorRightSize(v, right_size)` (both overloads).
pub fn debug_vector_right_size<T>(v: &[T], right_size: HighsInt) -> bool {
    v.len() as HighsInt == right_size
}
