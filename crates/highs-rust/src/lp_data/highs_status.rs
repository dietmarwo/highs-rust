//! Port of `highs/lp_data/HighsStatus.h` and `HighsStatus.cpp`.

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum HighsStatus {
    Error = -1,
    #[default]
    Ok = 0,
    Warning = 1,
}

/// `highsStatusToString(status)`.
pub fn highs_status_to_string(status: HighsStatus) -> &'static str {
    match status {
        HighsStatus::Ok => "OK",
        HighsStatus::Warning => "Warning",
        HighsStatus::Error => "Error",
    }
}

/// `interpretCallStatus(log_options, call_status, from_return_status,
/// message)`.
pub fn interpret_call_status(
    log_options: &HighsLogOptions,
    call_status: HighsStatus,
    from_return_status: HighsStatus,
    message: &str,
) -> HighsStatus {
    let to_return_status = worse_status(call_status, from_return_status);
    if call_status != HighsStatus::Ok {
        highs_log_dev(
            log_options,
            HighsLogType::Warning,
            "%s return of HighsStatus::%s\n",
            &[Arg::S(message.as_bytes()), Arg::S(highs_status_to_string(call_status).as_bytes())],
        );
    }
    to_return_status
}

/// `worseStatus(status0, status1)`.
pub fn worse_status(status0: HighsStatus, status1: HighsStatus) -> HighsStatus {
    if status0 == HighsStatus::Error || status1 == HighsStatus::Error {
        HighsStatus::Error
    } else if status0 == HighsStatus::Warning || status1 == HighsStatus::Warning {
        HighsStatus::Warning
    } else {
        HighsStatus::Ok
    }
}
