//! String-to-number conversions of the C library (`atof`, `sscanf`), used
//! where HiGHS parses text with them. Their acceptance rules (partial
//! prefixes, overflow handling) differ from Rust's `parse`, so the port calls
//! the same functions.

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_long};

extern "C" {
    fn atof(s: *const c_char) -> f64;
    fn strtod(s: *const c_char, end: *mut *mut c_char) -> f64;
    fn sscanf(s: *const c_char, fmt: *const c_char, ...) -> c_int;
    fn atoi(s: *const c_char) -> c_int;
    fn strtol(s: *const c_char, end: *mut *mut c_char, base: c_int) -> c_long;
}

fn cstr(s: &[u8]) -> CString {
    let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
    CString::new(&s[..end]).expect("no NUL")
}

/// `atof(s)`.
pub fn c_atof(s: &[u8]) -> f64 {
    let c = cstr(s);
    unsafe { atof(c.as_ptr()) }
}

/// `strtod(s, &end)`: value and number of bytes consumed.
pub fn c_strtod(s: &[u8]) -> (f64, usize) {
    let c = cstr(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    let v = unsafe { strtod(c.as_ptr(), &mut end) };
    (v, end as usize - c.as_ptr() as usize)
}

/// `atoi(s)`.
pub fn c_atoi(s: &[u8]) -> i32 {
    let c = cstr(s);
    unsafe { atoi(c.as_ptr()) }
}

/// `strtol(s, &end, base)`: value and number of bytes consumed.
pub fn c_strtol(s: &[u8], base: i32) -> (i64, usize) {
    let c = cstr(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    let v = unsafe { strtol(c.as_ptr(), &mut end, base) };
    (v as i64, end as usize - c.as_ptr() as usize)
}

/// `sscanf(s, "%" HIGHSINT_FORMAT "%n", &value, &n)`: returns the result of
/// sscanf, the value (left unchanged at `init` if nothing was assigned, as
/// C leaves the variable) and the scanned character count (unchanged at
/// `init_n` if `%n` was not reached).
pub fn c_sscanf_highs_int(
    s: &[u8],
    init: crate::util::highs_int::HighsInt,
    init_n: i32,
) -> (i32, crate::util::highs_int::HighsInt, i32) {
    let c = cstr(s);
    let mut v = init;
    let mut n: c_int = init_n;
    #[cfg(not(feature = "highsint64"))]
    let fmt = b"%d%n\0";
    #[cfg(feature = "highsint64")]
    let fmt = b"%ld%n\0";
    let r = unsafe { sscanf(c.as_ptr(), fmt.as_ptr() as *const c_char, &mut v as *mut _, &mut n as *mut c_int) };
    (r, v, n)
}
