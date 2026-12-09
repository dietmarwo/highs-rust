//! `printf`-style formatting with the C library's own conversion code
//! (rule R9, hazard H12).
//!
//! HiGHS formats logs and files with `printf`/`snprintf`. Rust's `format!`
//! rounds and prints floating-point numbers differently (`%g`, `%e`,
//! precision, exponent digits), so the port formats through libc `snprintf`:
//! the format string is split into pieces with one conversion each, and each
//! piece is formatted by `snprintf` with a single typed argument. The result
//! is byte-identical to formatting the whole string in one call.
//!
//! Integer conversions take any length modifier in the format (`%d`, `%ld`,
//! `%" HIGHSINT_FORMAT "`, `%zu`); the value is passed as a 64-bit integer
//! with the `ll` modifier, which prints the same digits.

use std::ffi::CString;
use std::os::raw::{c_char, c_int};

extern "C" {
    fn snprintf(buf: *mut c_char, size: usize, fmt: *const c_char, ...) -> c_int;
}

/// One argument of a formatted print.
#[derive(Clone, Copy, Debug)]
pub enum Arg<'a> {
    /// Signed integer (`%d`, `%i`, `%ld`, ...).
    I(i64),
    /// Unsigned integer (`%u`, `%x`, `%zu`, ...).
    U(u64),
    /// Floating point (`%f`, `%e`, `%g`, `%a`, ...).
    F(f64),
    /// C string (`%s`); bytes up to the first NUL are printed.
    S(&'a [u8]),
    /// Character (`%c`).
    C(u8),
}

impl<'a> From<&'a str> for Arg<'a> {
    fn from(s: &'a str) -> Self {
        Arg::S(s.as_bytes())
    }
}
impl<'a> From<&'a String> for Arg<'a> {
    fn from(s: &'a String) -> Self {
        Arg::S(s.as_bytes())
    }
}
impl<'a> From<&'a [u8]> for Arg<'a> {
    fn from(s: &'a [u8]) -> Self {
        Arg::S(s)
    }
}
impl<'a> From<&'a Vec<u8>> for Arg<'a> {
    fn from(s: &'a Vec<u8>) -> Self {
        Arg::S(s.as_slice())
    }
}
impl From<f64> for Arg<'_> {
    fn from(v: f64) -> Self {
        Arg::F(v)
    }
}
impl From<i32> for Arg<'_> {
    fn from(v: i32) -> Self {
        Arg::I(v as i64)
    }
}
impl From<i64> for Arg<'_> {
    fn from(v: i64) -> Self {
        Arg::I(v)
    }
}
impl From<u32> for Arg<'_> {
    fn from(v: u32) -> Self {
        Arg::U(v as u64)
    }
}
impl From<u64> for Arg<'_> {
    fn from(v: u64) -> Self {
        Arg::U(v)
    }
}
impl From<usize> for Arg<'_> {
    fn from(v: usize) -> Self {
        Arg::U(v as u64)
    }
}
impl From<bool> for Arg<'_> {
    fn from(v: bool) -> Self {
        Arg::I(v as i64)
    }
}

fn snprintf_one(spec: &[u8], arg: Option<Arg>, out: &mut Vec<u8>) {
    let fmt = CString::new(spec).expect("format piece without NUL");
    let mut buf = vec![0u8; 128];
    loop {
        let n = unsafe {
            let p = buf.as_mut_ptr() as *mut c_char;
            let l = buf.len();
            match arg {
                None => snprintf(p, l, fmt.as_ptr()),
                Some(Arg::I(v)) => snprintf(p, l, fmt.as_ptr(), v as std::os::raw::c_longlong),
                Some(Arg::U(v)) => snprintf(p, l, fmt.as_ptr(), v as std::os::raw::c_ulonglong),
                Some(Arg::F(v)) => snprintf(p, l, fmt.as_ptr(), v),
                Some(Arg::C(v)) => snprintf(p, l, fmt.as_ptr(), v as c_int),
                Some(Arg::S(s)) => {
                    let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                    let cs = CString::new(&s[..end]).expect("no NUL");
                    snprintf(p, l, fmt.as_ptr(), cs.as_ptr())
                }
            }
        };
        assert!(n >= 0, "snprintf failed");
        let n = n as usize;
        if n < buf.len() {
            out.extend_from_slice(&buf[..n]);
            return;
        }
        buf = vec![0u8; n + 1];
    }
}

/// `sprintf(fmt, args...)` into bytes.
pub fn format_bytes(fmt: &str, args: &[Arg]) -> Vec<u8> {
    let f = fmt.as_bytes();
    let mut out = Vec::with_capacity(f.len() + 16);
    let mut i = 0usize;
    let mut next_arg = 0usize;
    while i < f.len() {
        if f[i] != b'%' {
            let start = i;
            while i < f.len() && f[i] != b'%' {
                i += 1;
            }
            out.extend_from_slice(&f[start..i]);
            continue;
        }
        if i + 1 < f.len() && f[i + 1] == b'%' {
            out.push(b'%');
            i += 2;
            continue;
        }
        // parse one conversion: flags, width, precision, length, conversion
        let start = i;
        i += 1;
        while i < f.len() && b"-+ #0'".contains(&f[i]) {
            i += 1;
        }
        let mut star_width = false;
        if i < f.len() && f[i] == b'*' {
            star_width = true;
            i += 1;
        }
        while i < f.len() && f[i].is_ascii_digit() {
            i += 1;
        }
        if i < f.len() && f[i] == b'.' {
            i += 1;
            while i < f.len() && f[i].is_ascii_digit() {
                i += 1;
            }
        }
        let flags_end = i;
        while i < f.len() && b"hlLqjzt".contains(&f[i]) {
            i += 1;
        }
        assert!(i < f.len(), "incomplete conversion in format {fmt:?}");
        let conv = f[i];
        i += 1;
        assert!(!star_width, "'*' width is not supported");
        let mut spec: Vec<u8> = f[start..flags_end].to_vec();
        let arg = args.get(next_arg).copied();
        next_arg += 1;
        match conv {
            b'd' | b'i' => {
                spec.extend_from_slice(b"ll");
                spec.push(conv);
                let a = match arg {
                    Some(Arg::I(v)) => Arg::I(v),
                    Some(Arg::U(v)) => Arg::I(v as i64),
                    other => panic!("%{} needs an integer, got {other:?} in {fmt:?}", conv as char),
                };
                snprintf_one(&spec, Some(a), &mut out);
            }
            b'u' | b'x' | b'X' | b'o' => {
                spec.extend_from_slice(b"ll");
                spec.push(conv);
                let a = match arg {
                    Some(Arg::U(v)) => Arg::U(v),
                    Some(Arg::I(v)) => Arg::U(v as u64),
                    other => panic!("%{} needs an integer, got {other:?} in {fmt:?}", conv as char),
                };
                snprintf_one(&spec, Some(a), &mut out);
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                spec.push(conv);
                let a = match arg {
                    Some(Arg::F(v)) => Arg::F(v),
                    other => panic!("%{} needs a double, got {other:?} in {fmt:?}", conv as char),
                };
                snprintf_one(&spec, Some(a), &mut out);
            }
            b's' => {
                spec.push(b's');
                let a = match arg {
                    Some(Arg::S(s)) => Arg::S(s),
                    other => panic!("%s needs a string, got {other:?} in {fmt:?}", ),
                };
                snprintf_one(&spec, Some(a), &mut out);
            }
            b'c' => {
                spec.push(b'c');
                let a = match arg {
                    Some(Arg::C(c)) => Arg::C(c),
                    Some(Arg::I(v)) => Arg::C(v as u8),
                    other => panic!("%c needs a char, got {other:?} in {fmt:?}"),
                };
                snprintf_one(&spec, Some(a), &mut out);
            }
            _ => panic!("unsupported conversion %{} in {fmt:?}", conv as char),
        }
    }
    out
}

/// `sprintf(fmt, args...)` as a `String` (lossy only for non-UTF-8 `%s`
/// arguments, which the byte version keeps).
pub fn format(fmt: &str, args: &[Arg]) -> String {
    String::from_utf8_lossy(&format_bytes(fmt, args)).into_owned()
}

/// `printf(fmt, args...)` to standard output.
pub fn printf(fmt: &str, args: &[Arg]) {
    use std::io::Write;
    let b = format_bytes(fmt, args);
    let captured = STDOUT_CAPTURE.with(|c| match c.borrow_mut().as_mut() {
        Some(buf) => {
            buf.extend_from_slice(&b);
            true
        }
        None => false,
    });
    if !captured {
        let _ = std::io::stdout().write_all(&b);
    }
}

/// Writes bytes to standard output as `fwrite(..., stdout)` would, through
/// the same capture as `printf`.
pub fn stdout_write(b: &[u8]) {
    let captured = STDOUT_CAPTURE.with(|c| match c.borrow_mut().as_mut() {
        Some(buf) => {
            buf.extend_from_slice(b);
            true
        }
        None => false,
    });
    if !captured {
        use std::io::Write;
        let _ = std::io::stdout().write_all(b);
    }
}

thread_local! {
    static STDOUT_CAPTURE: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` with this thread's `printf` output collected instead of
/// written to standard output, and returns the result and the output. Not
/// part of the original: the differential tests compare the output of
/// `printf` reports with it.
pub fn capture_printf<R>(f: impl FnOnce() -> R) -> (R, Vec<u8>) {
    /// Restores the previous capture, also when `f` unwinds.
    struct Restore(Option<Option<Vec<u8>>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                STDOUT_CAPTURE.with(|c| *c.borrow_mut() = previous);
            }
        }
    }
    let mut guard = Restore(Some(STDOUT_CAPTURE.with(|c| c.borrow_mut().replace(Vec::new()))));
    let r = f();
    let out = STDOUT_CAPTURE.with(|c| c.borrow_mut().take().unwrap_or_default());
    STDOUT_CAPTURE.with(|c| *c.borrow_mut() = guard.0.take().unwrap());
    (r, out)
}

/// `cfmt!("%d %s", a, b)` builds the argument list with `Arg::from`.
#[macro_export]
macro_rules! cfmt {
    ($fmt:expr $(, $a:expr)* $(,)?) => {
        $crate::cxx::printf::format($fmt, &[$($crate::cxx::printf::Arg::from($a)),*])
    };
}
