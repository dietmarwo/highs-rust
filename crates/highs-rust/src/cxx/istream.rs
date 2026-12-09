//! `std::istream` extraction as libstdc++ (GCC 13) does it in the "C"
//! locale, over bytes held in memory: `std::ifstream` over a regular file
//! and `std::stringstream` over a string behave alike for reading.
//!
//! What is emulated: the state bits, the sentry (whitespace skipping),
//! `operator>>` for `std::string`, `double`, `long` and `int`,
//! `ignore(n, delim)` and `std::getline`. Numbers follow `num_get`: the
//! characters that may form a number are collected first and converted
//! after (`strtod` for doubles), so `"inf"` is not a double and `"1e"`
//! fails as a whole. A failed conversion stores 0; an overflowing one
//! stores the largest value of the sign and fails; a sentry that fails
//! leaves the variable unchanged.
//!
//! Checked against libstdc++ in `highs-oracle` (phase 5, program 11).

use super::cstdlib::{c_strtod, c_strtol};

/// `std::isspace` of the "C" locale.
#[inline]
pub fn is_space(c: u8) -> bool {
    c == b' ' || (b'\t'..=b'\r').contains(&c)
}

/// An input stream over bytes.
#[derive(Clone, Debug, Default)]
pub struct IStream {
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    fail: bool,
    bad: bool,
}

impl IStream {
    /// A stream over `bytes` (`std::stringstream ss(str)`, or an
    /// `std::ifstream` over a file's contents).
    pub fn new(bytes: Vec<u8>) -> Self {
        IStream { buf: bytes, ..Default::default() }
    }

    /// An `std::ifstream` that failed to open: every operation fails.
    pub fn failed() -> Self {
        IStream { fail: true, ..Default::default() }
    }

    /// `std::ifstream in(filename)`: the contents of the file, or a failed
    /// stream when it cannot be opened. A file that opens but cannot be
    /// read (a directory: `open` succeeds, `read` fails with `EISDIR`) is
    /// an open stream whose first read meets the end, as in libstdc++,
    /// where the failed `read` ends `underflow` like the end of the file.
    pub fn open(filename: &[u8]) -> Self {
        use std::io::Read;
        use std::os::unix::ffi::OsStrExt;
        let end = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
        match std::fs::File::open(std::ffi::OsStr::from_bytes(&filename[..end])) {
            Ok(mut f) => {
                let mut bytes = Vec::new();
                let _ = f.read_to_end(&mut bytes);
                IStream::new(bytes)
            }
            Err(_) => IStream::failed(),
        }
    }

    pub fn good(&self) -> bool {
        !(self.eof || self.fail || self.bad)
    }
    pub fn eof(&self) -> bool {
        self.eof
    }
    /// `fail()`: failbit or badbit.
    pub fn fail(&self) -> bool {
        self.fail || self.bad
    }
    pub fn bad(&self) -> bool {
        self.bad
    }
    /// The unread bytes (`rdbuf()->in_avail()` for a string stream).
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
    /// `close()`: nothing is read afterwards in the ported code.
    pub fn close(&mut self) {}

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.buf.get(self.pos).copied()
    }

    /// `sentry(is, noskipws)`: false (and failbit) unless the stream is
    /// good; skipping whitespace may reach the end (eofbit and failbit).
    fn sentry(&mut self, noskipws: bool) -> bool {
        if self.good() {
            if !noskipws {
                while let Some(c) = self.peek() {
                    if !is_space(c) {
                        break;
                    }
                    self.pos += 1;
                }
                if self.peek().is_none() {
                    self.eof = true;
                }
            }
        }
        if self.good() {
            true
        } else {
            self.fail = true;
            false
        }
    }

    /// `is >> s` for `std::string`.
    pub fn read_string(&mut self, s: &mut Vec<u8>) -> &mut Self {
        let mut extracted = 0usize;
        if self.sentry(false) {
            s.clear();
            while let Some(c) = self.peek() {
                if is_space(c) {
                    break;
                }
                s.push(c);
                self.pos += 1;
                extracted += 1;
            }
            if self.peek().is_none() {
                self.eof = true;
            }
        }
        if extracted == 0 {
            self.fail = true;
        }
        self
    }

    /// `num_get::_M_extract_float` in the "C" locale: the characters that
    /// may form a floating-point number.
    fn extract_float(&mut self) -> Vec<u8> {
        let mut x = Vec::new();
        let mut c = self.peek();
        if let Some(s) = c {
            if s == b'+' || s == b'-' {
                x.push(s);
                self.pos += 1;
                c = self.peek();
            }
        }
        let mut found_mantissa = false;
        // Leading zeros: one is kept.
        while let Some(d) = c {
            if d == b'.' || d != b'0' {
                break;
            }
            if !found_mantissa {
                x.push(b'0');
                found_mantissa = true;
            }
            self.pos += 1;
            c = self.peek();
        }
        let mut found_dec = false;
        let mut found_sci = false;
        while let Some(d) = c {
            if d.is_ascii_digit() {
                x.push(d);
                found_mantissa = true;
            } else if d == b'.' && !found_dec && !found_sci {
                x.push(b'.');
                found_dec = true;
            } else if (d == b'e' || d == b'E') && !found_sci && found_mantissa {
                x.push(b'e');
                found_sci = true;
                self.pos += 1;
                match self.peek() {
                    Some(s) if s == b'+' || s == b'-' => x.push(s),
                    Some(_) => {
                        c = self.peek();
                        continue;
                    }
                    None => break,
                }
            } else {
                break;
            }
            self.pos += 1;
            c = self.peek();
        }
        x
    }

    /// `is >> v` for `double`.
    pub fn read_double(&mut self, v: &mut f64) -> &mut Self {
        if let Some(x) = self.extract_double() {
            *v = x;
        }
        self
    }

    /// `is >> v` for `double`, returning what is stored in `v`: `None`
    /// when the sentry fails and `v` is left unchanged.
    pub fn extract_double(&mut self) -> Option<f64> {
        if !self.sentry(false) {
            return None;
        }
        let x = self.extract_float();
        let (value, used) = c_strtod(&x);
        let v = if x.is_empty() || used != x.len() {
            self.fail = true;
            0.0
        } else if value == f64::INFINITY {
            self.fail = true;
            f64::MAX
        } else if value == f64::NEG_INFINITY {
            self.fail = true;
            -f64::MAX
        } else {
            value
        };
        if self.peek().is_none() {
            self.eof = true;
        }
        Some(v)
    }

    /// `num_get::_M_extract_int` for `long`, base 10: the value and
    /// whether it failed.
    fn extract_long(&mut self) -> (i64, bool) {
        let mut c = self.peek();
        let mut negative = false;
        if let Some(s) = c {
            negative = s == b'-';
            if negative || s == b'+' {
                self.pos += 1;
                c = self.peek();
            }
        }
        let mut found_zero = false;
        let mut sep_pos = 0;
        while let Some(d) = c {
            if d == b'.' || d != b'0' {
                break;
            }
            found_zero = true;
            sep_pos += 1;
            self.pos += 1;
            c = self.peek();
        }
        let max: u64 = if negative { 1u64 << 63 } else { i64::MAX as u64 };
        let smax = max / 10;
        let mut result: u64 = 0;
        let mut overflow = false;
        while let Some(d) = c {
            if !d.is_ascii_digit() {
                break;
            }
            let digit = (d - b'0') as u64;
            if result > smax {
                overflow = true;
            } else {
                result *= 10;
                overflow |= result > max - digit;
                result = result.wrapping_add(digit);
                sep_pos += 1;
            }
            self.pos += 1;
            c = self.peek();
        }
        if sep_pos == 0 && !found_zero {
            (0, true)
        } else if overflow {
            (if negative { i64::MIN } else { i64::MAX }, true)
        } else if negative {
            ((result as i64).wrapping_neg(), false)
        } else {
            (result as i64, false)
        }
    }

    /// `is >> v` for `long` (`int64_t`).
    pub fn read_long(&mut self, v: &mut i64) -> &mut Self {
        if let Some(x) = self.extract_long_value() {
            *v = x;
        }
        self
    }

    /// `is >> v` for `long`: `None` when the sentry fails.
    pub fn extract_long_value(&mut self) -> Option<i64> {
        if !self.sentry(false) {
            return None;
        }
        let (value, failed) = self.extract_long();
        self.fail |= failed;
        if self.peek().is_none() {
            self.eof = true;
        }
        Some(value)
    }

    /// `is >> v` for `int`: a `long` limited to the range of `int`.
    pub fn read_int(&mut self, v: &mut i32) -> &mut Self {
        if let Some(x) = self.extract_int_value() {
            *v = x;
        }
        self
    }

    /// `is >> v` for `int`: `None` when the sentry fails.
    pub fn extract_int_value(&mut self) -> Option<i32> {
        if !self.sentry(false) {
            return None;
        }
        let (l, failed) = self.extract_long();
        self.fail |= failed;
        let v = if l < i32::MIN as i64 {
            self.fail = true;
            i32::MIN
        } else if l > i32::MAX as i64 {
            self.fail = true;
            i32::MAX
        } else {
            l as i32
        };
        if self.peek().is_none() {
            self.eof = true;
        }
        Some(v)
    }

    /// `is >> v` for `HighsInt`.
    pub fn read_highs_int(&mut self, v: &mut crate::util::highs_int::HighsInt) -> &mut Self {
        if let Some(x) = self.extract_highs_int() {
            *v = x;
        }
        self
    }

    /// `is >> v` for `HighsInt`: `None` when the sentry fails.
    pub fn extract_highs_int(&mut self) -> Option<crate::util::highs_int::HighsInt> {
        #[cfg(not(feature = "highsint64"))]
        {
            self.extract_int_value()
        }
        #[cfg(feature = "highsint64")]
        {
            self.extract_long_value()
        }
    }

    /// `ignore(n, delim)`, for `n` below the maximum `streamsize`: skips up
    /// to `n` bytes, or up to and including the delimiter.
    pub fn ignore(&mut self, n: i64, delim: u8) -> &mut Self {
        if self.sentry(true) && n > 0 {
            let mut gcount: i64 = 0;
            while gcount < n {
                match self.peek() {
                    Some(c) if c != delim => {
                        self.pos += 1;
                        gcount += 1;
                    }
                    _ => break,
                }
            }
            // Stopping at `n` bytes looks no further (libstdc++ 13).
            if gcount < n {
                match self.peek() {
                    None => self.eof = true,
                    Some(_) => self.pos += 1,
                }
            }
        }
        self
    }

    /// `std::getline(is, s)`: the bytes up to (and dropping) the next
    /// newline; at the end of the stream, eofbit; nothing read, failbit.
    pub fn getline(&mut self, s: &mut Vec<u8>) -> &mut Self {
        let mut extracted = 0usize;
        if self.sentry(true) {
            s.clear();
            loop {
                match self.peek() {
                    None => {
                        self.eof = true;
                        break;
                    }
                    Some(b'\n') => {
                        extracted += 1;
                        self.pos += 1;
                        break;
                    }
                    Some(c) => {
                        s.push(c);
                        self.pos += 1;
                        extracted += 1;
                    }
                }
            }
        }
        if extracted == 0 {
            self.fail = true;
        }
        self
    }
}

/// An exception of the C++ library that the original does not catch: the
/// program would terminate. The port panics with this payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CxxException(pub &'static str);

/// `std::stoi(s)`: `strtol` of the text up to the first NUL, which must
/// convert something and fit an `int`, otherwise `std::invalid_argument`
/// or `std::out_of_range` is thrown (a panic with `CxxException`).
pub fn stoi(s: &[u8]) -> i32 {
    let (v, used) = c_strtol(s, 10);
    if used == 0 {
        std::panic::panic_any(CxxException("std::invalid_argument: stoi"));
    }
    if v < i32::MIN as i64 || v > i32::MAX as i64 {
        std::panic::panic_any(CxxException("std::out_of_range: stoi"));
    }
    v as i32
}

/// `std::strspn(s.c_str(), accept)`.
pub fn strspn(s: &[u8], accept: &[u8]) -> usize {
    s.iter().take_while(|&&c| c != 0 && accept.contains(&c)).count()
}
