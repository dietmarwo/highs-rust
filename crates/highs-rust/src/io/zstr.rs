//! How the readers open their input files: `std::ifstream` in a build
//! without zlib, `zstr::ifstream` (transparent decompression, MIT licence,
//! Matei David) in a build with it (cargo feature `zlib`, mirroring the CMake
//! option `ZLIB`).
//!
//! With zlib, the reader sees the bytes that `zstr::istreambuf::underflow`
//! delivers, batch by batch, until the input ends or an underflow throws.
//! `InputFile::data` is everything delivered before that, and
//! `InputFile::error` the exception's `what()`. Decompression calls the
//! system zlib through FFI with the same buffer sizes and call sequence as
//! zstr (rule R5), so batch boundaries and error points are those of the
//! original.
//!
//! What happens at an error point depends on the reader (see each reader):
//! the MPS readers open with `open()`, which leaves the stream without
//! exceptions, so the stream just goes bad; the LP reader constructs the
//! stream with `exceptions(badbit)`, so the exception reaches it.

/// What a reader sees when it opens and reads a file.
#[derive(Clone, Debug, Default)]
pub struct InputFile {
    /// The bytes delivered before the input ended or an error occurred.
    pub data: Vec<u8>,
    /// The `what()` of the exception that stopped delivery, if any.
    pub error: Option<Vec<u8>>,
}

/// Why opening failed.
#[derive(Clone, Debug)]
pub enum OpenError {
    /// `std::ifstream` failed to open (no message).
    Plain,
    /// `strict_fstream` threw; its `what()`.
    Strict(Vec<u8>),
}

fn os_path(filename: &[u8]) -> &std::ffi::OsStr {
    use std::os::unix::ffi::OsStrExt;
    let len = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
    std::ffi::OsStr::from_bytes(&filename[..len])
}

/// The bytes a reader sees when it opens `filename` (see the readers for
/// the buffer size each uses), or why the open failed.
pub fn open_input(filename: &[u8], buff_size: usize) -> Result<InputFile, OpenError> {
    #[cfg(not(feature = "zlib"))]
    {
        let _ = buff_size;
        match std::fs::read(os_path(filename)) {
            Ok(b) => Ok(InputFile { data: b, error: None }),
            // `std::ifstream` opens a directory; reading it fails at once.
            Err(e) if e.kind() == std::io::ErrorKind::IsADirectory => Ok(InputFile::default()),
            Err(_) => Err(OpenError::Plain),
        }
    }
    #[cfg(feature = "zlib")]
    {
        let raw = strict_open(filename)?;
        Ok(zlib::deliver(&raw, buff_size))
    }
}

/// `strict_fstream::ifstream::open(filename, in)`: `check_open` (open
/// failed) then `check_peek` (a directory opens but fails the peek).
#[cfg(feature = "zlib")]
fn strict_open(filename: &[u8]) -> Result<Vec<u8>, OpenError> {
    extern "C" {
        fn strerror(errnum: i32) -> *const std::os::raw::c_char;
    }
    let message = |what: &str, errno: i32| -> Vec<u8> {
        let text = unsafe { std::ffi::CStr::from_ptr(strerror(errno)) }.to_bytes().to_vec();
        let name_len = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
        [b"strict_fstream: open('".as_slice(), &filename[..name_len], b"',in): ", what.as_bytes(), b": ", &text]
            .concat()
    };
    match std::fs::read(os_path(filename)) {
        Ok(b) => Ok(b),
        Err(e) if e.kind() == std::io::ErrorKind::IsADirectory => {
            Err(OpenError::Strict(message("peek failed", e.raw_os_error().unwrap_or(21))))
        }
        Err(e) => Err(OpenError::Strict(message("open failed", e.raw_os_error().unwrap_or(0)))),
    }
}

/// `ZLIB_VERSION`: the version in the `zlib.h` that the reference is built
/// against (zlib builds only). On the reference platform (Ubuntu 24.04,
/// PLAN.md §2) the header says "1.3", while the library loaded at run time
/// reports "1.3.1.zlib-ng" (`zlibVersion()`); the original prints the
/// header's macro.
#[cfg(feature = "zlib")]
pub const ZLIB_VERSION: &str = "1.3";

/// The version string of the zlib library loaded at run time (zlib builds
/// only).
#[cfg(feature = "zlib")]
pub fn zlib_runtime_version() -> String {
    zlib::version()
}

#[cfg(feature = "zlib")]
mod zlib {
    use super::InputFile;
    use std::os::raw::{c_char, c_int, c_ulong, c_void};

    #[repr(C)]
    struct ZStream {
        next_in: *const u8,
        avail_in: u32,
        total_in: c_ulong,
        next_out: *mut u8,
        avail_out: u32,
        total_out: c_ulong,
        msg: *const c_char,
        state: *mut c_void,
        zalloc: *const c_void,
        zfree: *const c_void,
        opaque: *mut c_void,
        data_type: c_int,
        adler: c_ulong,
        reserved: c_ulong,
    }

    #[link(name = "z")]
    extern "C" {
        fn zlibVersion() -> *const c_char;
        fn inflateInit2_(strm: *mut ZStream, window_bits: c_int, version: *const c_char, stream_size: c_int) -> c_int;
        fn inflate(strm: *mut ZStream, flush: c_int) -> c_int;
        fn inflateEnd(strm: *mut ZStream) -> c_int;
    }

    /// `zlibVersion()`: the version of the zlib in use (the reference's
    /// `ZLIB_VERSION` is that of the same system library).
    pub fn version() -> String {
        let p = unsafe { zlibVersion() };
        unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    const Z_OK: c_int = 0;
    const Z_STREAM_END: c_int = 1;
    const Z_STREAM_ERROR: c_int = -2;
    const Z_DATA_ERROR: c_int = -3;
    const Z_MEM_ERROR: c_int = -4;
    const Z_BUF_ERROR: c_int = -5;
    const Z_VERSION_ERROR: c_int = -6;

    /// `zstr::detail::z_stream_wrapper` for input: boxed, because zlib keeps
    /// a pointer back to the stream and rejects a moved one.
    struct Inflater {
        z: Box<ZStream>,
    }

    impl Inflater {
        fn new() -> Result<Self, Vec<u8>> {
            let mut z = Box::new(ZStream {
                next_in: std::ptr::null(),
                avail_in: 0,
                total_in: 0,
                next_out: std::ptr::null_mut(),
                avail_out: 0,
                total_out: 0,
                msg: std::ptr::null(),
                state: std::ptr::null_mut(),
                zalloc: std::ptr::null(),
                zfree: std::ptr::null(),
                opaque: std::ptr::null_mut(),
                data_type: 0,
                adler: 0,
                reserved: 0,
            });
            let ret = unsafe {
                inflateInit2_(&mut *z, 15 + 32, zlibVersion(), std::mem::size_of::<ZStream>() as c_int)
            };
            if ret != Z_OK {
                return Err(exception_message(&z, ret));
            }
            Ok(Inflater { z })
        }
    }

    impl Drop for Inflater {
        fn drop(&mut self) {
            unsafe {
                inflateEnd(&mut *self.z);
            }
        }
    }

    /// `zstr::Exception::error_to_message(zstrm, ret)` followed by what
    /// `std::ios_base::failure` appends (": iostream error"). The pointer
    /// values in the parenthesis differ between runs, as in the original.
    fn exception_message(z: &ZStream, ret: c_int) -> Vec<u8> {
        let mut msg = b"zlib: ".to_vec();
        match ret {
            Z_STREAM_ERROR => msg.extend_from_slice(b"Z_STREAM_ERROR: "),
            Z_DATA_ERROR => msg.extend_from_slice(b"Z_DATA_ERROR: "),
            Z_MEM_ERROR => msg.extend_from_slice(b"Z_MEM_ERROR: "),
            Z_VERSION_ERROR => msg.extend_from_slice(b"Z_VERSION_ERROR: "),
            Z_BUF_ERROR => msg.extend_from_slice(b"Z_BUF_ERROR: "),
            _ => msg.extend_from_slice(format!("[{ret}]: ").as_bytes()),
        }
        if !z.msg.is_null() {
            msg.extend_from_slice(unsafe { std::ffi::CStr::from_ptr(z.msg) }.to_bytes());
        }
        msg.extend_from_slice(
            format!(
                " (next_in: {}, avail_in: {}, next_out: {}, avail_out: {})",
                z.next_in as usize, z.avail_in, z.next_out as usize, z.avail_out
            )
            .as_bytes(),
        );
        msg.extend_from_slice(b": iostream error");
        msg
    }

    /// Runs `zstr::istreambuf::underflow` until the input ends or a call
    /// throws, over a file read in `buff_size` chunks.
    pub(super) fn deliver(raw: &[u8], buff_size: usize) -> InputFile {
        let mut out: Vec<u8> = Vec::new();
        let mut raw_pos = 0usize;
        let mut in_buf: Vec<u8> = Vec::new();
        let mut in_start = 0usize;
        let mut auto_detect_run = false;
        let mut is_text = false;
        let mut zs: Option<Inflater> = None;
        let mut out_buf = vec![0u8; buff_size];
        loop {
            // One underflow.
            let mut out_free = 0usize;
            let mut tries = 0;
            loop {
                tries += 1;
                if tries > 1000 {
                    return InputFile {
                        data: out,
                        error: Some(b"Failed to fill buffer after 1000 tries: iostream error".to_vec()),
                    };
                }
                if in_start == in_buf.len() {
                    let n = buff_size.min(raw.len() - raw_pos);
                    in_buf = raw[raw_pos..raw_pos + n].to_vec();
                    raw_pos += n;
                    in_start = 0;
                    if n == 0 {
                        break;
                    }
                }
                if !auto_detect_run {
                    auto_detect_run = true;
                    let b = &in_buf[in_start..];
                    is_text = !(b.len() >= 2
                        && ((b[0] == 0x1F && b[1] == 0x8B)
                            || (b[0] == 0x78 && (b[1] == 0x01 || b[1] == 0x9C || b[1] == 0xDA))));
                }
                if is_text {
                    let n = in_buf.len();
                    out_buf[..n].copy_from_slice(&in_buf);
                    out_free = n;
                    in_buf.clear();
                    in_start = 0;
                } else {
                    if zs.is_none() {
                        match Inflater::new() {
                            Ok(i) => zs = Some(i),
                            Err(m) => return InputFile { data: out, error: Some(m) },
                        }
                    }
                    let inf = zs.as_mut().unwrap();
                    let z = &mut *inf.z;
                    z.next_in = in_buf[in_start..].as_ptr();
                    z.avail_in = (in_buf.len() - in_start) as u32;
                    z.next_out = out_buf[out_free..].as_mut_ptr();
                    z.avail_out = (buff_size - out_free) as u32;
                    let ret = unsafe { inflate(z, 0) };
                    if ret != Z_OK && ret != Z_STREAM_END {
                        let m = exception_message(z, ret);
                        return InputFile { data: out, error: Some(m) };
                    }
                    in_start = in_buf.len() - z.avail_in as usize;
                    out_free = buff_size - z.avail_out as usize;
                    if ret == Z_STREAM_END {
                        zs = None;
                    }
                }
                if out_free != 0 {
                    break;
                }
            }
            if out_free == 0 {
                return InputFile { data: out, error: None };
            }
            out.extend_from_slice(&out_buf[..out_free]);
        }
    }
}
