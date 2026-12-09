//! The oracle: the original C++ HiGHS, compiled from the pinned upstream
//! sources, behind `extern "C"` shims; plus input generators for the
//! differential tests in `tests/`.

use highs_rust::util::highs_int::{HighsInt, HighsUInt};

/// Upstream commit the shims were compiled from (checked against
/// `upstream.lock` by build.rs).
pub const COMMIT: &str = env!("HIGHS_ORACLE_COMMIT");
/// `int32` or `int64` (`HIGHSINT64`).
pub const VARIANT: &str = env!("HIGHS_ORACLE_VARIANT");

pub mod dump;

pub mod ffi {
    use super::*;
    extern "C" {
        pub fn oracle_highsint_bytes() -> i32;

        pub fn oracle_frexp(x: f64, e: *mut i32) -> f64;
        pub fn oracle_ldexp(x: f64, n: i32) -> f64;
        pub fn oracle_cvt_i64(x: f64) -> i64;
        pub fn oracle_cvt_i32(x: f64) -> i32;
        pub fn oracle_cvt_i16(x: f64) -> i16;
        pub fn oracle_cvt_u64(x: f64) -> u64;
        pub fn oracle_fmod(a: f64, b: f64) -> f64;
        pub fn oracle_std_min(a: f64, b: f64) -> f64;
        pub fn oracle_std_max(a: f64, b: f64) -> f64;

        pub fn oracle_cdouble_op(op: i32, a: *const f64, b: *const f64, d: f64, e: i32, out: *mut f64);
        pub fn oracle_cdouble_cmp(a: *const f64, b: *const f64, d: f64) -> u32;
        pub fn oracle_cdouble_to_double(a: *const f64) -> f64;
        pub fn oracle_cdouble_program(
            code: *const i32,
            ninstr: usize,
            consts: *const f64,
            nconst: usize,
            regs: *mut f64,
            nregs: usize,
            trace: *mut f64,
        );

        pub fn oracle_log2i_u64(n: u64) -> i32;
        pub fn oracle_log2i_u32(n: u32) -> i32;
        pub fn oracle_popcnt(x: u64) -> i32;
        pub fn oracle_multiply_modM61(a: u64, b: u64) -> u64;
        pub fn oracle_modexp_M61(a: u64, e: u64) -> u64;
        pub fn oracle_multiply_modM31(a: u32, b: u32) -> u32;
        pub fn oracle_modexp_M31(a: u32, e: u64) -> u32;
        pub fn oracle_pair_hash(k: i32, a: u32, b: u32) -> u64;
        pub fn oracle_sparse_combine(h: *mut u64, i: HighsInt, v: u64);
        pub fn oracle_sparse_inverse_combine(h: *mut u64, i: HighsInt, v: u64);
        pub fn oracle_sparse_combine_index(h: *mut u64, i: HighsInt);
        pub fn oracle_sparse_inverse_combine_index(h: *mut u64, i: HighsInt);
        pub fn oracle_sparse_combine32(h: *mut u32, i: HighsInt, v: u64);
        pub fn oracle_sparse_inverse_combine32(h: *mut u32, i: HighsInt, v: u64);
        pub fn oracle_vector_hash_u8(p: *const u8, n: usize) -> u64;
        pub fn oracle_vector_hash_highsint(p: *const HighsInt, n: usize) -> u64;
        pub fn oracle_vector_hash_double(p: *const f64, n: usize) -> u64;
        pub fn oracle_hash_vector_highsint(p: *const HighsInt, n: usize) -> u64;
        pub fn oracle_equal_vector_double(a: *const f64, na: usize, b: *const f64, nb: usize) -> i32;
        pub fn oracle_vector_equal_double(a: *const f64, na: usize, b: *const f64, nb: usize) -> i32;
        pub fn oracle_hash_bytes(p: *const u8, n: usize) -> u64;
        pub fn oracle_hash_highsint(x: HighsInt) -> u64;
        pub fn oracle_hash_u32(x: u32) -> u64;
        pub fn oracle_hash_u64(x: u64) -> u64;
        pub fn oracle_hash_double(x: f64) -> u64;
        pub fn oracle_hash_pair_highsint(a: HighsInt, b: HighsInt) -> u64;
        pub fn oracle_hash_pair_u32(a: u32, b: u32) -> u64;
        pub fn oracle_hash_tuple_iiu(a: HighsInt, b: HighsInt, c: HighsUInt) -> u64;
        pub fn oracle_hash_tuple_iii(a: HighsInt, b: HighsInt, c: HighsInt) -> u64;
        pub fn oracle_tuple_iiu_bytes(a: HighsInt, b: HighsInt, c: HighsUInt, out: *mut u8) -> usize;
        pub fn oracle_double_hash_code(x: f64) -> u32;

        pub fn oracle_random_run(seed: u64, ops: *const i32, args: *const i64, n: usize, out: *mut u64);
        pub fn oracle_random_shuffle(seed: u64, data: *mut HighsInt, n: HighsInt);

        pub fn oracle_int_mod_i64(a: i64, m: i64) -> i64;
        pub fn oracle_int_mod_f64(a: f64, m: f64) -> f64;
        pub fn oracle_nearest_integer(x: f64) -> i64;
        pub fn oracle_is_integral(x: f64, eps: f64) -> i32;
        pub fn oracle_modular_inverse(a: i64, m: i64) -> i64;
        pub fn oracle_gcd(a: i64, b: i64) -> i64;
        pub fn oracle_denominator(x: f64, eps: f64, maxdenom: i64) -> i64;
        pub fn oracle_integral_scale(vals: *const f64, n: HighsInt, deltadown: f64, deltaup: f64) -> f64;
    }
}

/// Deterministic input generator (splitmix64). Tests print their seed so a
/// failure can be replayed.
#[derive(Clone, Debug)]
pub struct Gen {
    s: u64,
}

impl Gen {
    pub fn new(seed: u64) -> Self {
        Self { s: seed ^ 0x6a09_e667_f3bc_c909 }
    }

    pub fn u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn u32(&mut self) -> u32 {
        (self.u64() >> 32) as u32
    }

    /// Uniform in `[0, n)`.
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.u64() % n
        }
    }

    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo) as u64 + 1) as i64
    }

    pub fn coin(&mut self, p_percent: u64) -> bool {
        self.below(100) < p_percent
    }

    /// Any bit pattern: NaNs (with payloads), infinities, subnormals, zeros.
    pub fn f64_bits(&mut self) -> f64 {
        f64::from_bits(self.u64())
    }

    /// Finite doubles over a wide range of magnitudes.
    pub fn f64_wide(&mut self) -> f64 {
        let m = (self.u64() >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
        let e = self.range_i64(-60, 60) as i32;
        let s = if self.coin(50) { -1.0 } else { 1.0 };
        s * (0.5 + m) * 2f64.powi(e)
    }

    /// Values that stress the special cases: integers, halves, near-integers,
    /// powers of two, tiny and huge numbers, signed zeros, infinities, NaN.
    pub fn f64_special(&mut self) -> f64 {
        let s = if self.coin(50) { -1.0 } else { 1.0 };
        match self.below(16) {
            0 => 0.0 * s,
            1 => s * self.below(10) as f64,
            2 => s * (self.below(2000) as f64) / 2.0,
            3 => s * ((self.range_i64(1, 1 << 20) as f64) + s * f64::EPSILON * self.below(8) as f64),
            4 => s * 2f64.powi(self.range_i64(-1074, 1023) as i32),
            5 => s * f64::MIN_POSITIVE * (self.below(1 << 20) as f64) / (1u64 << 20) as f64, // subnormal
            6 => s * f64::MAX * (1.0 - self.below(4) as f64 * 1e-16),
            7 => s * f64::INFINITY,
            8 => f64::NAN,
            9 => s * (1.0 - f64::EPSILON / 2.0 * self.below(4) as f64),
            10 => s * (self.range_i64(1, 1_000_000) as f64) / (self.range_i64(1, 1000) as f64),
            11 => s * 9007199254740992.0 * (1.0 + self.below(4) as f64 * f64::EPSILON),
            12 => s * 9.223372036854775808e18 * (1.0 + (self.below(5) as f64 - 2.0) * f64::EPSILON),
            13 => s * 2.147483648e9 + (self.below(5) as f64 - 2.0),
            14 => s * 0.5 + (self.below(5) as f64 - 2.0) * f64::EPSILON,
            _ => self.f64_wide(),
        }
    }

    /// Mixture used by most tests.
    pub fn f64_mix(&mut self) -> f64 {
        match self.below(10) {
            0 | 1 => self.f64_bits(),
            2..=5 => self.f64_special(),
            _ => self.f64_wide(),
        }
    }

    /// A `HighsCDouble` state `(hi, lo)`: normalised, unnormalised or special.
    pub fn cdouble_parts(&mut self) -> (f64, f64) {
        match self.below(6) {
            0 => (self.f64_mix(), 0.0),
            1 | 2 => {
                let hi = self.f64_wide();
                let lo = hi * f64::EPSILON * (self.f64_wide() / 2f64.powi(60)).fract();
                (hi, lo)
            }
            3 => (self.f64_wide(), self.f64_wide()),
            4 => (self.f64_special(), self.f64_special()),
            _ => (self.f64_mix(), self.f64_mix()),
        }
    }
}

/// NaN results whose payload or sign differ between C++ and Rust.
pub static NAN_PAYLOAD_DIFFS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Equality of doubles for the equivalence gates: bit for bit (so `-0.0`
/// differs from `0.0`), except that any two NaNs are equal.
///
/// Neither language fixes the payload or sign of a NaN produced by an
/// operation: LLVM and GCC may commute `a + b` (which changes which operand's
/// NaN propagates on x86), and Rust's float semantics leave NaN payloads
/// unspecified. HiGHS can only observe NaN through comparisons and `isnan`,
/// so the gates compare NaN as a class and count payload differences.
pub fn same(a: f64, b: f64) -> bool {
    if a.to_bits() == b.to_bits() {
        return true;
    }
    if a.is_nan() && b.is_nan() {
        NAN_PAYLOAD_DIFFS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Counter of checked cases, reported by each test.
#[derive(Default, Debug)]
pub struct Tally {
    pub cases: u64,
}

impl Tally {
    pub fn report(&self, name: &str) {
        eprintln!(
            "[{VARIANT} {}] {name}: {} cases identical (NaN payload differences so far in this binary: {})",
            &COMMIT[..10],
            self.cases,
            NAN_PAYLOAD_DIFFS.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
}

/// FNV-1a digest, the Rust mirror of `struct Fnv` in the shims.
#[derive(Clone, Copy, Debug)]
pub struct Fnv(pub u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(1469598103934665603)
    }
}

impl Fnv {
    pub fn bytes(&mut self, b: &[u8]) {
        for &c in b {
            self.0 ^= c as u64;
            self.0 = self.0.wrapping_mul(1099511628211);
        }
    }
    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    pub fn i64(&mut self, v: i64) {
        self.bytes(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.bytes(&v.to_le_bytes());
    }
}

pub mod ffi2 {
    use super::*;
    use std::os::raw::c_char;
    extern "C" {
        pub fn oracle_log(x: f64) -> f64;
        pub fn oracle_log2(x: f64) -> f64;
        pub fn oracle_log10(x: f64) -> f64;
        pub fn oracle_exp(x: f64) -> f64;
        pub fn oracle_pow(x: f64, y: f64) -> f64;

        pub fn oracle_ht_run(
            kind: i32,
            ops: *const i32,
            args: *const i64,
            n: usize,
            flat: *const HighsInt,
            off: *const i64,
            results: *mut u64,
            digests: *mut u64,
        );
        pub fn oracle_sort_kt(mode: i32, keys: *mut i64, tags: *mut i64, n: usize);
        pub fn oracle_pdqsort_highsint(v: *mut HighsInt, n: usize);
        pub fn oracle_pdqsort_double_greater(v: *mut f64, n: usize);
        pub fn oracle_pdqsort_double_less(v: *mut f64, n: usize);
        pub fn oracle_std_partition_kt(keys: *mut i64, tags: *mut i64, n: usize, pivot: i64) -> usize;

        pub fn oracle_maxheapsort_int(v: *mut HighsInt, n: HighsInt);
        pub fn oracle_maxheapsort_int_ix(v: *mut HighsInt, ix: *mut HighsInt, n: HighsInt);
        pub fn oracle_maxheapsort_double_ix(v: *mut f64, ix: *mut HighsInt, n: HighsInt);
        pub fn oracle_decreasing_heap(
            vals: *const f64,
            ixs: *const HighsInt,
            num: HighsInt,
            mx_n: HighsInt,
            heap_v: *mut f64,
            heap_ix: *mut HighsInt,
            sort: i32,
        ) -> HighsInt;
        pub fn oracle_sort_decreasing_heap_raw(n: HighsInt, heap_v: *mut f64, heap_ix: *mut HighsInt, len: HighsInt);
        pub fn oracle_increasing_set_ok_int(s: *const HighsInt, n: HighsInt, lo: HighsInt, up: HighsInt, strict: i32) -> i32;
        pub fn oracle_increasing_set_ok_double(s: *const f64, n: HighsInt, lo: f64, up: f64, strict: i32) -> i32;
        pub fn oracle_sort_set_data(n: HighsInt, set: *mut HighsInt, d0: *const f64, d1: *const f64, s0: *mut f64, s1: *mut f64);

        pub fn oracle_hset_run(ops: *const i32, a: *const HighsInt, b: *const HighsInt, n: usize, results: *mut u64, digests: *mut u64);
        pub fn oracle_datastack_run(
            ops: *const i32,
            args: *const i64,
            vecdata: *const HighsInt,
            vecoff: *const i64,
            n: usize,
            results: *mut u64,
            sizes: *mut u64,
        );
        pub fn oracle_svs_run(
            ops: *const i32,
            a: *const HighsInt,
            d: *const f64,
            d2: *const f64,
            n: usize,
            results: *mut u64,
            digests: *mut u64,
        );
        pub fn oracle_splay_run(keys: *const HighsInt, num_nodes: HighsInt, ops: *const i32, a: *const HighsInt, n: usize, digests: *mut u64);
        pub fn oracle_slice(
            kind: i32,
            index: *const HighsInt,
            value: *const f64,
            aux1: *const HighsInt,
            aux2: *const HighsInt,
            arg: HighsInt,
            out_pos: *mut i64,
            out_idx: *mut i64,
            out_val: *mut f64,
        ) -> usize;
        pub fn oracle_stringutil(
            op: i32,
            s: *const c_char,
            n: usize,
            chars: *const c_char,
            nc: usize,
            start: usize,
            out: *mut c_char,
        ) -> usize;
        pub fn oracle_timer_run(
            ops: *const i32,
            ia: *const i64,
            da: *const f64,
            strs: *const *const c_char,
            lists: *const HighsInt,
            listoff: *const i64,
            n: usize,
            digests: *mut u64,
            text: *mut c_char,
            textcap: usize,
            textlen: *mut usize,
        );
        pub fn oracle_rbtree_run(
            cached: i32,
            keys: *const f64,
            ties: *const HighsInt,
            num_nodes: HighsInt,
            ops: *const i32,
            a: *const HighsInt,
            n: usize,
            results: *mut u64,
            digests: *mut u64,
        );
        pub fn oracle_disjoint_run(minimal: i32, ops: *const i32, a: *const HighsInt, b: *const HighsInt, n: usize, results: *mut u64, digests: *mut u64);
        #[allow(clippy::too_many_arguments)]
        pub fn oracle_lsb_run(
            num_sums: HighsInt,
            num_vars: HighsInt,
            lb: *const f64,
            ub: *const f64,
            ilb: *const f64,
            iub: *const f64,
            ilbs: *const HighsInt,
            iubs: *const HighsInt,
            iops: *const i32,
            dops: *const f64,
            n: usize,
            results: *mut u64,
            digests: *mut u64,
        );
    }
}

/// Serialises tests that redirect the process's standard output.
pub static STDOUT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub mod ffi3 {
    use std::os::raw::c_char;
    extern "C" {
        pub fn oracle_options_dump(path: *const c_char) -> i32;
    }
}

pub mod ffi3b {
    use std::os::raw::{c_char, c_void};
    extern "C" {
        pub fn oracle_opts_new() -> *mut c_void;
        pub fn oracle_opts_free(h: *mut c_void);
        pub fn oracle_opts_set(h: *mut c_void, name: *const c_char, value: *const c_char) -> i32;
        pub fn oracle_opts_set_typed(h: *mut c_void, name: *const c_char, kind: i32, i: i64, d: f64) -> i32;
        pub fn oracle_opts_get(h: *mut c_void, index: usize, out: *mut c_char, cap: usize) -> usize;
        pub fn oracle_opts_pass(from: *mut c_void, to: *mut c_void) -> i32;
        pub fn oracle_opts_reset(h: *mut c_void);
        pub fn oracle_opts_check(h: *mut c_void) -> i32;
        pub fn oracle_opts_write(h: *mut c_void, path: *const c_char, deviations: i32, file_type: i32) -> i32;
        pub fn oracle_log_take(out: *mut c_char, cap: usize) -> usize;
        pub fn oracle_double_to_string(v: f64, tol: f64, out: *mut c_char) -> usize;
        pub fn oracle_gap_to_string(gap: f64, out: *mut c_char) -> usize;
        pub fn oracle_io_strings(op: i32, i: i64, d: f64, s: *const c_char, out: *mut c_char, cap: usize) -> usize;
        pub fn oracle_log_call(h: *mut c_void, dev: i32, type_: i32, fmt: i32, i: i64, d: f64, s: *const c_char);
    }
}

/// Phase 4 (MPS reading) and the Phase 3 sparse-matrix format layer, in the
/// reference library.
pub mod ffi4 {
    use std::os::raw::{c_char, c_void};
    extern "C" {
        pub fn oracle_free(p: *mut c_void);
        pub fn oracle_mps_read(
            path: *const c_char,
            mode: i32,
            log_dev_level: i32,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
        ) -> i32;
        pub fn oracle_mps_write(
            in_path: *const c_char,
            out_path: *const c_char,
            free_format: i32,
            log_dev_level: i32,
            log: *mut *mut c_char,
            log_len: *mut usize,
        ) -> i32;
        pub fn oracle_file_read(
            path: *const c_char,
            mode: i32,
            log_dev_level: i32,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
        ) -> i32;
        pub fn oracle_file_write(
            in_path: *const c_char,
            out_path: *const c_char,
            log_dev_level: i32,
            log: *mut *mut c_char,
            log_len: *mut usize,
        ) -> i32;
        pub fn oracle_matrix_pic(
            in_path: *const c_char,
            prefix: *const c_char,
            which: i32,
            log: *mut *mut c_char,
            log_len: *mut usize,
        ) -> i32;
        pub fn oracle_extract_model_name(name: *const c_char, out: *mut c_char, cap: usize) -> usize;
        pub fn oracle_std_sort_pairs(n: i64, keys: *const i64, tags: *mut i64);
        pub fn oracle_std_nth_element_pairs(n: i64, nth: i64, keys: *const i64, tags: *mut i64);
        pub fn oracle_matrix_op(
            op: i32,
            format: i32,
            num_col: i64,
            num_row: i64,
            start: *const i64,
            start_len: i64,
            index: *const i64,
            value: *const f64,
            nnz: i64,
            name: *const c_char,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
        ) -> i32;
    }

    /// Copies a malloc'd buffer from the shim and frees it.
    pub fn take(p: *mut c_char, len: usize) -> Vec<u8> {
        let v = unsafe { std::slice::from_raw_parts(p as *const u8, len).to_vec() };
        unsafe { oracle_free(p as *mut c_void) };
        v
    }
}

/// zlib builds only: a compressor for making test inputs.
#[cfg(feature = "zlib")]
pub mod ffi_zlib {
    use std::os::raw::c_char;
    extern "C" {
        pub fn oracle_zcompress(input: *const c_char, output: *const c_char, format: i32, level: i32) -> i32;
    }
}

pub mod ffi5 {
    use std::os::raw::c_char;
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn oracle5_run(
            prog: i32,
            ia: *const i64,
            ni: i64,
            da: *const f64,
            nd: i64,
            sa: *const c_char,
            ns: i64,
            log_dev_level: i32,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
            out: *mut *mut c_char,
            out_len: *mut usize,
        );
    }

    /// Streams of a Phase 5 program: integers, doubles and bytes.
    #[derive(Clone, Debug, Default)]
    pub struct Prog {
        pub ia: Vec<i64>,
        pub da: Vec<f64>,
        pub sa: Vec<u8>,
    }

    impl Prog {
        pub fn i(&mut self, v: i64) -> &mut Self {
            self.ia.push(v);
            self
        }
        pub fn d(&mut self, v: f64) -> &mut Self {
            self.da.push(v);
            self
        }
        pub fn s(&mut self, v: &[u8]) -> &mut Self {
            self.ia.push(v.len() as i64);
            self.sa.extend_from_slice(v);
            self
        }
        pub fn vi<T: Copy + Into<i64>>(&mut self, v: &[T]) -> &mut Self {
            self.ia.push(v.len() as i64);
            for &x in v {
                self.ia.push(x.into());
            }
            self
        }
        pub fn vd(&mut self, v: &[f64]) -> &mut Self {
            self.ia.push(v.len() as i64);
            self.da.extend_from_slice(v);
            self
        }
    }

    /// Reads a program back, in the order it was written.
    pub struct Reader<'a> {
        p: &'a Prog,
        pi: usize,
        pd: usize,
        ps: usize,
    }

    impl<'a> Reader<'a> {
        pub fn new(p: &'a Prog) -> Self {
            Reader { p, pi: 0, pd: 0, ps: 0 }
        }
        pub fn more(&self) -> bool {
            self.pi < self.p.ia.len()
        }
        pub fn i(&mut self) -> i64 {
            self.pi += 1;
            self.p.ia[self.pi - 1]
        }
        pub fn d(&mut self) -> f64 {
            self.pd += 1;
            self.p.da[self.pd - 1]
        }
        pub fn s(&mut self) -> Vec<u8> {
            let n = self.i() as usize;
            self.ps += n;
            self.p.sa[self.ps - n..self.ps].to_vec()
        }
        pub fn vi<T: TryFrom<i64>>(&mut self) -> Vec<T>
        where
            <T as TryFrom<i64>>::Error: std::fmt::Debug,
        {
            let n = self.i();
            (0..n).map(|_| T::try_from(self.i()).unwrap()).collect()
        }
        pub fn vd(&mut self) -> Vec<f64> {
            let n = self.i();
            (0..n).map(|_| self.d()).collect()
        }
    }

    extern "C" {
        pub fn oracle5_records(kind: i32, out: *mut *mut c_char, out_len: *mut usize);
    }

    /// The record tables (kind 0 info, 1 run data) or the callback struct
    /// layout (kind 2) of the reference.
    pub fn records(kind: i32) -> String {
        let mut o = std::ptr::null_mut();
        let mut ol = 0usize;
        unsafe {
            oracle5_records(kind, &mut o, &mut ol);
            String::from_utf8(crate::ffi4::take(o, ol)).unwrap()
        }
    }

    /// Runs a program in the reference library: (dump, log, stdout).
    pub fn run(prog: i32, p: &Prog, log_dev_level: i32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut d = std::ptr::null_mut();
        let mut dl = 0usize;
        let mut l = std::ptr::null_mut();
        let mut ll = 0usize;
        let mut o = std::ptr::null_mut();
        let mut ol = 0usize;
        unsafe {
            oracle5_run(
                prog,
                p.ia.as_ptr(),
                p.ia.len() as i64,
                p.da.as_ptr(),
                p.da.len() as i64,
                p.sa.as_ptr() as *const c_char,
                p.sa.len() as i64,
                log_dev_level,
                &mut d,
                &mut dl,
                &mut l,
                &mut ll,
                &mut o,
                &mut ol,
            );
            (crate::ffi4::take(d, dl), crate::ffi4::take(l, ll), crate::ffi4::take(o, ol))
        }
    }
}

pub mod ffi6 {
    use crate::ffi5::Prog;
    use std::os::raw::c_char;
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn oracle6_run(
            prog: i32,
            ia: *const i64,
            ni: i64,
            da: *const f64,
            nd: i64,
            sa: *const c_char,
            ns: i64,
            log_dev_level: i32,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
            out: *mut *mut c_char,
            out_len: *mut usize,
        );
    }

    /// Runs a Phase 6 program in the reference library: (dump, log, stdout).
    pub fn run(prog: i32, p: &Prog, log_dev_level: i32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut d = std::ptr::null_mut();
        let mut dl = 0usize;
        let mut l = std::ptr::null_mut();
        let mut ll = 0usize;
        let mut o = std::ptr::null_mut();
        let mut ol = 0usize;
        unsafe {
            oracle6_run(
                prog,
                p.ia.as_ptr(),
                p.ia.len() as i64,
                p.da.as_ptr(),
                p.da.len() as i64,
                p.sa.as_ptr() as *const c_char,
                p.sa.len() as i64,
                log_dev_level,
                &mut d,
                &mut dl,
                &mut l,
                &mut ll,
                &mut o,
                &mut ol,
            );
            (crate::ffi4::take(d, dl), crate::ffi4::take(l, ll), crate::ffi4::take(o, ol))
        }
    }
}

pub mod ffi7 {
    use crate::ffi5::Prog;
    use std::os::raw::c_char;
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn oracle7_run(
            prog: i32,
            ia: *const i64,
            ni: i64,
            da: *const f64,
            nd: i64,
            sa: *const c_char,
            ns: i64,
            log_dev_level: i32,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
            out: *mut *mut c_char,
            out_len: *mut usize,
        );
    }

    /// Runs a Phase 7 program in the reference library: (dump, log, stdout).
    pub fn run(prog: i32, p: &Prog, log_dev_level: i32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut d = std::ptr::null_mut();
        let mut dl = 0usize;
        let mut l = std::ptr::null_mut();
        let mut ll = 0usize;
        let mut o = std::ptr::null_mut();
        let mut ol = 0usize;
        unsafe {
            oracle7_run(
                prog,
                p.ia.as_ptr(),
                p.ia.len() as i64,
                p.da.as_ptr(),
                p.da.len() as i64,
                p.sa.as_ptr() as *const c_char,
                p.sa.len() as i64,
                log_dev_level,
                &mut d,
                &mut dl,
                &mut l,
                &mut ll,
                &mut o,
                &mut ol,
            );
            (crate::ffi4::take(d, dl), crate::ffi4::take(l, ll), crate::ffi4::take(o, ol))
        }
    }
}

/// Stage 7f (`shim/phase7f.cpp`): the LP solver object, program 5.
pub mod ffi7f {
    use crate::ffi5::Prog;
    use std::os::raw::c_char;
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn oracle7f_run(
            prog: i32,
            ia: *const i64,
            ni: i64,
            da: *const f64,
            nd: i64,
            sa: *const c_char,
            ns: i64,
            log_dev_level: i32,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
            out: *mut *mut c_char,
            out_len: *mut usize,
        );
    }

    /// Runs program `prog` (5) of stage 7f in the reference library:
    /// (dump, log, stdout).
    pub fn run(prog: i32, p: &Prog, log_dev_level: i32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut d = std::ptr::null_mut();
        let mut dl = 0usize;
        let mut l = std::ptr::null_mut();
        let mut ll = 0usize;
        let mut o = std::ptr::null_mut();
        let mut ol = 0usize;
        unsafe {
            oracle7f_run(
                prog,
                p.ia.as_ptr(),
                p.ia.len() as i64,
                p.da.as_ptr(),
                p.da.len() as i64,
                p.sa.as_ptr() as *const c_char,
                p.sa.len() as i64,
                log_dev_level,
                &mut d,
                &mut dl,
                &mut l,
                &mut ll,
                &mut o,
                &mut ol,
            );
            (crate::ffi4::take(d, dl), crate::ffi4::take(l, ll), crate::ffi4::take(o, ol))
        }
    }
}

/// Stage 8a (`shim/phase8.cpp`): the solver selection, the extras API and
/// `highs::parallel` with one thread.
pub mod ffi8 {
    use crate::ffi5::Prog;
    use std::os::raw::c_char;
    extern "C" {
        pub fn oracle8_run(prog: i32, ia: *const i64, ni: i64, da: *const f64, nd: i64, dump: *mut *mut c_char, dump_len: *mut usize);
    }

    /// Runs program `prog` of `shim/phase8.cpp` in the reference library:
    /// its dump.
    pub fn run(prog: i32, p: &Prog) -> Vec<u8> {
        let mut d = std::ptr::null_mut();
        let mut dl = 0usize;
        unsafe {
            oracle8_run(prog, p.ia.as_ptr(), p.ia.len() as i64, p.da.as_ptr(), p.da.len() as i64, &mut d, &mut dl);
            crate::ffi4::take(d, dl)
        }
    }
}

/// Stage 8b (`shim/phase8.cpp`, `oracle8b_run`): program 8, operations on a
/// `Highs` object.
pub mod ffi8b {
    use crate::ffi5::Prog;
    use std::os::raw::c_char;
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn oracle8b_run(
            ia: *const i64,
            ni: i64,
            da: *const f64,
            nd: i64,
            sa: *const c_char,
            ns: i64,
            dir: *const c_char,
            dump: *mut *mut c_char,
            dump_len: *mut usize,
            log: *mut *mut c_char,
            log_len: *mut usize,
            out: *mut *mut c_char,
            out_len: *mut usize,
        );
    }

    /// Runs a program 8 in the reference library with its files in `dir`:
    /// (dump, log callback text, standard output).
    pub fn run(p: &Prog, dir: &str) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let dir_c = std::ffi::CString::new(dir).expect("directory name");
        let mut d = std::ptr::null_mut();
        let mut dl = 0usize;
        let mut l = std::ptr::null_mut();
        let mut ll = 0usize;
        let mut o = std::ptr::null_mut();
        let mut ol = 0usize;
        unsafe {
            oracle8b_run(
                p.ia.as_ptr(),
                p.ia.len() as i64,
                p.da.as_ptr(),
                p.da.len() as i64,
                p.sa.as_ptr() as *const c_char,
                p.sa.len() as i64,
                dir_c.as_ptr(),
                &mut d,
                &mut dl,
                &mut l,
                &mut ll,
                &mut o,
                &mut ol,
            );
            (crate::ffi4::take(d, dl), crate::ffi4::take(l, ll), crate::ffi4::take(o, ol))
        }
    }
}
