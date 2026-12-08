//! Phase 1 equivalence gate: the Rust port of the scalar kernels against the
//! original C++ (compiled from the pinned upstream sources).
//!
//! Every comparison is exact: integers by value, doubles by bit pattern (so
//! the sign of zero counts), with all NaNs treated as equal (see `same`). A failure message carries the test
//! seed and the inputs so the case can be replayed.
//!
//! Case counts scale with HIGHS_ORACLE_SCALE (default 1).

use highs_oracle::{ffi, same, Gen, Tally, COMMIT, VARIANT};
use highs_rust::cxx::{self, cast, math};
use highs_rust::util::highs_cdouble::{self as hcd, HighsCDouble};
use highs_rust::util::highs_hash::{CxxPair, CxxTuple3, HighsHashHelpers as H, HighsVectorEqual};
use highs_rust::util::highs_int::{HighsInt, HighsUInt};
use highs_rust::util::highs_integers::HighsIntegers;
use highs_rust::util::highs_random::HighsRandom;

fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

fn n(base: u64) -> u64 {
    base * scale()
}

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------

#[test]
fn oracle_is_the_pinned_original_with_matching_int_width() {
    let lock = include_str!("../../../upstream.lock");
    assert!(lock.contains(COMMIT), "oracle commit {COMMIT} not in upstream.lock");
    let bytes = unsafe { ffi::oracle_highsint_bytes() } as usize;
    assert_eq!(bytes, std::mem::size_of::<HighsInt>(), "HighsInt width differs from oracle");
    assert_eq!(VARIANT.starts_with("int64"), bytes == 8);
    eprintln!("oracle: HiGHS {COMMIT} ({VARIANT}), HighsInt = {bytes} bytes");
}

// ---------------------------------------------------------------------------
// C/C++ runtime semantics
// ---------------------------------------------------------------------------

#[test]
fn cxx_frexp_ldexp_match_glibc() {
    let mut g = Gen::new(11);
    let mut t = Tally::default();
    for _ in 0..n(1_000_000) {
        let x = g.f64_mix();
        let mut e = 0i32;
        let m = unsafe { ffi::oracle_frexp(x, &mut e) };
        let (rm, re) = math::frexp(x);
        assert!(same(m, rm) && e == re, "frexp({x:e}) C++=({m:e},{e}) Rust=({rm:e},{re})");
        let k = match g.below(4) {
            0 => g.range_i64(-60, 60),
            1 => g.range_i64(-1100, 1100),
            2 => g.range_i64(-2200, 2200),
            _ => g.range_i64(i32::MIN as i64, i32::MAX as i64),
        } as i32;
        let c = unsafe { ffi::oracle_ldexp(x, k) };
        let r = math::ldexp(x, k);
        assert!(same(c, r), "ldexp({x:e}, {k}) C++={c:e} Rust={r:e}");
        t.cases += 2;
    }
    t.report("frexp/ldexp");
}

#[test]
fn cxx_float_to_int_conversions_match_x86_64() {
    let mut g = Gen::new(12);
    let mut t = Tally::default();
    for _ in 0..n(1_000_000) {
        let x = g.f64_mix();
        unsafe {
            assert_eq!(ffi::oracle_cvt_i64(x), cast::f64_to_i64(x), "(int64_t){x:e}");
            assert_eq!(ffi::oracle_cvt_i32(x), cast::f64_to_i32(x), "(int32_t){x:e}");
            assert_eq!(ffi::oracle_cvt_i16(x), cast::f64_to_i16(x), "(int16_t){x:e}");
            assert_eq!(ffi::oracle_cvt_u64(x), cast::f64_to_u64(x), "(uint64_t){x:e}");
        }
        t.cases += 4;
    }
    t.report("float->int casts");
}

#[test]
fn cxx_fmod_min_max_match() {
    let mut g = Gen::new(13);
    let mut t = Tally::default();
    for _ in 0..n(1_000_000) {
        let (a, b) = (g.f64_mix(), g.f64_mix());
        unsafe {
            assert!(same(ffi::oracle_fmod(a, b), a % b), "fmod({a:e},{b:e})");
            assert!(same(ffi::oracle_std_min(a, b), cxx::min(a, b)), "std::min({a:e},{b:e})");
            assert!(same(ffi::oracle_std_max(a, b), cxx::max(a, b)), "std::max({a:e},{b:e})");
        }
        t.cases += 3;
    }
    t.report("fmod/std::min/std::max");
}

// ---------------------------------------------------------------------------
// HighsCDouble
// ---------------------------------------------------------------------------

// 0..=30 operations; 31..=34 are x += x, x -= x, x *= x, x /= x, which C++
// evaluates with reference aliasing and Rust with a copy (hazard H9)
const CD_OPS: i32 = 35;

fn cd(p: (f64, f64)) -> HighsCDouble {
    HighsCDouble::from_raw_parts(p.0, p.1)
}

/// The Rust counterpart of `cd_apply` in shim/phase1.cpp.
fn cd_apply(op: i32, a: HighsCDouble, b: HighsCDouble, d: f64, e: i32) -> HighsCDouble {
    let mut r = a;
    match op {
        0 => a + d,
        1 => a + b,
        2 => d + a,
        3 => a - d,
        4 => a - b,
        5 => d - a,
        6 => a * d,
        7 => a * b,
        8 => d * a,
        9 => a / d,
        10 => a / b,
        11 => d / a,
        12 => -a,
        13 => {
            r += d;
            r
        }
        14 => {
            r += b;
            r
        }
        15 => {
            r -= d;
            r
        }
        16 => {
            r -= b;
            r
        }
        17 => {
            r *= d;
            r
        }
        18 => {
            r *= b;
            r
        }
        19 => {
            r /= d;
            r
        }
        20 => {
            r /= b;
            r
        }
        21 => {
            r.renormalize();
            r
        }
        22 => a.abs(),
        23 => a.sqrt(),
        24 => a.floor(),
        25 => a.ceil(),
        26 => a.round(),
        27 => a.ldexp(e),
        28 => hcd::min(a, b),
        29 => hcd::max(a, b),
        30 => HighsCDouble::new(d),
        31 => {
            let c = r;
            r += c;
            r
        }
        32 => {
            let c = r;
            r -= c;
            r
        }
        33 => {
            let c = r;
            r *= c;
            r
        }
        34 => {
            let c = r;
            r /= c;
            r
        }
        _ => unreachable!(),
    }
}

fn cd_cmp(a: HighsCDouble, b: HighsCDouble, d: f64) -> u32 {
    let v = [
        a > b, a > d, d > a, a < b, a < d, d < a, a >= b, a >= d, d >= a, a <= b, a <= d, d <= a,
        a == b, a == d, d == a, a != b, a != d, d != a,
    ];
    v.iter().enumerate().fold(0u32, |m, (i, &x)| m | ((x as u32) << i))
}

fn cd_same(x: HighsCDouble, out: &[f64; 2]) -> bool {
    let (hi, lo) = x.raw_parts();
    same(hi, out[0]) && same(lo, out[1])
}

#[test]
fn cdouble_every_operation_matches() {
    let mut g = Gen::new(21);
    let mut t = Tally::default();
    for op in 0..CD_OPS {
        for _ in 0..n(60_000) {
            let a = g.cdouble_parts();
            let b = g.cdouble_parts();
            let d = g.f64_mix();
            let e = g.range_i64(-1100, 1100) as i32;
            let mut out = [0.0f64; 2];
            let ap = [a.0, a.1];
            let bp = [b.0, b.1];
            unsafe { ffi::oracle_cdouble_op(op, ap.as_ptr(), bp.as_ptr(), d, e, out.as_mut_ptr()) };
            let r = cd_apply(op, cd(a), cd(b), d, e);
            assert!(
                cd_same(r, &out),
                "op {op}: a={a:?} b={b:?} d={d:e} e={e}: C++={out:?} Rust={:?}",
                r.raw_parts()
            );
            t.cases += 1;
        }
    }
    for _ in 0..n(500_000) {
        let a = g.cdouble_parts();
        let b = g.cdouble_parts();
        let d = g.f64_mix();
        let (ap, bp) = ([a.0, a.1], [b.0, b.1]);
        let m = unsafe { ffi::oracle_cdouble_cmp(ap.as_ptr(), bp.as_ptr(), d) };
        assert_eq!(m, cd_cmp(cd(a), cd(b), d), "cmp a={a:?} b={b:?} d={d:e}");
        let c = unsafe { ffi::oracle_cdouble_to_double(ap.as_ptr()) };
        assert!(same(c, cd(a).to_f64()), "double(a) a={a:?}");
        t.cases += 2;
    }
    t.report("HighsCDouble operations");
}

#[test]
fn cdouble_operation_programs_match() {
    // Random programs over registers: unnormalised intermediate states carry
    // from one operation to the next, as in HiGHS's accumulations.
    let mut g = Gen::new(22);
    let mut t = Tally::default();
    const NREGS: usize = 6;
    for prog in 0..n(3_000) {
        let len = 50 + g.below(300) as usize;
        let consts: Vec<f64> = (0..16).map(|_| if g.coin(70) { g.f64_wide() } else { g.f64_special() }).collect();
        let mut code = Vec::with_capacity(4 * len);
        for _ in 0..len {
            // mostly arithmetic, as in accumulation loops
            let op = if g.coin(8) { 100 } else if g.coin(80) { g.below(21) as i32 } else { g.below(CD_OPS as u64) as i32 };
            let s2 = if op == 27 { g.range_i64(-70, 70) as i32 } else { g.below(64) as i32 };
            code.extend_from_slice(&[op, g.below(NREGS as u64) as i32, g.below(NREGS as u64) as i32, s2]);
        }
        let mut regs = vec![0.0f64; 2 * NREGS];
        for r in 0..NREGS {
            let p = g.cdouble_parts();
            regs[2 * r] = p.0;
            regs[2 * r + 1] = if g.coin(50) { 0.0 } else { p.1 };
        }
        // Rust interpreter
        let mut rr: Vec<HighsCDouble> = (0..NREGS).map(|i| HighsCDouble::from_raw_parts(regs[2 * i], regs[2 * i + 1])).collect();
        let mut trace = vec![0.0f64; 2 * len];
        unsafe {
            ffi::oracle_cdouble_program(code.as_ptr(), len, consts.as_ptr(), consts.len(), regs.as_mut_ptr(), NREGS, trace.as_mut_ptr())
        };
        for i in 0..len {
            let (op, dst, s1, s2) = (code[4 * i], code[4 * i + 1] as usize, code[4 * i + 2] as usize, code[4 * i + 3]);
            let d = consts[(s2.unsigned_abs() as usize) % consts.len()];
            let b = rr[(s2.unsigned_abs() as usize) % NREGS];
            if op == 100 {
                let m = cd_cmp(rr[s1], b, d);
                assert_eq!(trace[2 * i], m as f64, "program {prog} step {i}: comparison mask");
                continue;
            }
            rr[dst] = cd_apply(op, rr[s1], b, d, s2);
            let (hi, lo) = rr[dst].raw_parts();
            assert!(
                same(hi, trace[2 * i]) && same(lo, trace[2 * i + 1]),
                "program {prog} step {i} op {op}: C++=({:e},{:e}) Rust=({hi:e},{lo:e})",
                trace[2 * i],
                trace[2 * i + 1]
            );
            t.cases += 1;
        }
    }
    t.report("HighsCDouble programs (steps)");
}

// ---------------------------------------------------------------------------
// HighsHashHelpers
// ---------------------------------------------------------------------------

#[test]
fn hash_arithmetic_matches() {
    let mut g = Gen::new(31);
    let mut t = Tally::default();
    for _ in 0..n(500_000) {
        let (x, y) = (g.u64(), g.u64());
        let x32 = g.u32();
        unsafe {
            if x != 0 {
                assert_eq!(ffi::oracle_log2i_u64(x), H::log2i_u64(x));
            }
            if x32 != 0 {
                assert_eq!(ffi::oracle_log2i_u32(x32), H::log2i_u32(x32));
            }
            assert_eq!(ffi::oracle_popcnt(x), H::popcnt(x));
            assert_eq!(ffi::oracle_multiply_modM61(x, y), H::multiply_mod_m61(x, y), "mulmod61 {x} {y}");
            // M61 inputs are normally reduced; also test the full range
            let (xr, yr) = (x & H::M61, y & H::M61);
            assert_eq!(ffi::oracle_multiply_modM61(xr, yr), H::multiply_mod_m61(xr, yr));
            let emax = if g.coin(50) { 200 } else { u64::MAX - 1 };
            let e = 1 + g.below(emax);
            assert_eq!(ffi::oracle_modexp_M61(xr, e), H::modexp_m61(xr, e), "modexp61 {xr} {e}");
            let (a32, b32) = (g.u32() & 0x7fff_ffff, g.u32());
            assert_eq!(ffi::oracle_multiply_modM31(a32, b32), H::multiply_mod_m31(a32, b32));
            assert_eq!(ffi::oracle_modexp_M31(a32, e), H::modexp_m31(a32, e));
            let k = g.below(32) as usize;
            let (p, q) = (g.u32(), g.u32());
            assert_eq!(ffi::oracle_pair_hash(k as i32, p, q), H::pair_hash_k(k, p, q), "pair_hash<{k}>");
        }
        t.cases += 9;
    }
    t.report("log2i/popcnt/mod M61/mod M31/pair_hash");
}

fn rand_index(g: &mut Gen) -> HighsInt {
    match g.below(4) {
        0 => g.below(64) as HighsInt,
        1 => g.below(100_000) as HighsInt,
        2 => g.u32() as HighsInt & HighsInt::MAX,
        _ => -(g.below(1000) as HighsInt) - 1, // negative indices are defined too
    }
}

#[test]
fn sparse_combine_sequences_match() {
    let mut g = Gen::new(32);
    let mut t = Tally::default();
    for _ in 0..n(20_000) {
        let (mut hc, mut hr) = (0u64, 0u64);
        let (mut hc32, mut hr32) = (0u32, 0u32);
        if g.coin(30) {
            hc = g.u64() % H::M61;
            hr = hc;
            hc32 = g.u32() % (H::M31 as u32);
            hr32 = hc32;
        }
        for _ in 0..(1 + g.below(40)) {
            let i = rand_index(&mut g);
            let v = if g.coin(50) { g.u64() } else { (g.f64_mix()).to_bits() };
            unsafe {
                match g.below(6) {
                    0 => {
                        ffi::oracle_sparse_combine(&mut hc, i, v);
                        H::sparse_combine(&mut hr, i, v);
                    }
                    1 => {
                        ffi::oracle_sparse_inverse_combine(&mut hc, i, v);
                        H::sparse_inverse_combine(&mut hr, i, v);
                    }
                    2 => {
                        ffi::oracle_sparse_combine_index(&mut hc, i);
                        H::sparse_combine_index(&mut hr, i);
                    }
                    3 => {
                        ffi::oracle_sparse_inverse_combine_index(&mut hc, i);
                        H::sparse_inverse_combine_index(&mut hr, i);
                    }
                    4 => {
                        ffi::oracle_sparse_combine32(&mut hc32, i, v);
                        H::sparse_combine32(&mut hr32, i, v);
                    }
                    _ => {
                        ffi::oracle_sparse_inverse_combine32(&mut hc32, i, v);
                        H::sparse_inverse_combine32(&mut hr32, i, v);
                    }
                }
            }
            assert_eq!(hc, hr, "sparse_combine 64 index {i} value {v:#x}");
            assert_eq!(hc32, hr32, "sparse_combine32 index {i} value {v:#x}");
            t.cases += 1;
        }
    }
    t.report("sparse_combine family (steps)");
}

#[test]
fn vector_hash_matches_for_all_lengths() {
    let mut g = Gen::new(33);
    let mut t = Tally::default();
    // every byte length up to 4 chunks, including 249..256-byte chunks
    for len in 0..1100usize {
        for _ in 0..n(8) {
            let data: Vec<u8> = (0..len).map(|_| g.u64() as u8).collect();
            let c = unsafe { ffi::oracle_vector_hash_u8(data.as_ptr(), data.len()) };
            assert_eq!(c, H::vector_hash_bytes(&data), "vector_hash<uint8_t> len {len}");
            assert_eq!(c, H::vector_hash(&data), "vector_hash<u8> generic len {len}");
            t.cases += 1;
        }
    }
    for _ in 0..n(20_000) {
        let len = g.below(300) as usize;
        let ints: Vec<HighsInt> = (0..len).map(|_| rand_index(&mut g)).collect();
        let dbl: Vec<f64> = (0..len).map(|_| g.f64_mix()).collect();
        unsafe {
            assert_eq!(ffi::oracle_vector_hash_highsint(ints.as_ptr(), len), H::vector_hash(&ints));
            assert_eq!(ffi::oracle_hash_vector_highsint(ints.as_ptr(), len), H::hash_vec(&ints));
            assert_eq!(ffi::oracle_vector_hash_double(dbl.as_ptr(), len), H::vector_hash(&dbl));
            // equal() is memcmp; HighsVectorEqual is element-wise ==
            let mut other = dbl.clone();
            if !other.is_empty() && g.coin(50) {
                let j = g.below(other.len() as u64) as usize;
                other[j] = if g.coin(50) { -other[j] } else { g.f64_mix() };
            }
            assert_eq!(
                ffi::oracle_equal_vector_double(dbl.as_ptr(), len, other.as_ptr(), other.len()) != 0,
                H::equal_vec(&dbl, &other)
            );
            assert_eq!(
                ffi::oracle_vector_equal_double(dbl.as_ptr(), len, other.as_ptr(), other.len()) != 0,
                HighsVectorEqual::call(&dbl, &other)
            );
        }
        t.cases += 5;
    }
    t.report("vector_hash / equal");
}

#[test]
fn object_hash_matches_for_every_size_class() {
    let mut g = Gen::new(34);
    let mut t = Tally::default();
    for size in 1..=96usize {
        for _ in 0..n(3_000) {
            let data: Vec<u8> = (0..size).map(|_| g.u64() as u8).collect();
            let c = unsafe { ffi::oracle_hash_bytes(data.as_ptr(), size) };
            assert_eq!(c, H::hash_bytes(&data), "hash(Bytes<{size}>)");
            t.cases += 1;
        }
    }
    for _ in 0..n(200_000) {
        let (a, b, c) = (rand_index(&mut g), rand_index(&mut g), rand_index(&mut g));
        let (u, v) = (g.u32(), g.u32());
        let w = g.u64();
        let x = g.f64_mix();
        unsafe {
            assert_eq!(ffi::oracle_hash_highsint(a), H::hash(&a));
            assert_eq!(ffi::oracle_hash_u32(u), H::hash(&u));
            assert_eq!(ffi::oracle_hash_u64(w), H::hash(&w));
            assert_eq!(ffi::oracle_hash_double(x), H::hash(&x));
            assert_eq!(ffi::oracle_hash_pair_highsint(a, b), H::hash(&CxxPair::new(a, b)));
            assert_eq!(ffi::oracle_hash_pair_u32(u, v), H::hash(&CxxPair::new(u, v)));
            assert_eq!(
                ffi::oracle_hash_tuple_iiu(a, b, c as HighsUInt),
                H::hash(&CxxTuple3::new(a, b, c as HighsUInt))
            );
            assert_eq!(ffi::oracle_hash_tuple_iii(a, b, c), H::hash(&CxxTuple3::new(a, b, c)));
        }
        t.cases += 8;
    }
    t.report("hash(T) by size class and typed keys");
}

#[test]
fn libstdcxx_tuple_layout_is_reversed() {
    // Hazard H1: the reference stores std::tuple elements last to first.
    let mut out = [0u8; 64];
    let len = unsafe { ffi::oracle_tuple_iiu_bytes(1, 2, 3, out.as_mut_ptr()) };
    let mut mine = Vec::new();
    use highs_rust::util::highs_hash::HighsHashable;
    CxxTuple3::<HighsInt, HighsInt, HighsUInt>::new(1, 2, 3).write_bytes(&mut mine);
    assert_eq!(&out[..len], &mine[..], "tuple byte image");
    let w = std::mem::size_of::<HighsInt>();
    assert_eq!(out[0], 3, "first bytes hold the last element");
    assert_eq!(out[2 * w], 1, "last bytes hold the first element");
    eprintln!("std::tuple<HighsInt,HighsInt,HighsUInt>(1,2,3) bytes: {:?}", &out[..len]);
}

#[test]
fn double_hash_code_matches() {
    let mut g = Gen::new(35);
    let mut t = Tally::default();
    for _ in 0..n(2_000_000) {
        let x = g.f64_mix();
        let c = unsafe { ffi::oracle_double_hash_code(x) };
        assert_eq!(c, H::double_hash_code(x), "double_hash_code({x:e}) bits {:#x}", x.to_bits());
        t.cases += 1;
    }
    t.report("double_hash_code");
}

// ---------------------------------------------------------------------------
// HighsRandom
// ---------------------------------------------------------------------------

fn random_script(g: &mut Gen, len: usize) -> (Vec<i32>, Vec<i64>) {
    let mut ops = Vec::with_capacity(len);
    let mut args = Vec::with_capacity(2 * len);
    for _ in 0..len {
        let op = g.below(8) as i32;
        let op = if op == 7 && !g.coin(5) { 1 } else { op }; // re-seeding is rare
        let (a0, a1): (i64, i64) = match op {
            1 => {
                let sup = match g.below(5) {
                    0 => g.range_i64(-3, 3),
                    1 => g.range_i64(2, 100),
                    2 => g.range_i64(2, 1 << 16),
                    3 => (g.u32() >> 1) as i64,
                    _ => HighsInt::MAX as i64 - g.below(1 << 20) as i64,
                };
                (sup, 0)
            }
            2 => {
                let lo = g.range_i64(-1_000_000, 1_000_000);
                (lo, lo + g.range_i64(-2, 1 << 20))
            }
            5 => (g.f64_mix().to_bits() as i64, g.f64_mix().to_bits() as i64),
            7 => (g.u64() as i64, 0),
            _ => (0, 0),
        };
        ops.push(op);
        args.push(a0);
        args.push(a1);
    }
    (ops, args)
}

#[test]
fn random_streams_match() {
    let mut g = Gen::new(41);
    let mut t = Tally::default();
    let mut seeds: Vec<u64> = vec![0, 1, 2, 3, 42, 0xffff_ffff, 0x1_0000_0000, u64::MAX];
    seeds.extend((0..n(300)).map(|_| g.u64()));
    for &seed in &seeds {
        let (ops, args) = random_script(&mut g, 20_000);
        let mut out = vec![0u64; ops.len()];
        unsafe { ffi::oracle_random_run(seed, ops.as_ptr(), args.as_ptr(), ops.len(), out.as_mut_ptr()) };
        let mut r = HighsRandom::new(seed as HighsUInt);
        for i in 0..ops.len() {
            let (a0, a1) = (args[2 * i], args[2 * i + 1]);
            let got: u64 = match ops[i] {
                0 => r.integer() as i64 as u64,
                1 => r.integer_sup(a0 as HighsInt) as i64 as u64,
                2 => r.integer_range(a0 as HighsInt, a1 as HighsInt) as i64 as u64,
                3 => r.fraction().to_bits(),
                4 => r.closed_fraction().to_bits(),
                5 => r.real(f64::from_bits(a0 as u64), f64::from_bits(a1 as u64)).to_bits(),
                6 => r.bit() as u64,
                7 => {
                    r.initialise(a0 as u64 as HighsUInt);
                    0
                }
                _ => unreachable!(),
            };
            let ok = if (3..=5).contains(&ops[i]) {
                same(f64::from_bits(got), f64::from_bits(out[i]))
            } else {
                got == out[i]
            };
            assert!(ok, "seed {seed:#x} call {i} op {} args ({a0},{a1}): C++={:#x} Rust={got:#x}", ops[i], out[i]);
            t.cases += 1;
        }
    }
    t.report("HighsRandom calls");
}

#[test]
fn random_shuffle_matches() {
    let mut g = Gen::new(42);
    let mut t = Tally::default();
    for _ in 0..n(5_000) {
        let len = g.below(500) as usize;
        let seed = g.u64();
        let mut c: Vec<HighsInt> = (0..len as HighsInt).collect();
        let mut r: Vec<HighsInt> = c.clone();
        unsafe { ffi::oracle_random_shuffle(seed, c.as_mut_ptr(), len as HighsInt) };
        HighsRandom::new(seed as HighsUInt).shuffle(&mut r);
        assert_eq!(c, r, "shuffle len {len} seed {seed:#x}");
        t.cases += 1;
    }
    t.report("HighsRandom::shuffle");
}

// ---------------------------------------------------------------------------
// HighsIntegers
// ---------------------------------------------------------------------------

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let h = a % b;
        a = b;
        b = h;
    }
    a
}

#[test]
fn integers_scalar_functions_match() {
    let mut g = Gen::new(51);
    let mut t = Tally::default();
    for _ in 0..n(500_000) {
        let a = match g.below(3) {
            0 => g.range_i64(-1000, 1000),
            1 => g.u64() as i64,
            _ => g.range_i64(-(1 << 40), 1 << 40),
        };
        let a = if a == i64::MIN { 0 } else { a };
        let m = match g.below(3) {
            0 => g.range_i64(1, 100),
            1 => g.range_i64(-(1 << 40), 1 << 40),
            _ => g.u64() as i64,
        };
        let m = if m == 0 || m == i64::MIN { 7 } else { m };
        let (x, y) = (g.f64_mix(), g.f64_mix());
        unsafe {
            assert_eq!(ffi::oracle_int_mod_i64(a, m), HighsIntegers::mod_i64(a, m), "mod({a},{m})");
            assert!(same(ffi::oracle_int_mod_f64(x, y), HighsIntegers::mod_f64(x, y)), "mod({x:e},{y:e})");
            assert_eq!(ffi::oracle_nearest_integer(x), HighsIntegers::nearest_integer(x), "nearestInteger({x:e})");
            let eps = [0.0, 1e-9, 1e-6, 0.1, 0.5][g.below(5) as usize];
            assert_eq!(ffi::oracle_is_integral(x, eps) != 0, HighsIntegers::is_integral(x, eps), "isIntegral({x:e},{eps})");
            assert_eq!(ffi::oracle_gcd(a, m), HighsIntegers::gcd(a, m), "gcd({a},{m})");
            // modularInverse needs m >= 1 and gcd(a mod m, m) == 1
            let mm = m.unsigned_abs().max(1) as i64 & ((1 << 40) - 1);
            let mm = mm.max(1);
            if gcd_u128(a.rem_euclid(mm) as u128, mm as u128) == 1 {
                assert_eq!(ffi::oracle_modular_inverse(a, mm), HighsIntegers::modular_inverse(a, mm), "modularInverse({a},{mm})");
                t.cases += 1;
            }
        }
        t.cases += 5;
    }
    t.report("mod/nearestInteger/isIntegral/gcd/modularInverse");
}

#[test]
fn integers_denominator_matches() {
    let mut g = Gen::new(52);
    let mut t = Tally::default();
    for _ in 0..n(300_000) {
        let x = match g.below(4) {
            0 => g.range_i64(-1000, 1000) as f64 / g.range_i64(1, 1000) as f64,
            1 => g.f64_wide().clamp(-1e15, 1e15),
            2 => (g.below(1 << 20) as f64) / 1024.0 + g.below(3) as f64 * 1e-12,
            _ => (g.u64() >> 11) as f64 / (1u64 << 53) as f64,
        };
        let eps = [1e-12, 1e-9, 1e-6, 1e-3][g.below(4) as usize];
        let maxdenom = [1, 2, 10, 100, 1000, 1_000_000][g.below(6) as usize];
        let c = unsafe { ffi::oracle_denominator(x, eps, maxdenom) };
        assert_eq!(c, HighsIntegers::denominator(x, eps, maxdenom), "denominator({x:e},{eps},{maxdenom})");
        t.cases += 1;
    }
    t.report("denominator");
}

#[test]
fn integers_integral_scale_matches() {
    let mut g = Gen::new(53);
    let mut t = Tally::default();
    let qs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 25.0, 75.0, 128.0, 1000.0];
    let mut nonzero = 0u64;
    for _ in 0..n(100_000) {
        let len = 1 + g.below(30) as usize;
        let q = qs[g.below(qs.len() as u64) as usize];
        let shift = 2f64.powi(g.range_i64(-6, 6) as i32);
        let mut vals: Vec<f64> = (0..len)
            .map(|_| {
                let num = g.range_i64(1, 1000) as f64 * if g.coin(50) { -1.0 } else { 1.0 };
                num / q * shift
            })
            .collect();
        match g.below(5) {
            0 => {
                // noisy entry: usually no integral scale exists
                let j = g.below(len as u64) as usize;
                vals[j] += (g.below(1000) as f64 + 1.0) * 1e-7;
            }
            1 => {
                // mixed denominators
                let j = g.below(len as u64) as usize;
                vals[j] = g.range_i64(1, 50) as f64 / qs[g.below(8) as usize];
            }
            2 => {
                // tiny perturbations inside the tolerance
                for v in vals.iter_mut() {
                    *v += (g.below(3) as f64 - 1.0) * 1e-12;
                }
            }
            _ => {}
        }
        let (dd, du) = [(1e-9, 1e-9), (1e-6, 1e-6), (1e-9, 1e-6)][g.below(3) as usize];
        let c = unsafe { ffi::oracle_integral_scale(vals.as_ptr(), len as HighsInt, dd, du) };
        let r = HighsIntegers::integral_scale(&vals, dd, du);
        assert!(same(c, r), "integralScale({vals:?},{dd},{du}) C++={c:e} Rust={r:e}");
        nonzero += (c != 0.0) as u64;
        t.cases += 1;
    }
    eprintln!("integralScale: {nonzero} of {} rows had an integral scale", t.cases);
    assert!(nonzero > t.cases / 4, "too few rows exercise the scaling path");
    t.report("integralScale");
}
