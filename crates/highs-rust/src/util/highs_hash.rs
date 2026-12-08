//! Port of `highs/util/HighsHash.h` (lines 1–800: `HighsHashable`,
//! `HighsHashHelpers`, `HighsHasher`, `HighsVectorHasher`, `HighsVectorEqual`)
//! and `highs/util/HighsHash.cpp`.
//!
//! The hash tables of the same header (`HighsHashTableEntry`,
//! `HighsHashTable`) belong to Phase 2.
//!
//! The original hashes objects by `memcpy` of their bytes. The trait
//! [`HighsHashable`] gives each Rust type the byte image its C++ counterpart
//! has on the reference platform (little endian, libstdc++ layouts). Note
//! hazard H1 in PLAN.md: libstdc++ stores `std::tuple` elements in reverse
//! order, so [`CxxTuple3`] writes its elements last to first.
//!
//! All unsigned arithmetic wraps, as in C++.

use crate::cxx::{cast, math};
use crate::util::highs_int::HighsInt;

/// `HighsHashHelpers`: static hashing helpers.
pub struct HighsHashHelpers;

/// The 64 random constants `HighsHashHelpers::c`.
pub const C: [u64; 64] = [
    0xc8497d2a400d9551, 0x80c8963be3e4c2f3, 0x042d8680e260ae5b,
    0x8a183895eeac1536, 0xa94e9c75f80ad6de, 0x7e92251dec62835e,
    0x07294165cb671455, 0x89b0f6212b0a4292, 0x31900011b96bf554,
    0xa44540f8eee2094f, 0xce7ffd372e4c64fc, 0x51c9d471bfe6a10f,
    0x758c2a674483826f, 0xf91a20abe63f8b02, 0xc2a069024a1fcc6f,
    0xd5bb18b70c5dbd59, 0xd510adac6d1ae289, 0x571d069b23050a79,
    0x60873b8872933e06, 0x780481cc19670350, 0x7a48551760216885,
    0xb5d68b918231e6ca, 0xa7e5571699aa5274, 0x7b6d309b2cfdcf01,
    0x04e77c3d474daeff, 0x4dbf099fd7247031, 0x5d70dca901130beb,
    0x9f8b5f0df4182499, 0x293a74c9686092da, 0xd09bdab6840f52b3,
    0xc05d47f3ab302263, 0x6b79e62b884b65d6, 0xa581106fc980c34d,
    0xf081b7145ea2293e, 0xfb27243dd7c3f5ad, 0x5211bf8860ea667f,
    0x9455e65cb2385e7f, 0x0dfaf6731b449b33, 0x4ec98b3c6f5e68c7,
    0x007bfd4a42ae936b, 0x65c93061f8674518, 0x640816f17127c5d1,
    0x6dd4bab17b7c3a74, 0x34d9268c256fa1ba, 0x0b4d0c6b5b50d7f4,
    0x30aa965bc9fadaff, 0xc0ac1d0c2771404d, 0xc5e64509abb76ef2,
    0xd606b11990624a36, 0x0d3f05d242ce2fb7, 0x469a803cb276fe32,
    0xa4a44d177a3e23f4, 0xb9d9a120dcc1ca03, 0x2e15af8165234a2e,
    0x10609ba2720573d4, 0xaa4191b60368d1d5, 0x333dd2300bc57762,
    0xdf6ec48f79fb402f, 0x5ed20fcef1b734fa, 0x4c94924ec8be21ee,
    0x5abe6ad9d131e631, 0xbe10136a522e602d, 0x53671115c340e779,
    0x9f392fe43e2144da,
];

impl HighsHashHelpers {
    /// Mersenne prime 2^61 - 1.
    pub const M61: u64 = 0x1fff_ffff_ffff_ffff;
    /// Mersenne prime 2^31 - 1.
    pub const M31: u64 = 0x7fff_ffff;

    /// `log2i(uint64_t)`; the reference uses `63 - __builtin_clzll(n)`.
    /// Defined for `n > 0` only, as in the original.
    #[inline(always)]
    pub fn log2i_u64(n: u64) -> i32 {
        63 - n.leading_zeros() as i32
    }

    /// `log2i(uint32_t)`; defined for `n > 0`.
    #[inline(always)]
    pub fn log2i_u32(n: u32) -> i32 {
        31 - n.leading_zeros() as i32
    }

    /// `log2i(HighsUInt)`: the overload that `HighsUInt` selects.
    #[inline(always)]
    pub fn log2i_uint(n: crate::util::highs_int::HighsUInt) -> i32 {
        #[cfg(not(feature = "highsint64"))]
        {
            Self::log2i_u32(n)
        }
        #[cfg(feature = "highsint64")]
        {
            Self::log2i_u64(n)
        }
    }

    /// `popcnt(uint64_t)`.
    #[inline(always)]
    pub fn popcnt(x: u64) -> i32 {
        x.count_ones() as i32
    }

    /// `multiply_modM61`: `a * b mod 2^61 - 1`.
    #[inline(always)]
    pub fn multiply_mod_m61(a: u64, b: u64) -> u64 {
        let ahi = a >> 32;
        let bhi = b >> 32;
        let alo = a & 0xffff_ffff;
        let blo = b & 0xffff_ffff;

        // terms with adicities 2^64, 2^32, 2^0
        let term_64 = ahi.wrapping_mul(bhi);
        let term_32 = ahi.wrapping_mul(blo).wrapping_add(bhi.wrapping_mul(alo));
        let mut term_0 = alo.wrapping_mul(blo);

        // partial reduction of term_0 and term_32 modulo M61
        term_0 = (term_0 & Self::M61).wrapping_add(term_0 >> 61);
        term_0 = term_0.wrapping_add(((term_32 >> 29).wrapping_add(term_32 << 32)) & Self::M61);

        let ab61 = (term_64 << 3) | (term_0 >> 61);

        let mut result = (term_0 & Self::M61).wrapping_add(ab61);
        if result >= Self::M61 {
            result = result.wrapping_sub(Self::M61);
        }
        result
    }

    /// `modexp_M61`; requires `e > 0` (the original loops forever on 0).
    #[inline(always)]
    pub fn modexp_m61(a: u64, mut e: u64) -> u64 {
        debug_assert!(e > 0);
        let mut result = a;
        while e != 1 {
            result = Self::multiply_mod_m61(result, result);
            if e & 1 != 0 {
                result = Self::multiply_mod_m61(result, a);
            }
            e >>= 1;
        }
        result
    }

    /// `multiply_modM31`: `a * b mod 2^31 - 1`.
    #[inline(always)]
    pub fn multiply_mod_m31(a: u32, b: u32) -> u32 {
        let mut result = (a as u64).wrapping_mul(b as u64);
        result = (result >> 31).wrapping_add(result & Self::M31);
        if result >= Self::M31 {
            result = result.wrapping_sub(Self::M31);
        }
        result as u32
    }

    /// `modexp_M31`; requires `e > 0`.
    #[inline(always)]
    pub fn modexp_m31(a: u32, mut e: u64) -> u32 {
        debug_assert!(e > 0);
        let mut result = a;
        while e != 1 {
            result = Self::multiply_mod_m31(result, result);
            if e & 1 != 0 {
                result = Self::multiply_mod_m31(result, a);
            }
            e >>= 1;
        }
        result
    }

    /// `pair_hash<k>(a, b) = (a + c[2k]) * (b + c[2k + 1])` (wrapping).
    #[inline(always)]
    pub fn pair_hash<const K: usize>(a: u32, b: u32) -> u64 {
        (a as u64)
            .wrapping_add(C[2 * K])
            .wrapping_mul((b as u64).wrapping_add(C[2 * K + 1]))
    }

    /// `pair_hash<k>` with `k` known only at run time (same arithmetic).
    #[inline(always)]
    pub fn pair_hash_k(k: usize, a: u32, b: u32) -> u64 {
        (a as u64)
            .wrapping_add(C[2 * k])
            .wrapping_mul((b as u64).wrapping_add(C[2 * k + 1]))
    }

    /// Shared tail of the four `sparse_*combine` functions on 64-bit hashes.
    #[inline(always)]
    fn reduce_m61(hash: &mut u64) {
        *hash = (*hash >> 61).wrapping_add(*hash & Self::M61);
        if *hash >= Self::M61 {
            *hash = hash.wrapping_sub(Self::M61);
        }
        debug_assert!(*hash < Self::M61);
    }

    /// `sparse_combine(hash, index, value)`: adds `value * a_i^degree` in
    /// GF(2^61 - 1), so the hash of a sparse vector is independent of the
    /// order of its entries.
    #[inline(always)]
    pub fn sparse_combine(hash: &mut u64, index: HighsInt, value: u64) {
        // make sure input value is never zero and at most 61 bits are used
        let value = ((value << 1) & Self::M61) | 1;
        let a = C[(index & 63) as usize] & Self::M61;
        let degree = ((index as u64) >> 6).wrapping_add(1);
        *hash = hash.wrapping_add(Self::multiply_mod_m61(value, Self::modexp_m61(a, degree)));
        Self::reduce_m61(hash);
    }

    /// `sparse_inverse_combine(hash, index, value)`: undoes `sparse_combine`.
    #[inline(always)]
    pub fn sparse_inverse_combine(hash: &mut u64, index: HighsInt, value: u64) {
        let value = ((value << 1) & Self::M61) | 1;
        let a = C[(index & 63) as usize] & Self::M61;
        let degree = ((index as u64) >> 6).wrapping_add(1);
        *hash = hash.wrapping_add(
            Self::M61.wrapping_sub(Self::multiply_mod_m61(value, Self::modexp_m61(a, degree))),
        );
        Self::reduce_m61(hash);
    }

    /// `sparse_combine(hash, index)`: the overload without a value.
    #[inline(always)]
    pub fn sparse_combine_index(hash: &mut u64, index: HighsInt) {
        let a = C[(index & 63) as usize] & Self::M61;
        let degree = ((index as u64) >> 6).wrapping_add(1);
        *hash = hash.wrapping_add(Self::modexp_m61(a, degree));
        Self::reduce_m61(hash);
    }

    /// `sparse_inverse_combine(hash, index)`: the overload without a value.
    #[inline(always)]
    pub fn sparse_inverse_combine_index(hash: &mut u64, index: HighsInt) {
        let a = C[(index & 63) as usize] & Self::M61;
        let degree = ((index as u64) >> 6).wrapping_add(1);
        *hash = hash.wrapping_add(Self::M61.wrapping_sub(Self::modexp_m61(a, degree)));
        Self::reduce_m61(hash);
    }

    /// `sparse_combine32(hash, index, value)` in GF(2^31 - 1).
    #[inline(always)]
    pub fn sparse_combine32(hash: &mut u32, index: HighsInt, value: u64) {
        // make sure input value is never zero and at most 31 bits are used
        let value = (Self::pair_hash::<0>(value as u32, (value >> 32) as u32) >> 33) | 1;
        let a = (C[(index & 63) as usize] & Self::M31) as u32;
        let degree = ((index as u64) >> 6).wrapping_add(1);
        let mut result = *hash as u64;
        result = result
            .wrapping_add(Self::multiply_mod_m31(value as u32, Self::modexp_m31(a, degree)) as u64);
        result = (result >> 31).wrapping_add(result & Self::M31);
        if result >= Self::M31 {
            result = result.wrapping_sub(Self::M31);
        }
        debug_assert!(result < Self::M31);
        *hash = result as u32;
    }

    /// `sparse_inverse_combine32(hash, index, value)`.
    #[inline(always)]
    pub fn sparse_inverse_combine32(hash: &mut u32, index: HighsInt, value: u64) {
        let value = (Self::pair_hash::<0>(value as u32, (value >> 32) as u32) >> 33) | 1;
        let a = (C[(index & 63) as usize] & Self::M31) as u32;
        let degree = ((index as u64) >> 6).wrapping_add(1);
        let mut result = *hash as u64;
        result = result.wrapping_add(
            Self::M31
                .wrapping_sub(Self::multiply_mod_m31(value as u32, Self::modexp_m31(a, degree)) as u64),
        );
        result = (result >> 31).wrapping_add(result & Self::M31);
        if result >= Self::M31 {
            result = result.wrapping_sub(Self::M31);
        }
        debug_assert!(result < Self::M31);
        *hash = result as u32;
    }

    /// `fibonacci_muliplier()` (sic).
    pub const FIBONACCI_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

    /// `vector_hash(vals, numvals)` over the raw bytes of the values.
    ///
    /// Bytes are processed in chunks of at most 256, each as up to 32 pairs of
    /// little-endian 32-bit words. The 8-byte buffer `pair` lives across
    /// pairs: a final pair shorter than 8 bytes keeps the stale tail of the
    /// previous pair (hazard H16), and is zero only if no earlier pair exists.
    pub fn vector_hash_bytes(data: &[u8]) -> u64 {
        let mut pair = [0u8; 8];
        let mut hash: u64 = 0;
        let mut k: usize = 0;
        let mut pos = 0usize;
        let end = data.len();

        while pos != end {
            let num_bytes = std::cmp::min(end - pos, 256);
            let num_pairs = (num_bytes + 7) / 8;
            let last_pair_bytes = num_bytes - (num_pairs - 1) * 8;
            let mut chunkhash = [0u64; 2];

            if num_pairs == 32 && hash != 0 {
                // reduce mod M61 before multiplying with the next constant
                if hash >= Self::M61 {
                    hash = hash.wrapping_sub(Self::M61);
                }
                hash = Self::multiply_mod_m61(hash, C[k & 63] & Self::M61);
                k += 1;
            }
            // switch (numPairs) with fall-through: case N .. case 1
            let mut n = num_pairs;
            while n >= 1 {
                let b = if n == 1 { last_pair_bytes } else { 8 };
                pair[..b].copy_from_slice(&data[pos..pos + b]);
                let p0 = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let p1 = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                chunkhash[n & 1] = chunkhash[n & 1].wrapping_add(Self::pair_hash_k(32 - n, p0, p1));
                pos += b;
                n -= 1;
            }

            hash = hash.wrapping_add((chunkhash[0] >> 3) ^ (chunkhash[1] >> 32));
        }

        hash.wrapping_mul(Self::FIBONACCI_MULTIPLIER)
    }

    /// `vector_hash(const T*, size_t)`.
    pub fn vector_hash<T: HighsHashable>(vals: &[T]) -> u64 {
        let mut bytes = Vec::with_capacity(vals.len() * T::SIZE);
        for v in vals {
            v.write_bytes(&mut bytes);
        }
        Self::vector_hash_bytes(&bytes)
    }

    /// `hash(const T&)` for a trivially copyable object given by its bytes;
    /// dispatches on `sizeof(T)` like the template overloads.
    pub fn hash_bytes(val: &[u8]) -> u64 {
        let size = val.len();
        debug_assert!(size >= 1);
        if size > 64 {
            return Self::vector_hash_bytes(val);
        }
        // the overloads zero the words that the object does not fill
        let mut w = [0u32; 16];
        for (i, chunk) in val.chunks(4).enumerate() {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            w[i] = u32::from_le_bytes(b);
        }
        let ph = |k: usize| Self::pair_hash_k(k, w[2 * k], w[2 * k + 1]);
        let f = Self::FIBONACCI_MULTIPLIER;
        match size {
            1..=8 => Self::pair_hash::<1>(w[0], w[1]) ^ (Self::pair_hash::<0>(w[0], w[1]) >> 32),
            9..=16 => (ph(0) ^ (ph(1) >> 32)).wrapping_mul(f),
            17..=24 => (ph(0) ^ (ph(1).wrapping_add(ph(2)) >> 32)).wrapping_mul(f),
            25..=32 => {
                (ph(0).wrapping_add(ph(1)) ^ (ph(2).wrapping_add(ph(3)) >> 32)).wrapping_mul(f)
            }
            33..=40 => (ph(0).wrapping_add(ph(1))
                ^ (ph(2).wrapping_add(ph(3)).wrapping_add(ph(4)) >> 32))
                .wrapping_mul(f),
            41..=48 => (ph(0).wrapping_add(ph(1)).wrapping_add(ph(2))
                ^ (ph(3).wrapping_add(ph(4)).wrapping_add(ph(5)) >> 32))
                .wrapping_mul(f),
            49..=56 => (ph(0).wrapping_add(ph(1)).wrapping_add(ph(2))
                ^ (ph(3).wrapping_add(ph(4)).wrapping_add(ph(5)).wrapping_add(ph(6)) >> 32))
                .wrapping_mul(f),
            _ => (ph(0).wrapping_add(ph(1)).wrapping_add(ph(2)).wrapping_add(ph(3))
                ^ (ph(4).wrapping_add(ph(5)).wrapping_add(ph(6)).wrapping_add(ph(7)) >> 32))
                .wrapping_mul(f),
        }
    }

    /// `hash(const T&)` for a hashable value.
    pub fn hash<T: HighsHashable>(val: &T) -> u64 {
        let mut buf = [0u8; 64];
        if T::SIZE <= 64 {
            let mut v = SliceWriter { buf: &mut buf, len: 0 };
            val.write_bytes(&mut v);
            debug_assert_eq!(v.len, T::SIZE);
            Self::hash_bytes(&buf[..T::SIZE])
        } else {
            let mut bytes = Vec::with_capacity(T::SIZE);
            val.write_bytes(&mut bytes);
            Self::vector_hash_bytes(&bytes)
        }
    }

    /// `hash(const std::vector<T>&)`.
    pub fn hash_vec<T: HighsHashable>(val: &[T]) -> u64 {
        Self::vector_hash(val)
    }

    /// `equal(const std::vector<T>&, const std::vector<T>&)`: `memcmp` of the
    /// bytes, so `-0.0` and `0.0` differ and equal NaN bit patterns match.
    pub fn equal_vec<T: HighsHashable>(a: &[T], b: &[T]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let mut x = Vec::with_capacity(a.len() * T::SIZE);
        let mut y = Vec::with_capacity(b.len() * T::SIZE);
        for v in a {
            v.write_bytes(&mut x);
        }
        for v in b {
            v.write_bytes(&mut y);
        }
        x == y
    }

    /// `golden_ratio_reciprocal()`.
    pub const GOLDEN_RATIO_RECIPROCAL: f64 = 0.61803398874989484;

    /// `double_hash_code(val)`: 16 bits of exponent, then sign and the 15 most
    /// significant mantissa bits of `val` times the reciprocal golden ratio.
    #[inline]
    pub fn double_hash_code(val: f64) -> u32 {
        let (hashbits, exponent) = math::frexp(val * Self::GOLDEN_RATIO_RECIPROCAL);
        let mut hashvalue = (exponent as i16) as u16 as u32;
        hashvalue = (hashvalue << 16) | (cast::f64_to_i16(math::ldexp(hashbits, 15)) as u16 as u32);
        hashvalue
    }
}

/// `HighsHasher`: `HighsHashHelpers::hash(x)` as `size_t`.
pub struct HighsHasher;
impl HighsHasher {
    pub fn call<T: HighsHashable>(x: &T) -> u64 {
        HighsHashHelpers::hash(x)
    }
}

/// `HighsVectorHasher`.
pub struct HighsVectorHasher;
impl HighsVectorHasher {
    pub fn call<T: HighsHashable>(vec: &[T]) -> u64 {
        HighsHashHelpers::vector_hash(vec)
    }
}

/// `HighsVectorEqual`: element-wise `operator==` (unlike `equal_vec`, so
/// `-0.0 == 0.0` and NaN never equals NaN).
pub struct HighsVectorEqual;
impl HighsVectorEqual {
    pub fn call<T: PartialEq>(vec1: &[T], vec2: &[T]) -> bool {
        vec1.len() == vec2.len() && vec1.iter().zip(vec2).all(|(a, b)| a == b)
    }
}

// ---------------------------------------------------------------------------
// Byte images of hashable types
// ---------------------------------------------------------------------------

/// Receives the bytes of an object.
pub trait ByteSink {
    fn put(&mut self, bytes: &[u8]);
}

impl ByteSink for Vec<u8> {
    #[inline(always)]
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

struct SliceWriter<'a> {
    buf: &'a mut [u8; 64],
    len: usize,
}

impl ByteSink for SliceWriter<'_> {
    #[inline(always)]
    fn put(&mut self, bytes: &[u8]) {
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
    }
}

/// A type that HiGHS hashes by its object bytes (`HighsHashable<T>`).
///
/// `SIZE` is `sizeof(T)` of the C++ counterpart and `write_bytes` must write
/// exactly the bytes `memcpy` would copy on the reference platform. Types
/// whose C++ counterpart has padding are not implemented: their padding bytes
/// are indeterminate in the original (hazard H2).
pub trait HighsHashable {
    /// `sizeof(T)` of the C++ counterpart.
    const SIZE: usize;
    /// `alignof(T)` of the C++ counterpart.
    const ALIGN: usize;
    fn write_bytes<S: ByteSink>(&self, out: &mut S);
}

macro_rules! hashable_prim {
    ($($t:ty),*) => {$(
        impl HighsHashable for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            const ALIGN: usize = std::mem::size_of::<$t>();
            #[inline(always)]
            fn write_bytes<S: ByteSink>(&self, out: &mut S) {
                out.put(&self.to_le_bytes());
            }
        }
    )*};
}
hashable_prim!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

impl<T: HighsHashable, const N: usize> HighsHashable for [T; N] {
    const SIZE: usize = N * T::SIZE;
    const ALIGN: usize = T::ALIGN;
    #[inline(always)]
    fn write_bytes<S: ByteSink>(&self, out: &mut S) {
        for v in self {
            v.write_bytes(out);
        }
    }
}

/// `std::pair<U, V>` without padding: `first` then `second`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct CxxPair<U, V> {
    pub first: U,
    pub second: V,
}

impl<U, V> CxxPair<U, V> {
    pub const fn new(first: U, second: V) -> Self {
        Self { first, second }
    }
}

impl<U: HighsHashable, V: HighsHashable> HighsHashable for CxxPair<U, V> {
    const ALIGN: usize = if U::ALIGN > V::ALIGN { U::ALIGN } else { V::ALIGN };
    const SIZE: usize = {
        // padding would make the bytes indeterminate (hazard H2)
        assert!(
            U::SIZE % V::ALIGN == 0 && (U::SIZE + V::SIZE) % Self::ALIGN == 0,
            "std::pair with padding is not hashable deterministically"
        );
        U::SIZE + V::SIZE
    };
    #[inline(always)]
    fn write_bytes<S: ByteSink>(&self, out: &mut S) {
        self.first.write_bytes(out);
        self.second.write_bytes(out);
    }
}

/// `std::tuple<A, B, C>` without padding. libstdc++ lays the elements out in
/// reverse order, so the bytes are those of `c`, then `b`, then `a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct CxxTuple3<A, B, C> {
    pub a: A,
    pub b: B,
    pub c: C,
}

impl<A, B, C> CxxTuple3<A, B, C> {
    pub const fn new(a: A, b: B, c: C) -> Self {
        Self { a, b, c }
    }
}

impl<A: HighsHashable, B: HighsHashable, C: HighsHashable> HighsHashable for CxxTuple3<A, B, C> {
    const ALIGN: usize = {
        let ab = if A::ALIGN > B::ALIGN { A::ALIGN } else { B::ALIGN };
        if ab > C::ALIGN {
            ab
        } else {
            C::ALIGN
        }
    };
    const SIZE: usize = {
        // memory order c, b, a; padding would make the bytes indeterminate
        assert!(
            C::SIZE % B::ALIGN == 0
                && (C::SIZE + B::SIZE) % A::ALIGN == 0
                && (A::SIZE + B::SIZE + C::SIZE) % Self::ALIGN == 0,
            "std::tuple with padding is not hashable deterministically"
        );
        A::SIZE + B::SIZE + C::SIZE
    };
    #[inline(always)]
    fn write_bytes<S: ByteSink>(&self, out: &mut S) {
        self.c.write_bytes(out);
        self.b.write_bytes(out);
        self.a.write_bytes(out);
    }
}

// ---------------------------------------------------------------------------
// HighsHashTable (HighsHash.h lines 801-1289): Robin Hood hashing with one
// metadata byte per slot. Slot layout, growth, shrinking and iteration order
// follow the original exactly, because HiGHS iterates over these tables.
// ---------------------------------------------------------------------------

/// A key of a `HighsHashTable`: `HighsHashHelpers::hash(key)` and
/// `HighsHashHelpers::equal(a, b)` of the original.
pub trait HashKey: Clone {
    fn highs_hash(&self) -> u64;
    fn highs_equal(&self, other: &Self) -> bool;
}

/// Keys hashed by their bytes and compared with `operator==`.
impl<T: HighsHashable + PartialEq + Clone> HashKey for T {
    #[inline(always)]
    fn highs_hash(&self) -> u64 {
        HighsHashHelpers::hash(self)
    }
    #[inline(always)]
    fn highs_equal(&self, other: &Self) -> bool {
        self == other
    }
}

/// `std::vector<T>` keys: `vector_hash` and `memcmp` equality.
impl<T: HighsHashable + Clone> HashKey for Vec<T> {
    #[inline(always)]
    fn highs_hash(&self) -> u64 {
        HighsHashHelpers::vector_hash(self)
    }
    #[inline(always)]
    fn highs_equal(&self, other: &Self) -> bool {
        HighsHashHelpers::equal_vec(self, other)
    }
}

/// `HighsHashTableEntry<K, V>`; the set variant (`V = void`) is `V = ()`.
#[derive(Clone, Debug)]
pub struct HighsHashTableEntry<K, V> {
    key: K,
    value: V,
}

impl<K, V> HighsHashTableEntry<K, V> {
    pub fn key(&self) -> &K {
        &self.key
    }
    pub fn value(&self) -> &V {
        &self.value
    }
    pub fn value_mut(&mut self) -> &mut V {
        &mut self.value
    }
}

/// `HighsHashTable<K, V>`. For the set `HighsHashTable<K>` use `V = ()`.
#[derive(Clone, Debug)]
pub struct HighsHashTable<K, V = ()> {
    /// Slots; `None` where the metadata byte says the slot is free.
    pub entries: Vec<Option<HighsHashTableEntry<K, V>>>,
    /// One byte per slot: bit 7 = occupied, bits 0..6 = hash bits that
    /// encode the ideal slot.
    pub metadata: Vec<u8>,
    pub table_size_mask: u64,
    pub num_hash_shift: u64,
    pub num_elements: u64,
}

const MAX_DISTANCE: u64 = 127;

impl<K: HashKey, V: Default> Default for HighsHashTable<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: HashKey, V: Default> HighsHashTable<K, V> {
    /// `HighsHashTable()`: 128 slots.
    pub fn new() -> Self {
        let mut t = Self {
            entries: Vec::new(),
            metadata: Vec::new(),
            table_size_mask: 0,
            num_hash_shift: 0,
            num_elements: 0,
        };
        t.make_empty_table(128);
        t
    }

    /// `HighsHashTable(u64 minCapacity)`.
    pub fn with_capacity(min_capacity: u64) -> Self {
        let x = crate::cxx::max(128.0, 8.0 * (min_capacity as f64) / 7.0);
        let exp = crate::cxx::cast::f64_to_u64(crate::cxx::libm::log2(x).ceil());
        let init_capacity = 1u64 << exp;
        let mut t = Self::new();
        t.make_empty_table(init_capacity);
        t
    }

    #[inline(always)]
    fn to_metadata(&self, hash: u64) -> u8 {
        ((hash >> self.num_hash_shift) as u8) | 0x80
    }

    fn make_empty_table(&mut self, capacity: u64) {
        self.table_size_mask = capacity - 1;
        self.num_hash_shift = 64 - HighsHashHelpers::log2i_u64(capacity) as u64;
        debug_assert!(capacity == (1u64 << (64 - self.num_hash_shift)));
        self.num_elements = 0;
        self.metadata = vec![0u8; capacity as usize];
        self.entries = Vec::with_capacity(capacity as usize);
        self.entries.resize_with(capacity as usize, || None);
    }

    #[inline(always)]
    fn occupied(meta: u8) -> bool {
        meta & 0x80 != 0
    }

    #[inline(always)]
    fn distance_from_ideal_slot(&self, pos: u64) -> u64 {
        pos.wrapping_sub(self.metadata[pos as usize] as u64) & 0x7f
    }

    fn grow_table(&mut self) {
        let old_entries = std::mem::take(&mut self.entries);
        let old_metadata = std::mem::take(&mut self.metadata);
        let old_capacity = self.table_size_mask + 1;
        self.make_empty_table(2 * old_capacity);
        for (i, e) in old_entries.into_iter().enumerate() {
            if Self::occupied(old_metadata[i]) {
                self.insert_entry(e.expect("occupied slot"));
            }
        }
    }

    fn shrink_table(&mut self) {
        let old_entries = std::mem::take(&mut self.entries);
        let old_metadata = std::mem::take(&mut self.metadata);
        let old_capacity = self.table_size_mask + 1;
        self.make_empty_table(old_capacity / 2);
        for (i, e) in old_entries.into_iter().enumerate() {
            if Self::occupied(old_metadata[i]) {
                self.insert_entry(e.expect("occupied slot"));
            }
        }
    }

    /// `findPosition`: returns (found, meta, startPos, maxPos, pos).
    #[inline]
    fn find_position(&self, key: &K) -> (bool, u8, u64, u64, u64) {
        let hash = key.highs_hash();
        let start_pos = hash >> self.num_hash_shift;
        let max_pos = (start_pos + MAX_DISTANCE) & self.table_size_mask;
        let meta = self.to_metadata(hash);
        let mut pos = start_pos;
        loop {
            let m = self.metadata[pos as usize];
            if !Self::occupied(m) {
                return (false, meta, start_pos, max_pos, pos);
            }
            if m == meta {
                if let Some(e) = &self.entries[pos as usize] {
                    if key.highs_equal(&e.key) {
                        return (true, meta, start_pos, max_pos, pos);
                    }
                }
            }
            let current_distance = pos.wrapping_sub(start_pos) & self.table_size_mask;
            if current_distance > self.distance_from_ideal_slot(pos) {
                return (false, meta, start_pos, max_pos, pos);
            }
            pos = (pos + 1) & self.table_size_mask;
            if pos == max_pos {
                return (false, meta, start_pos, max_pos, pos);
            }
        }
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        if self.num_elements != 0 {
            let capacity = self.table_size_mask + 1;
            if capacity == 128 {
                for e in self.entries.iter_mut() {
                    *e = None;
                }
                self.metadata.iter_mut().for_each(|m| *m = 0);
                self.num_elements = 0;
            } else {
                self.make_empty_table(128);
            }
        }
    }

    /// `find(key)`.
    pub fn find(&self, key: &K) -> Option<&V> {
        let (found, _, _, _, pos) = self.find_position(key);
        if found {
            self.entries[pos as usize].as_ref().map(|e| &e.value)
        } else {
            None
        }
    }

    /// `find(key)` (non-const).
    pub fn find_mut(&mut self, key: &K) -> Option<&mut V> {
        let (found, _, _, _, pos) = self.find_position(key);
        if found {
            self.entries[pos as usize].as_mut().map(|e| &mut e.value)
        } else {
            None
        }
    }

    /// Robin Hood displacement loop shared by `operator[]` and `insert`.
    /// Returns false if an entry was pushed beyond the maximal distance; the
    /// displaced entry is then returned in `entry`.
    #[inline]
    fn place(
        &mut self,
        entry: &mut Option<HighsHashTableEntry<K, V>>,
        mut meta: u8,
        mut start_pos: u64,
        mut max_pos: u64,
        mut pos: u64,
    ) -> bool {
        loop {
            if !Self::occupied(self.metadata[pos as usize]) {
                self.metadata[pos as usize] = meta;
                self.entries[pos as usize] = entry.take();
                return true;
            }
            let current_distance = pos.wrapping_sub(start_pos) & self.table_size_mask;
            let distance_of_current_occupant = self.distance_from_ideal_slot(pos);
            if current_distance > distance_of_current_occupant {
                std::mem::swap(entry, &mut self.entries[pos as usize]);
                std::mem::swap(&mut meta, &mut self.metadata[pos as usize]);
                start_pos = pos.wrapping_sub(distance_of_current_occupant) & self.table_size_mask;
                max_pos = (start_pos + MAX_DISTANCE) & self.table_size_mask;
            }
            pos = (pos + 1) & self.table_size_mask;
            if pos == max_pos {
                return false;
            }
        }
    }

    /// `operator[](key)`: the value for `key`, inserted value-initialised if
    /// absent.
    pub fn get_or_insert(&mut self, key: &K) -> &mut V {
        let pos = self.index_slot(key);
        &mut self.entries[pos as usize].as_mut().expect("slot").value
    }

    fn index_slot(&mut self, key: &K) -> u64 {
        let (found, meta, start_pos, max_pos, pos) = self.find_position(key);
        if found {
            return pos;
        }
        if self.num_elements == ((self.table_size_mask + 1) * 7) / 8 || pos == max_pos {
            self.grow_table();
            return self.index_slot(key);
        }
        let insert_location = pos;
        let mut entry = Some(HighsHashTableEntry { key: key.clone(), value: V::default() });
        self.num_elements += 1;
        if self.place(&mut entry, meta, start_pos, max_pos, pos) {
            return insert_location;
        }
        self.grow_table();
        self.insert_entry(entry.take().expect("displaced entry"));
        self.index_slot(key)
    }

    /// `insert(key, value)`: false if the key is present (nothing changes).
    pub fn insert(&mut self, key: K, value: V) -> bool {
        self.insert_entry(HighsHashTableEntry { key, value })
    }

    fn insert_entry(&mut self, e: HighsHashTableEntry<K, V>) -> bool {
        let (found, meta, start_pos, max_pos, pos) = self.find_position(&e.key);
        if found {
            return false;
        }
        if self.num_elements == ((self.table_size_mask + 1) * 7) / 8 || pos == max_pos {
            self.grow_table();
            return self.insert_entry(e);
        }
        let mut entry = Some(e);
        self.num_elements += 1;
        if self.place(&mut entry, meta, start_pos, max_pos, pos) {
            return true;
        }
        self.grow_table();
        self.insert_entry(entry.take().expect("displaced entry"));
        true
    }

    /// `erase(key)`: backward-shift deletion, shrinking below 1/4 load.
    pub fn erase(&mut self, key: &K) -> bool {
        let (found, _, _, _, mut pos) = self.find_position(key);
        if !found {
            return false;
        }
        self.entries[pos as usize] = None;
        self.metadata[pos as usize] = 0;
        self.num_elements -= 1;
        let capacity = self.table_size_mask + 1;
        if capacity != 128 && self.num_elements < capacity / 4 {
            self.shrink_table();
            return true;
        }
        loop {
            let shift = (pos + 1) & self.table_size_mask;
            if !Self::occupied(self.metadata[shift as usize]) {
                return true;
            }
            let dist = self.distance_from_ideal_slot(shift);
            if dist == 0 {
                return true;
            }
            self.entries[pos as usize] = self.entries[shift as usize].take();
            self.metadata[pos as usize] = self.metadata[shift as usize];
            self.metadata[shift as usize] = 0;
            pos = shift;
        }
    }

    /// `size()`.
    pub fn size(&self) -> i64 {
        self.num_elements as i64
    }

    /// Iteration in slot order, as `for (auto& e : table)`.
    pub fn iter(&self) -> impl Iterator<Item = &HighsHashTableEntry<K, V>> {
        self.metadata
            .iter()
            .zip(self.entries.iter())
            .filter(|(m, _)| Self::occupied(**m))
            .map(|(_, e)| e.as_ref().expect("occupied slot"))
    }

    /// Mutable iteration in slot order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut HighsHashTableEntry<K, V>> {
        self.metadata
            .iter()
            .zip(self.entries.iter_mut())
            .filter(|(m, _)| Self::occupied(**m))
            .map(|(_, e)| e.as_mut().expect("occupied slot"))
    }
}

impl<K: HashKey> HighsHashTable<K, ()> {
    /// `insert(key)` for the set variant.
    pub fn insert_key(&mut self, key: K) -> bool {
        self.insert(key, ())
    }

    /// `find(key) != nullptr` for the set variant.
    pub fn contains(&self, key: &K) -> bool {
        self.find(key).is_some()
    }
}
