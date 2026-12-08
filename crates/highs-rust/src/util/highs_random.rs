//! Port of `highs/util/HighsRandom.h`: the random number generator of HiGHS.
//!
//! State is advanced with a xorshift step; outputs are strongly universal
//! hashes (`pair_hash<k>`) of the state. The rejection loops in
//! `draw_uniform_*` try the output functions in the order of the original,
//! which skips index 8 (hazard H15): reproducing that is required for
//! identical random streams.

use crate::util::highs_hash::HighsHashHelpers as H;
use crate::util::highs_int::{HighsInt, HighsUInt};

/// Output functions tried by the 32-bit `drawUniform`: 0..=7, 9..=31.
const TRY32: [usize; 31] = [
    0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];
/// Output pairs tried by the 64-bit `drawUniform`: n in 0..=7, 9..=15.
const TRY64: [usize; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15];

#[derive(Clone, Debug)]
pub struct HighsRandom {
    state: u64,
}

impl Default for HighsRandom {
    fn default() -> Self {
        Self::new(0)
    }
}

impl HighsRandom {
    /// `HighsRandom(HighsUInt seed = 0)`.
    pub fn new(seed: HighsUInt) -> Self {
        let mut r = Self { state: 0 };
        r.initialise(seed);
        r
    }

    /// The raw state. Not part of the original API (used by tests).
    pub fn raw_state(&self) -> u64 {
        self.state
    }

    /// 32-bit `drawUniform(uint32_t sup, int nbits)`: uniform in `[0, sup)`.
    fn draw_uniform_u32(&mut self, sup: u32, nbits: i32) -> u32 {
        debug_assert!(nbits <= 32 && (sup as u64) <= (1u64 << nbits));
        loop {
            self.advance();
            let lo = self.state as u32;
            let hi = (self.state >> 32) as u32;
            for &n in TRY32.iter() {
                let val = (H::pair_hash_k(n, lo, hi) >> (64 - nbits)) as u32;
                if val < sup {
                    return val;
                }
            }
        }
    }

    /// 64-bit `drawUniform(uint64_t sup, int nbits)`.
    #[allow(dead_code)]
    fn draw_uniform_u64(&mut self, sup: u64, nbits: i32) -> u64 {
        if nbits <= 32 {
            return self.draw_uniform_u32(sup as u32, nbits) as u64;
        }
        debug_assert!(nbits < 64 && sup <= (1u64 << nbits));
        loop {
            self.advance();
            let lo = self.state as u32;
            let hi = (self.state >> 32) as u32;
            for &n in TRY64.iter() {
                let val = (H::pair_hash_k(2 * n, lo, hi) >> (64 - nbits))
                    ^ (H::pair_hash_k(2 * n + 1, lo, hi) >> 32);
                if val < sup {
                    return val;
                }
            }
        }
    }

    /// `initialise(HighsUInt seed = 0)`.
    pub fn initialise(&mut self, seed: HighsUInt) {
        self.state = seed as u64;
        loop {
            self.state = H::pair_hash::<0>(self.state as u32, (self.state >> 32) as u32);
            self.state ^= H::pair_hash::<1>((self.state >> 32) as u32, seed as u32) >> 32;
            if self.state != 0 {
                break;
            }
        }
    }

    /// `advance()`: one xorshift step.
    #[inline(always)]
    pub fn advance(&mut self) {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
    }

    /// `integer()`: random integer in `[0, 2^31 - 1]` (`[0, 2^63 - 1]` with
    /// `highsint64`).
    pub fn integer(&mut self) -> HighsInt {
        self.advance();
        #[cfg(feature = "highsint64")]
        {
            // pair_hash takes uint32_t arguments: the state is truncated
            ((H::pair_hash::<0>(self.state as u32, (self.state >> 32) as u32) >> 1)
                ^ (H::pair_hash::<1>(self.state as u32, (self.state >> 32) as u32) >> 32))
                as HighsInt
        }
        #[cfg(not(feature = "highsint64"))]
        {
            (H::pair_hash::<0>(self.state as u32, (self.state >> 32) as u32) >> 33) as HighsInt
        }
    }

    /// `integer(HighsInt sup)`: random integer in `[0, sup)`.
    pub fn integer_sup(&mut self, sup: HighsInt) -> HighsInt {
        if sup <= 1 {
            return 0;
        }
        let nbits = H::log2i_uint(sup.wrapping_sub(1) as HighsUInt) + 1;
        #[cfg(not(feature = "highsint64"))]
        {
            self.draw_uniform_u32(sup as HighsUInt, nbits) as HighsInt
        }
        #[cfg(feature = "highsint64")]
        {
            self.draw_uniform_u64(sup as HighsUInt, nbits) as HighsInt
        }
    }

    /// `integer(HighsInt min, HighsInt sup)`: random integer in `[min, sup)`.
    pub fn integer_range(&mut self, min: HighsInt, sup: HighsInt) -> HighsInt {
        min.wrapping_add(self.integer_sup(sup.wrapping_sub(min)))
    }

    /// `fraction()`: random real in the open interval (0, 1).
    pub fn fraction(&mut self) -> f64 {
        self.advance();
        let lo = self.state as u32;
        let hi = (self.state >> 32) as u32;
        // 52-bit output in [0, 2^52 - 1]
        let output = (H::pair_hash::<0>(lo, hi) >> (64 - 52)) ^ (H::pair_hash::<1>(lo, hi) >> (64 - 26));
        // (1 + output) / (2^52 + 1), strictly between 0 and 1
        ((1u64.wrapping_add(output)) as f64) * 2.2204460492503125e-16
    }

    /// `closedFraction()`: random real in the closed interval [0, 1].
    pub fn closed_fraction(&mut self) -> f64 {
        self.advance();
        let lo = self.state as u32;
        let hi = (self.state >> 32) as u32;
        // 53-bit output in [0, 2^53 - 1]
        let output = (H::pair_hash::<0>(lo, hi) >> (64 - 53)) ^ (H::pair_hash::<1>(lo, hi) >> 32);
        (output as f64) * 1.1102230246251566e-16
    }

    /// `real(a, b)`: random real in [a, b].
    pub fn real(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.closed_fraction()
    }

    /// `bit()`.
    pub fn bit(&mut self) -> bool {
        self.advance();
        (H::pair_hash::<0>(self.state as u32, (self.state >> 32) as u32) >> 63) != 0
    }

    /// `shuffle(T* data, HighsInt N)` over the whole slice (pass `&mut v[..n]`
    /// for the original's `N`).
    pub fn shuffle<T>(&mut self, data: &mut [T]) {
        let n = data.len() as HighsInt;
        let mut i = n;
        while i > 1 {
            let pos = self.integer_sup(i);
            data.swap(pos as usize, (i - 1) as usize);
            i -= 1;
        }
    }
}
