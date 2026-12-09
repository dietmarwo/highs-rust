//! Probe for mutant P5-M10: is `y * x` (HighsCDouble times double) bitwise
//! equal to `HighsCDouble(x) * y`?
use highs_oracle::Gen;
use highs_rust::util::highs_cdouble::HighsCDouble;

fn main() {
    let mut g = Gen::new(77);
    let mut diffs = 0u64;
    let mut nan_only = 0u64;
    let n = 20_000_000u64;
    for _ in 0..n {
        let (hi, lo) = g.cdouble_parts();
        let y = HighsCDouble::from_raw_parts(hi, lo);
        let x = if g.coin(50) { g.f64_mix() } else { g.f64_special() };
        let a = y.mul_f64(x).raw_parts();
        let b = HighsCDouble::new(x).mul_cd(y).raw_parts();
        if a.0.to_bits() != b.0.to_bits() || a.1.to_bits() != b.1.to_bits() {
            let nan = (a.0.is_nan() && b.0.is_nan() || a.0.to_bits() == b.0.to_bits())
                && (a.1.is_nan() && b.1.is_nan() || a.1.to_bits() == b.1.to_bits());
            if nan {
                nan_only += 1;
            } else {
                diffs += 1;
                if diffs <= 5 {
                    println!("x={x:e} y=({hi:e},{lo:e}) -> {a:?} vs {b:?}");
                }
            }
        }
    }
    println!("{n} pairs: {diffs} bitwise differences beyond NaN payloads, {nan_only} NaN-payload-only");
}
