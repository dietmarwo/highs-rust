//! Phase 2 equivalence gate: containers, sorting and utilities against the
//! original C++ (operation programs with a state digest after every step).

use highs_oracle::ffi2 as f2;
use highs_oracle::{same, Fnv, Gen, Tally, STDOUT_LOCK};
use highs_rust::cxx::{algo, heap, libm};
use highs_rust::ext::pdqsort;
use highs_rust::util::highs_cdouble::HighsCDouble;
use highs_rust::util::highs_data_stack::HighsDataStack;
use highs_rust::util::highs_disjoint_sets::HighsDisjointSets;
use highs_rust::util::highs_hash::{CxxPair, HighsHashHelpers as H, HighsHashTable};
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_linear_sum_bounds::{BoundArrays, HighsLinearSumBounds};
use highs_rust::util::highs_matrix_slice as ms;
use highs_rust::util::highs_rb_tree::{self as rb, RbTreeImpl, RbTreeLinks};
use highs_rust::util::highs_sort as hs;
use highs_rust::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use highs_rust::util::highs_splay::{self as splay, SplayNodes};
use highs_rust::util::highs_timer::{HighsTimer, WallClock};
use highs_rust::util::hset::HSet;
use highs_rust::util::stringutil as su;
use std::ffi::CString;

fn scale() -> u64 {
    std::env::var("HIGHS_ORACLE_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}
fn n(base: u64) -> u64 {
    base * scale()
}

// ---------------------------------------------------------------------------
// libm through FFI
// ---------------------------------------------------------------------------

#[test]
fn libm_transcendentals_match() {
    let mut g = Gen::new(201);
    let mut t = Tally::default();
    for _ in 0..n(300_000) {
        let x = g.f64_mix();
        let y = if g.coin(50) { g.f64_mix() } else { g.range_i64(-5, 5) as f64 };
        unsafe {
            assert!(same(f2::oracle_log(x), libm::log(x)), "log({x:e})");
            assert!(same(f2::oracle_log2(x), libm::log2(x)), "log2({x:e})");
            assert!(same(f2::oracle_log10(x), libm::log10(x)), "log10({x:e})");
            assert!(same(f2::oracle_exp(x), libm::exp(x)), "exp({x:e})");
            assert!(same(f2::oracle_pow(x, y), libm::pow(x, y)), "pow({x:e},{y:e})");
        }
        t.cases += 5;
    }
    t.report("log/log2/log10/exp/pow");
}

// ---------------------------------------------------------------------------
// HighsHashTable
// ---------------------------------------------------------------------------

trait DigestKey {
    fn dig(&self, f: &mut Fnv);
}
impl DigestKey for HighsInt {
    fn dig(&self, f: &mut Fnv) {
        f.i64(*self as i64);
    }
}
impl DigestKey for CxxPair<HighsInt, HighsInt> {
    fn dig(&self, f: &mut Fnv) {
        f.i64(self.first as i64);
        f.i64(self.second as i64);
    }
}
impl DigestKey for Vec<HighsInt> {
    fn dig(&self, f: &mut Fnv) {
        f.u64(self.len() as u64);
        for &x in self {
            f.i64(x as i64);
        }
    }
}
trait DigestVal: Copy {
    fn dig(&self, f: &mut Fnv) -> bool;
    fn bits(&self) -> u64;
    fn from_arg(a: i64) -> Self;
}
impl DigestVal for HighsInt {
    fn dig(&self, f: &mut Fnv) -> bool {
        f.i64(*self as i64);
        true
    }
    fn bits(&self) -> u64 {
        *self as i64 as u64
    }
    fn from_arg(a: i64) -> Self {
        a as HighsInt
    }
}
impl DigestVal for f64 {
    fn dig(&self, f: &mut Fnv) -> bool {
        f.f64(*self);
        true
    }
    fn bits(&self) -> u64 {
        self.to_bits()
    }
    fn from_arg(a: i64) -> Self {
        f64::from_bits(a as u64)
    }
}
impl DigestVal for () {
    fn dig(&self, _f: &mut Fnv) -> bool {
        false
    }
    fn bits(&self) -> u64 {
        0
    }
    fn from_arg(_a: i64) -> Self {}
}

fn ht_digest<K: highs_rust::util::highs_hash::HashKey + DigestKey, V: DigestVal + Default>(t: &HighsHashTable<K, V>) -> u64 {
    let mut f = Fnv::default();
    let cap = t.table_size_mask + 1;
    f.u64(cap);
    f.u64(t.size() as u64);
    for i in 0..cap as usize {
        let m = t.metadata[i];
        f.bytes(&[m]);
        if m & 0x80 != 0 {
            let e = t.entries[i].as_ref().unwrap();
            e.key().dig(&mut f);
            e.value().dig(&mut f);
        }
    }
    f.0
}

fn ht_rust_run<K, V>(keys: &[K], ops: &[i32], args: &[i64]) -> (Vec<u64>, Vec<u64>)
where
    K: highs_rust::util::highs_hash::HashKey + DigestKey,
    V: DigestVal + Default + std::ops::AddAssign,
{
    let mut t: HighsHashTable<K, V> = HighsHashTable::new();
    let mut res = vec![0u64; ops.len()];
    let mut dig = vec![0u64; ops.len()];
    for i in 0..ops.len() {
        let (a0, a1) = (args[2 * i], args[2 * i + 1]);
        let r: u64 = match ops[i] {
            0 => t.insert(keys[a0 as usize].clone(), V::from_arg(a1)) as u64,
            1 => {
                let v = t.get_or_insert(&keys[a0 as usize]);
                *v += V::from_arg(a1);
                v.bits()
            }
            2 => match t.find(&keys[a0 as usize]) {
                Some(v) => v.bits(),
                None => u64::MAX,
            },
            3 => t.erase(&keys[a0 as usize]) as u64,
            4 => {
                t.clear();
                0
            }
            5 => {
                t = HighsHashTable::with_capacity(a0 as u64);
                0
            }
            6 => {
                t = t.clone();
                0
            }
            _ => unreachable!(),
        };
        res[i] = r;
        dig[i] = ht_digest(&t);
    }
    (res, dig)
}

fn ht_set_rust_run(keys: &[HighsInt], ops: &[i32], args: &[i64]) -> (Vec<u64>, Vec<u64>) {
    let mut t: HighsHashTable<HighsInt, ()> = HighsHashTable::new();
    let mut res = vec![0u64; ops.len()];
    let mut dig = vec![0u64; ops.len()];
    for i in 0..ops.len() {
        let a0 = args[2 * i];
        let r: u64 = match ops[i] {
            0 | 1 => t.insert_key(keys[a0 as usize]) as u64,
            2 => t.contains(&keys[a0 as usize]) as u64,
            3 => t.erase(&keys[a0 as usize]) as u64,
            4 => {
                t.clear();
                0
            }
            5 => {
                t = HighsHashTable::with_capacity(a0 as u64);
                0
            }
            6 => {
                t = t.clone();
                0
            }
            _ => unreachable!(),
        };
        res[i] = r;
        dig[i] = ht_digest(&t);
    }
    (res, dig)
}

/// Keys whose hashes share their top 7 bits, so that in a 128-slot table
/// they all want the same slot (long probe chains, displacement limit).
fn clustered_keys(g: &mut Gen, count: usize) -> Vec<HighsInt> {
    let target = (H::hash(&(g.u32() as HighsInt)) >> 57) as u64;
    let mut out = Vec::new();
    let mut k: HighsInt = g.below(1000) as HighsInt;
    while out.len() < count {
        if H::hash(&k) >> 57 == target {
            out.push(k);
        }
        k += 1;
    }
    out
}

fn ht_program(g: &mut Gen, nkeys: usize, len: usize, set: bool) -> (Vec<i32>, Vec<i64>) {
    let mut ops = Vec::with_capacity(len);
    let mut args = Vec::with_capacity(2 * len);
    if g.coin(40) {
        // fill with every key, then drain in random order: crosses every
        // growth and shrink threshold
        let mut order: Vec<i64> = (0..nkeys as i64).collect();
        for k in (1..order.len()).rev() {
            let j = g.below(k as u64 + 1) as usize;
            order.swap(k, j);
        }
        for &k in &order {
            ops.push(if set { 0 } else { [0, 1][g.below(2) as usize] });
            args.push(k);
            args.push(g.range_i64(-1000, 1000));
        }
        for k in (1..order.len()).rev() {
            let j = g.below(k as u64 + 1) as usize;
            order.swap(k, j);
        }
        for &k in &order {
            ops.push(3);
            args.push(k);
            args.push(0);
        }
        return (ops, args);
    }
    // phases: growing, mixed, shrinking
    for i in 0..len {
        let phase = i * 3 / len;
        let r = g.below(1000);
        let op = if r < 2 {
            4
        } else if r < 4 {
            5
        } else if r < 6 {
            6
        } else {
            match phase {
                0 => [0, 0, 1, 1, 2][g.below(5) as usize],
                1 => [0, 1, 2, 3][g.below(4) as usize],
                _ => [3, 3, 3, 2, 0][g.below(5) as usize],
            }
        };
        let op = if set && op == 1 { 0 } else { op };
        ops.push(op);
        let a0 = if op == 5 { g.below(5000) as i64 } else { g.below(nkeys as u64) as i64 };
        args.push(a0);
        args.push(g.range_i64(-1000, 1000));
    }
    (ops, args)
}

fn flat_pool(keys: &[Vec<HighsInt>]) -> (Vec<HighsInt>, Vec<i64>) {
    let mut flat = Vec::new();
    let mut off = vec![0i64];
    for k in keys {
        flat.extend_from_slice(k);
        off.push(flat.len() as i64);
    }
    if flat.is_empty() {
        flat.push(0);
    }
    (flat, off)
}

#[test]
fn hash_table_programs_match_including_slot_layout() {
    let mut g = Gen::new(210);
    let mut t = Tally::default();
    for prog in 0..n(60) {
        let kind = (prog % 4) as i32;
        let len0 = 200 + g.below(4000) as usize;
        let (mut ops, mut args) = ht_program(&mut g, 400, len0, kind == 2);
        let len = ops.len();
        if kind == 3 {
            // Hazard H19: for entries that are not trivially copyable
            // (vector keys) the original's copy constructor copy-assigns into
            // uninitialised slots and erase() move-assigns into a destroyed
            // entry (a double free). Both are undefined: out of domain.
            for o in ops.iter_mut() {
                if *o == 6 || *o == 3 {
                    *o = 2;
                }
            }
        }
        // key pools
        let (pool, ckeys): (Vec<Vec<HighsInt>>, Vec<HighsInt>) = match kind {
            0 | 2 => {
                let mut ks: Vec<HighsInt> = if g.coin(50) {
                    clustered_keys(&mut g, 400)
                } else {
                    (0..400).map(|_| g.range_i64(-300, 3000) as HighsInt).collect()
                };
                ks.truncate(400);
                (ks.iter().map(|&k| vec![k]).collect(), ks)
            }
            1 => {
                let ks: Vec<Vec<HighsInt>> =
                    (0..400).map(|_| vec![g.range_i64(0, 40) as HighsInt, g.range_i64(-5, 40) as HighsInt]).collect();
                (ks, vec![])
            }
            _ => {
                let ks: Vec<Vec<HighsInt>> =
                    (0..400).map(|_| (0..g.below(12)).map(|_| g.range_i64(0, 6) as HighsInt).collect()).collect();
                (ks, vec![])
            }
        };
        if kind == 1 {
            for i in 0..len {
                args[2 * i + 1] = ((args[2 * i + 1] as f64) * 0.37).to_bits() as i64;
            }
        }
        let (flat, off) = flat_pool(&pool);
        let mut cres = vec![0u64; len];
        let mut cdig = vec![0u64; len];
        unsafe {
            f2::oracle_ht_run(kind, ops.as_ptr(), args.as_ptr(), len, flat.as_ptr(), off.as_ptr(), cres.as_mut_ptr(), cdig.as_mut_ptr())
        };
        let (rres, rdig) = match kind {
            0 => ht_rust_run::<HighsInt, HighsInt>(&ckeys, &ops, &args),
            1 => {
                let keys: Vec<CxxPair<HighsInt, HighsInt>> = pool.iter().map(|k| CxxPair::new(k[0], k[1])).collect();
                ht_rust_run::<CxxPair<HighsInt, HighsInt>, f64>(&keys, &ops, &args)
            }
            2 => ht_set_rust_run(&ckeys, &ops, &args),
            _ => ht_rust_run::<Vec<HighsInt>, HighsInt>(&pool, &ops, &args),
        };
        for i in 0..len {
            assert_eq!(cres[i], rres[i], "program {prog} kind {kind} step {i} op {}: result", ops[i]);
            assert_eq!(cdig[i], rdig[i], "program {prog} kind {kind} step {i} op {}: table state", ops[i]);
        }
        t.cases += len as u64;
    }
    t.report("HighsHashTable operations (state compared after each)");
}

// ---------------------------------------------------------------------------
// sorting
// ---------------------------------------------------------------------------

fn pattern_keys(g: &mut Gen, len: usize) -> Vec<i64> {
    let dup = 1 + g.below(len as u64 + 1) as i64;
    match g.below(9) {
        0 => (0..len).map(|_| g.range_i64(0, dup)).collect(),
        1 => (0..len as i64).collect(),
        2 => (0..len as i64).rev().collect(),
        3 => (0..len as i64).map(|i| i % (dup.max(2))).collect(),
        4 => (0..len as i64).map(|i| if (i as usize) < len / 2 { i } else { len as i64 - i }).collect(),
        5 => vec![7; len],
        6 => {
            let mut v: Vec<i64> = (0..len as i64).collect();
            for _ in 0..(len / 20 + 1) {
                if len > 1 {
                    let a = g.below(len as u64) as usize;
                    let b = g.below(len as u64) as usize;
                    v.swap(a, b);
                }
            }
            v
        }
        7 => (0..len).map(|_| g.range_i64(0, 3)).collect(),
        _ => (0..len).map(|_| g.u64() as i64 >> 40).collect(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Kt {
    key: i64,
    tag: i64,
}

#[test]
fn pdqsort_and_heaps_match_with_ties() {
    let mut g = Gen::new(220);
    let mut t = Tally::default();
    for _ in 0..n(3_000) {
        let len = match g.below(4) {
            0 => g.below(30) as usize,
            1 => g.below(200) as usize,
            2 => g.below(3000) as usize,
            _ => 120 + g.below(20) as usize,
        };
        let keys = pattern_keys(&mut g, len);
        let tags: Vec<i64> = (0..len as i64).collect();
        for mode in [0, 1, 4, 5, 6] {
            let mut ck = keys.clone();
            let mut ct = tags.clone();
            unsafe { f2::oracle_sort_kt(mode, ck.as_mut_ptr(), ct.as_mut_ptr(), len) };
            let mut v: Vec<Kt> = keys.iter().zip(&tags).map(|(&k, &t)| Kt { key: k, tag: t }).collect();
            let mut less = |a: &Kt, b: &Kt| a.key < b.key;
            match mode {
                0 => pdqsort::pdqsort(&mut v, less),
                1 => pdqsort::pdqsort_branchless(&mut v, less),
                4 => {
                    heap::make_heap(&mut v, &mut less);
                    heap::sort_heap(&mut v, &mut less);
                }
                5 => {
                    for i in 1..=len {
                        heap::push_heap(&mut v[..i], &mut less);
                    }
                    let mut i = len;
                    while i > 1 {
                        heap::pop_heap(&mut v[..i], &mut less);
                        i -= 1;
                    }
                }
                _ => heap::make_heap(&mut v, &mut less),
            }
            let rk: Vec<i64> = v.iter().map(|x| x.key).collect();
            let rt: Vec<i64> = v.iter().map(|x| x.tag).collect();
            assert_eq!(ck, rk, "mode {mode} len {len}: keys");
            assert_eq!(ct, rt, "mode {mode} len {len}: order of equal keys");
            t.cases += 1;
        }
        // default comparators on arithmetic types (branchless path)
        let mut ci: Vec<HighsInt> = keys.iter().map(|&k| k as HighsInt).collect();
        let mut ri = ci.clone();
        unsafe { f2::oracle_pdqsort_highsint(ci.as_mut_ptr(), len) };
        pdqsort::pdqsort_less(&mut ri);
        assert_eq!(ci, ri);
        // doubles with signed zeros: equal under <, distinguishable bits
        let d: Vec<f64> = keys.iter().map(|&k| if k % 5 == 0 { if g.coin(50) { -0.0 } else { 0.0 } } else { k as f64 * 0.5 }).collect();
        let (mut cg, mut rg) = (d.clone(), d.clone());
        unsafe { f2::oracle_pdqsort_double_greater(cg.as_mut_ptr(), len) };
        pdqsort::pdqsort_greater(&mut rg);
        assert!(cg.iter().zip(&rg).all(|(a, b)| a.to_bits() == b.to_bits()), "pdqsort greater<double>");
        let (mut cl, mut rl) = (d.clone(), d);
        unsafe { f2::oracle_pdqsort_double_less(cl.as_mut_ptr(), len) };
        pdqsort::pdqsort_less(&mut rl);
        assert!(cl.iter().zip(&rl).all(|(a, b)| a.to_bits() == b.to_bits()), "pdqsort less<double>");
        // std::partition
        let pivot = g.range_i64(-1, len as i64 + 1);
        let (mut pk, mut pt) = (keys.clone(), tags.clone());
        let cp = unsafe { f2::oracle_std_partition_kt(pk.as_mut_ptr(), pt.as_mut_ptr(), len, pivot) };
        let mut v: Vec<Kt> = keys.iter().zip(&tags).map(|(&k, &t)| Kt { key: k, tag: t }).collect();
        let rp = algo::partition(&mut v, |x| x.key < pivot);
        assert_eq!(cp, rp, "partition point");
        assert_eq!(pt, v.iter().map(|x| x.tag).collect::<Vec<_>>(), "partition order");
        t.cases += 4;
    }
    t.report("pdqsort (branching/branchless), heap algorithms, std::partition");
}

#[test]
fn highs_sort_functions_match() {
    let mut g = Gen::new(230);
    let mut t = Tally::default();
    for _ in 0..n(5_000) {
        let len = g.below(300) as usize;
        let nn = len as HighsInt;
        let keys = pattern_keys(&mut g, len);
        // 1-based arrays
        let mut v: Vec<HighsInt> = std::iter::once(0).chain(keys.iter().map(|&k| k as HighsInt)).collect();
        let mut ix: Vec<HighsInt> = (0..=nn).collect();
        let (mut cv, mut cix) = (v.clone(), ix.clone());
        unsafe { f2::oracle_maxheapsort_int(cv.as_mut_ptr(), nn) };
        let mut rv = v.clone();
        hs::maxheapsort(&mut rv, nn);
        assert_eq!(cv, rv, "maxheapsort(int)");
        cv = v.clone();
        unsafe { f2::oracle_maxheapsort_int_ix(cv.as_mut_ptr(), cix.as_mut_ptr(), nn) };
        hs::maxheapsort_ix(&mut v, &mut ix, nn);
        assert_eq!((cv, cix), (v, ix), "maxheapsort(int, ix)");
        let mut dv: Vec<f64> = std::iter::once(0.0).chain(keys.iter().map(|&k| k as f64 * 0.25 - 3.0)).collect();
        let mut dix: Vec<HighsInt> = (0..=nn).collect();
        let (mut cdv, mut cdix) = (dv.clone(), dix.clone());
        unsafe { f2::oracle_maxheapsort_double_ix(cdv.as_mut_ptr(), cdix.as_mut_ptr(), nn) };
        hs::maxheapsort_ix(&mut dv, &mut dix, nn);
        assert!(cdv.iter().zip(&dv).all(|(a, b)| same(*a, *b)) && cdix == dix, "maxheapsort(double, ix)");
        // decreasing heap of capacity mx_n
        let mx_n = 1 + g.below(40) as HighsInt;
        let vals: Vec<f64> = (0..len).map(|_| (g.range_i64(-50, 50) as f64) * 0.5).collect();
        let ixs: Vec<HighsInt> = (0..nn).collect();
        let sort = g.coin(70) as i32;
        let mut chv = vec![0.0f64; (mx_n + 1) as usize];
        let mut chi = vec![0 as HighsInt; (mx_n + 1) as usize];
        let cn = unsafe { f2::oracle_decreasing_heap(vals.as_ptr(), ixs.as_ptr(), nn, mx_n, chv.as_mut_ptr(), chi.as_mut_ptr(), sort) };
        let mut rhv = vec![0.0f64; (mx_n + 1) as usize];
        let mut rhi = vec![0 as HighsInt; (mx_n + 1) as usize];
        let mut rn: HighsInt = 0;
        for i in 0..len {
            hs::add_to_decreasing_heap(&mut rn, mx_n, &mut rhv, &mut rhi, vals[i], ixs[i]);
        }
        if sort != 0 {
            hs::sort_decreasing_heap(rn, &mut rhv, &mut rhi);
        }
        assert_eq!(cn, rn);
        assert!(chv.iter().zip(&rhv).all(|(a, b)| same(*a, *b)) && chi == rhi, "decreasing heap");
        // sortDecreasingHeap on unordered data (heap_ix[0] != 1)
        let mut uv: Vec<f64> = std::iter::once(0.0).chain(vals.iter().copied()).collect();
        let mut ui: Vec<HighsInt> = std::iter::once(0).chain(ixs.iter().copied()).collect();
        let (mut cuv, mut cui) = (uv.clone(), ui.clone());
        unsafe { f2::oracle_sort_decreasing_heap_raw(nn, cuv.as_mut_ptr(), cui.as_mut_ptr(), nn + 1) };
        hs::sort_decreasing_heap(nn, &mut uv, &mut ui);
        assert!(cuv.iter().zip(&uv).all(|(a, b)| same(*a, *b)) && cui == ui, "sortDecreasingHeap unordered");
        // increasingSetOk
        let mut set: Vec<HighsInt> = keys.iter().map(|&k| k as HighsInt).collect();
        if g.coin(50) {
            set.sort();
        }
        let (lo, up) = (g.range_i64(-5, 20) as HighsInt, g.range_i64(-5, 3000) as HighsInt);
        for strict in [0, 1] {
            let c = unsafe { f2::oracle_increasing_set_ok_int(set.as_ptr(), nn, lo, up, strict) } != 0;
            assert_eq!(c, hs::increasing_set_ok_int(&set, lo, up, strict != 0));
            let ds: Vec<f64> = set.iter().map(|&x| x as f64 * 0.1).collect();
            let (dlo, dup) = (lo as f64 * 0.1 * if g.coin(30) { 0.0 } else { 1.0 }, up as f64 * 0.1);
            let c = unsafe { f2::oracle_increasing_set_ok_double(ds.as_ptr(), nn, dlo, dup, strict) } != 0;
            assert_eq!(c, hs::increasing_set_ok_f64(&ds, dlo, dup, strict != 0));
        }
        // sortSetData
        let d0: Vec<f64> = (0..len).map(|i| i as f64 + 0.5).collect();
        let d1: Vec<f64> = (0..len).map(|i| -(i as f64)).collect();
        let (mut cs0, mut cs1) = (vec![0.0; len], vec![0.0; len]);
        let mut cset = set.clone();
        unsafe { f2::oracle_sort_set_data(nn, cset.as_mut_ptr(), d0.as_ptr(), d1.as_ptr(), cs0.as_mut_ptr(), cs1.as_mut_ptr()) };
        let (mut rs0, mut rs1) = (vec![0.0; len], vec![0.0; len]);
        let mut rset = set.clone();
        hs::sort_set_data(nn, &mut rset, Some(&d0), Some(&d1), None, Some(&mut rs0), Some(&mut rs1), None);
        assert_eq!((cset, cs0, cs1), (rset, rs0, rs1), "sortSetData");
        t.cases += 9;
    }
    t.report("HighsSort (maxheapsort, decreasing heap, increasingSetOk, sortSetData)");
}

// ---------------------------------------------------------------------------
// HSet, HighsDisjointSets, HighsDataStack, HighsSparseVectorSum
// ---------------------------------------------------------------------------

#[test]
fn hset_programs_match() {
    let mut g = Gen::new(240);
    let mut t = Tally::default();
    for _ in 0..n(400) {
        let len = 50 + g.below(500) as usize;
        let mut ops = Vec::new();
        let mut a = Vec::new();
        let mut b = Vec::new();
        for i in 0..len {
            // the first operation is a valid setup: before any setup, HSet's
            // max_entry_ is uninitialised and in() reads out of bounds
            let op = if i == 0 { 0 } else { [1, 1, 1, 2, 2, 3, 0][g.below(7) as usize] };
            let op = if op == 3 && !g.coin(10) { 1 } else { op };
            ops.push(op);
            a.push(if i == 0 { g.range_i64(1, 20) as HighsInt } else if op == 0 { g.range_i64(-1, 20) as HighsInt } else { g.range_i64(-2, 68) as HighsInt });
            b.push(if i == 0 { g.range_i64(0, 40) as HighsInt } else { g.range_i64(-1, 40) as HighsInt });
        }
        let mut cres = vec![0u64; len];
        let mut cdig = vec![0u64; len];
        unsafe { f2::oracle_hset_run(ops.as_ptr(), a.as_ptr(), b.as_ptr(), len, cres.as_mut_ptr(), cdig.as_mut_ptr()) };
        let mut s = HSet::new();
        for i in 0..len {
            let r = match ops[i] {
                0 => s.setup_default(a[i], b[i]) as u64,
                1 => s.add(a[i]) as u64,
                2 => s.remove(a[i]) as u64,
                _ => {
                    s.clear();
                    0
                }
            };
            let mut f = Fnv::default();
            f.i64(s.count() as i64);
            f.u64(s.entry().len() as u64);
            for k in 0..s.count() as usize {
                f.i64(s.entry()[k] as i64);
            }
            for k in -1..70 {
                f.u64(s.contains(k) as u64);
            }
            assert_eq!((cres[i], cdig[i]), (r, f.0), "HSet step {i} op {}", ops[i]);
            t.cases += 1;
        }
    }
    t.report("HSet operations");
}

fn ds_digest<const M: bool>(s: &HighsDisjointSets<M>) -> u64 {
    let mut f = Fnv::default();
    f.u64(s.raw_sets().len() as u64);
    for &x in s.raw_sets() {
        f.i64(x as i64);
    }
    for &x in s.raw_sizes() {
        f.i64(x as i64);
    }
    f.0
}

#[test]
fn disjoint_sets_programs_match() {
    let mut g = Gen::new(250);
    let mut t = Tally::default();
    for prog in 0..n(400) {
        let minimal = (prog % 2) as i32;
        let len = 50 + g.below(800) as usize;
        let size = 1 + g.below(120) as HighsInt;
        let mut ops = vec![0i32];
        let mut a = vec![size];
        let mut b = vec![0 as HighsInt];
        for _ in 1..len {
            let op = [1, 2, 2, 2, 3][g.below(5) as usize];
            ops.push(op);
            a.push(g.below(size as u64) as HighsInt);
            b.push(g.below(size as u64) as HighsInt);
        }
        let mut cres = vec![0u64; len];
        let mut cdig = vec![0u64; len];
        unsafe { f2::oracle_disjoint_run(minimal, ops.as_ptr(), a.as_ptr(), b.as_ptr(), len, cres.as_mut_ptr(), cdig.as_mut_ptr()) };
        let mut s0 = HighsDisjointSets::<false>::default();
        let mut s1 = HighsDisjointSets::<true>::default();
        for i in 0..len {
            macro_rules! step {
                ($s:expr) => {{
                    let r = match ops[i] {
                        0 => {
                            $s.reset(a[i]);
                            0
                        }
                        1 => $s.get_set(a[i]) as u64,
                        2 => {
                            $s.merge(a[i], b[i]);
                            0
                        }
                        _ => {
                            let r = $s.get_set(a[i]);
                            $s.get_set_size(r) as u64
                        }
                    };
                    (r, ds_digest(&$s))
                }};
            }
            let got = if minimal != 0 { step!(s1) } else { step!(s0) };
            assert_eq!((cres[i], cdig[i]), got, "disjoint sets (minimal={minimal}) step {i}");
            t.cases += 1;
        }
    }
    t.report("HighsDisjointSets operations");
}

#[test]
fn data_stack_programs_match() {
    let mut g = Gen::new(260);
    let mut t = Tally::default();
    for _ in 0..n(500) {
        // push a random sequence, reset, pop it back in reverse with types
        let pushes = g.below(60) as usize;
        let vecs: Vec<Vec<HighsInt>> = (0..pushes).map(|_| (0..g.below(6)).map(|_| g.range_i64(-9, 9) as HighsInt).collect()).collect();
        let (vflat, voff) = flat_pool(&vecs);
        let mut ops = Vec::new();
        let mut args = Vec::new();
        let mut kinds = Vec::new();
        for (i, _) in vecs.iter().enumerate() {
            let k = g.below(3) as i32;
            kinds.push(k);
            ops.push(k);
            args.push(match k {
                0 => g.range_i64(-1 << 30, 1 << 30),
                1 => g.f64_mix().to_bits() as i64,
                _ => i as i64,
            });
        }
        ops.push(3);
        args.push(0);
        for &k in kinds.iter().rev() {
            ops.push(k + 4);
            args.push(0);
        }
        let len = ops.len();
        let mut cres = vec![0u64; len];
        let mut csz = vec![0u64; len];
        unsafe { f2::oracle_datastack_run(ops.as_ptr(), args.as_ptr(), vflat.as_ptr(), voff.as_ptr(), len, cres.as_mut_ptr(), csz.as_mut_ptr()) };
        let mut s = HighsDataStack::new();
        s.reset_position();
        for i in 0..len {
            let r = match ops[i] {
                0 => {
                    s.push(&(args[i] as HighsInt));
                    0
                }
                1 => {
                    s.push(&f64::from_bits(args[i] as u64));
                    0
                }
                2 => {
                    s.push_vec(&vecs[args[i] as usize]);
                    0
                }
                3 => {
                    s.reset_position();
                    0
                }
                4 => s.pop::<HighsInt>() as i64 as u64,
                5 => s.pop::<f64>().to_bits(),
                _ => {
                    let mut v: Vec<HighsInt> = Vec::new();
                    s.pop_vec(&mut v);
                    let mut f = Fnv::default();
                    f.u64(v.len() as u64);
                    for &x in &v {
                        f.i64(x as i64);
                    }
                    f.0
                }
            };
            assert_eq!((cres[i], csz[i]), (r, s.get_current_data_size() as u64), "data stack step {i}");
            t.cases += 1;
        }
    }
    t.report("HighsDataStack push/pop");
}

#[test]
fn sparse_vector_sum_programs_match() {
    let mut g = Gen::new(270);
    let mut t = Tally::default();
    for _ in 0..n(400) {
        let dim = 1 + g.below(60) as HighsInt;
        let len = 20 + g.below(400) as usize;
        let mut ops = vec![0i32];
        let mut a = vec![dim];
        let mut d = vec![0.0f64];
        let mut d2 = vec![0.0f64];
        for _ in 1..len {
            let op = [1, 1, 1, 2, 2, 3, 4, 5][g.below(8) as usize];
            let op = if op == 3 && !g.coin(20) { 1 } else { op };
            ops.push(op);
            a.push(g.below(dim as u64) as HighsInt);
            // values that often cancel exactly
            let v = [1.0, -1.0, 0.1, -0.1, 3.0, 1e-17, -1e-17][g.below(7) as usize] * if g.coin(20) { g.f64_wide() } else { 1.0 };
            d.push(if op == 5 { [0.0, 1e-12, 0.5, 2.0][g.below(4) as usize] } else { v });
            d2.push(v * 1e-17);
        }
        let mut cres = vec![0u64; len];
        let mut cdig = vec![0u64; len];
        unsafe { f2::oracle_svs_run(ops.as_ptr(), a.as_ptr(), d.as_ptr(), d2.as_ptr(), len, cres.as_mut_ptr(), cdig.as_mut_ptr()) };
        let mut s = HighsSparseVectorSum::default();
        for i in 0..len {
            let r = match ops[i] {
                0 => {
                    s.set_dimension(a[i]);
                    0
                }
                1 => {
                    s.add(a[i], d[i]);
                    0
                }
                2 => {
                    s.add_cd(a[i], HighsCDouble::new(d[i]) + d2[i]);
                    0
                }
                3 => {
                    s.clear();
                    0
                }
                4 => {
                    let p = a[i];
                    s.partition(|&x| x < p) as u64
                }
                _ => {
                    let tol = d[i];
                    s.cleanup(|_, val| val.abs() <= tol);
                    0
                }
            };
            let mut f = Fnv::default();
            f.u64(s.values.len() as u64);
            for v in &s.values {
                let (hi, lo) = v.raw_parts();
                f.f64(hi);
                f.f64(lo);
            }
            f.u64(s.nonzeroinds.len() as u64);
            for &x in &s.nonzeroinds {
                f.i64(x as i64);
            }
            assert_eq!((cres[i], cdig[i]), (r, f.0), "sparse vector sum step {i} op {}", ops[i]);
            t.cases += 1;
        }
    }
    t.report("HighsSparseVectorSum operations");
}

// ---------------------------------------------------------------------------
// splay trees, red-black trees, matrix slices
// ---------------------------------------------------------------------------

struct SplayArrays<'a> {
    keys: &'a [HighsInt],
    left: Vec<HighsInt>,
    right: Vec<HighsInt>,
}
impl SplayNodes for SplayArrays<'_> {
    type Key = HighsInt;
    fn left(&mut self, n: HighsInt) -> &mut HighsInt {
        &mut self.left[n as usize]
    }
    fn right(&mut self, n: HighsInt) -> &mut HighsInt {
        &mut self.right[n as usize]
    }
    fn key(&self, n: HighsInt) -> HighsInt {
        self.keys[n as usize]
    }
}

#[test]
fn splay_tree_programs_match() {
    let mut g = Gen::new(280);
    let mut t = Tally::default();
    for _ in 0..n(600) {
        let num = 1 + g.below(150) as usize;
        // keys must be unique: highs_splay_link asserts it, and with equal
        // keys highs_splay_unlink can miss the node (it only searches right)
        let dupkeys = false;
        let keys: Vec<HighsInt> = (0..num)
            .map(|i| if dupkeys { g.below((num / 3 + 1) as u64) as HighsInt } else { (i as HighsInt) * 3 + 1 })
            .collect();
        let mut keys = keys;
        if !dupkeys {
            g.below(1);
            let mut r = highs_rust::util::highs_random::HighsRandom::new(g.u32() as _);
            r.shuffle(&mut keys);
        }
        // program: link nodes in random order, interleaved with splays and
        // unlinks of linked nodes
        let mut linked = vec![false; num];
        let mut ops = Vec::new();
        let mut a = Vec::new();
        for _ in 0..(3 * num) {
            let r = g.below(10);
            if r < 5 {
                let cand: Vec<usize> = (0..num).filter(|&k| !linked[k]).collect();
                if cand.is_empty() {
                    continue;
                }
                let k = cand[g.below(cand.len() as u64) as usize];
                linked[k] = true;
                ops.push(0);
                a.push(k as HighsInt);
            } else if r < 8 {
                let cand: Vec<usize> = (0..num).filter(|&k| linked[k]).collect();
                if cand.is_empty() {
                    continue;
                }
                let k = cand[g.below(cand.len() as u64) as usize];
                linked[k] = false;
                ops.push(1);
                a.push(k as HighsInt);
            } else {
                if !linked.iter().any(|&x| x) {
                    continue;
                }
                ops.push(2);
                a.push(g.range_i64(-1, 3 * num as i64 + 2) as HighsInt);
            }
        }
        let len = ops.len();
        let mut cdig = vec![0u64; len];
        unsafe { f2::oracle_splay_run(keys.as_ptr(), num as HighsInt, ops.as_ptr(), a.as_ptr(), len, cdig.as_mut_ptr()) };
        let mut arr = SplayArrays { keys: &keys, left: vec![-1; num], right: vec![-1; num] };
        let mut root: HighsInt = -1;
        for i in 0..len {
            match ops[i] {
                0 => splay::highs_splay_link(a[i], &mut root, &mut arr),
                1 => splay::highs_splay_unlink(a[i], &mut root, &mut arr),
                _ => root = splay::highs_splay(a[i], root, &mut arr),
            }
            let mut f = Fnv::default();
            f.i64(root as i64);
            for k in 0..num {
                f.i64(arr.left[k] as i64);
                f.i64(arr.right[k] as i64);
            }
            assert_eq!(cdig[i], f.0, "splay step {i} op {} node {}", ops[i], a[i]);
            t.cases += 1;
        }
    }
    t.report("highs_splay / link / unlink");
}

struct TestRb {
    keys: Vec<(f64, HighsInt)>,
    links: Vec<RbTreeLinks>,
    root: HighsInt,
    first: Option<HighsInt>,
}
impl RbTreeImpl for TestRb {
    type Key = (f64, HighsInt);
    fn links(&self, n: HighsInt) -> &RbTreeLinks {
        &self.links[n as usize]
    }
    fn links_mut(&mut self, n: HighsInt) -> &mut RbTreeLinks {
        &mut self.links[n as usize]
    }
    fn key(&self, n: HighsInt) -> (f64, HighsInt) {
        self.keys[n as usize]
    }
    fn root(&self) -> HighsInt {
        self.root
    }
    fn set_root(&mut self, r: HighsInt) {
        self.root = r;
    }
    fn cached_first(&mut self) -> Option<&mut HighsInt> {
        self.first.as_mut()
    }
}

#[test]
fn red_black_tree_programs_match() {
    let mut g = Gen::new(290);
    let mut t = Tally::default();
    for prog in 0..n(500) {
        let cached = (prog % 2) as i32;
        let num = 1 + g.below(200) as usize;
        let keys: Vec<f64> = (0..num).map(|_| g.range_i64(0, (num / 2 + 2) as i64) as f64 * 0.5).collect();
        let ties: Vec<HighsInt> = (0..num as HighsInt).collect();
        let mut linked = vec![false; num];
        let mut ops = Vec::new();
        let mut a = Vec::new();
        for _ in 0..(3 * num) {
            let r = g.below(12);
            if r < 6 {
                let cand: Vec<usize> = (0..num).filter(|&k| !linked[k]).collect();
                if cand.is_empty() {
                    continue;
                }
                let k = cand[g.below(cand.len() as u64) as usize];
                linked[k] = true;
                ops.push(0);
                a.push(k as HighsInt);
            } else if r < 9 {
                let cand: Vec<usize> = (0..num).filter(|&k| linked[k]).collect();
                if cand.is_empty() {
                    continue;
                }
                let k = cand[g.below(cand.len() as u64) as usize];
                linked[k] = false;
                ops.push(1);
                a.push(k as HighsInt);
            } else {
                ops.push(2 + g.below(3) as i32);
                a.push(g.below(num as u64) as HighsInt);
            }
        }
        let len = ops.len();
        let mut cres = vec![0u64; len];
        let mut cdig = vec![0u64; len];
        unsafe {
            f2::oracle_rbtree_run(cached, keys.as_ptr(), ties.as_ptr(), num as HighsInt, ops.as_ptr(), a.as_ptr(), len, cres.as_mut_ptr(), cdig.as_mut_ptr())
        };
        let mut tr = TestRb {
            keys: keys.iter().zip(&ties).map(|(&k, &t)| (k, t)).collect(),
            links: vec![RbTreeLinks { child: [-1, -1], parent_and_color: 0 }; num],
            root: -1,
            first: if cached != 0 { Some(-1) } else { None },
        };
        for i in 0..len {
            let r: u64 = match ops[i] {
                0 => {
                    rb::link(&mut tr, a[i]);
                    0
                }
                1 => {
                    rb::unlink(&mut tr, a[i]);
                    0
                }
                2 => {
                    let k = tr.keys[a[i] as usize];
                    let (node, found) = rb::find(&tr, &k);
                    (node as i64 as u64).wrapping_mul(2).wrapping_add(found as u64)
                }
                3 => {
                    let mut f = Fnv::default();
                    let mut x = if cached != 0 { tr.first.unwrap() } else { rb::first(&tr) };
                    while x != -1 {
                        f.i64(x as i64);
                        x = rb::successor(&tr, x);
                    }
                    f.0
                }
                _ => {
                    let mut f = Fnv::default();
                    let mut x = rb::last(&tr);
                    while x != -1 {
                        f.i64(x as i64);
                        x = rb::predecessor(&tr, x);
                    }
                    f.0
                }
            };
            let mut f = Fnv::default();
            f.i64(tr.root as i64);
            f.i64(tr.first.map(|x| x as i64).unwrap_or(-2));
            for l in &tr.links {
                f.i64(l.child[0] as i64);
                f.i64(l.child[1] as i64);
                f.u64(l.parent_and_color as u64);
            }
            assert_eq!((cres[i], cdig[i]), (r, f.0), "rb tree (cached={cached}) step {i} op {} node {}", ops[i], a[i]);
            t.cases += 1;
        }
    }
    t.report("RbTree / CacheMinRbTree link, unlink, find, iteration");
}

#[test]
fn matrix_slices_iterate_identically() {
    let mut g = Gen::new(300);
    let mut t = Tally::default();
    for _ in 0..n(2_000) {
        let num = 1 + g.below(80) as usize;
        let index: Vec<HighsInt> = (0..num).map(|_| g.below(num as u64) as HighsInt).collect();
        let value: Vec<f64> = (0..num).map(|_| g.f64_wide()).collect();
        // a random linked list, a random binary tree and a position list
        let mut perm: Vec<HighsInt> = (0..num as HighsInt).collect();
        let mut r = highs_rust::util::highs_random::HighsRandom::new(g.u32() as _);
        r.shuffle(&mut perm);
        let take = g.below(num as u64 + 1) as usize;
        let mut next = vec![-1 as HighsInt; num];
        for w in perm[..take].windows(2) {
            next[w[0] as usize] = w[1];
        }
        let head = if take > 0 { perm[0] } else { -1 };
        let mut left = vec![-1 as HighsInt; num];
        let mut right = vec![-1 as HighsInt; num];
        for k in 1..take {
            // attach perm[k] below a random earlier node with a free child
            loop {
                let p = perm[g.below(k as u64) as usize] as usize;
                if g.coin(50) {
                    if left[p] == -1 {
                        left[p] = perm[k];
                        break;
                    }
                } else if right[p] == -1 {
                    right[p] = perm[k];
                    break;
                }
            }
        }
        let positions: Vec<HighsInt> = perm[..take].to_vec();
        for kind in 0..6 {
            let mut cp = vec![0i64; num];
            let mut ci = vec![0i64; num];
            let mut cv = vec![0f64; num];
            let (aux1, aux2, arg) = match kind {
                0 | 1 => (&next, &next, take as HighsInt),
                2 => (&next, &next, head),
                3 | 4 => (&left, &right, head),
                _ => (&positions, &positions, take as HighsInt),
            };
            let aux1p = if aux1.is_empty() { std::ptr::null() } else { aux1.as_ptr() };
            let k = unsafe {
                f2::oracle_slice(kind, index.as_ptr(), value.as_ptr(), aux1p, aux2.as_ptr(), arg, cp.as_mut_ptr(), ci.as_mut_ptr(), cv.as_mut_ptr())
            };
            let got: Vec<ms::SliceNonzero> = match kind {
                0 => ms::CompressedSlice::new(&index, &value, arg).collect(),
                1 => ms::IndexedSlice::new(&index, &value, arg).collect(),
                2 => ms::TripletListSlice::new(&index, &value, &next, head).collect(),
                3 => ms::TripletTreeSlicePreOrder::new(&index, &value, &left, &right, head).collect(),
                4 => ms::TripletTreeSliceInOrder::new(&index, &value, &left, &right, head).collect(),
                _ => ms::TripletPositionSlice::new(&index, &value, &positions, arg).collect(),
            };
            assert_eq!(k, got.len(), "slice kind {kind}: length");
            for j in 0..k {
                assert_eq!((cp[j], ci[j]), (got[j].position as i64, got[j].index as i64), "slice kind {kind} entry {j}");
                assert!(same(cv[j], got[j].value));
            }
            t.cases += 1;
        }
    }
    t.report("matrix slices (6 storage formats)");
}

// ---------------------------------------------------------------------------
// HighsLinearSumBounds
// ---------------------------------------------------------------------------

#[test]
fn linear_sum_bounds_programs_match() {
    let mut g = Gen::new(310);
    let mut t = Tally::default();
    let bound = |g: &mut Gen| -> f64 {
        match g.below(8) {
            0 => f64::INFINITY,
            1 => f64::NEG_INFINITY,
            2 => 0.0,
            3 => g.range_i64(-10, 10) as f64,
            _ => g.f64_wide().clamp(-1e9, 1e9),
        }
    };
    for _ in 0..n(300) {
        let num_sums = 1 + g.below(12) as HighsInt;
        let num_vars = 1 + g.below(20) as HighsInt;
        let nv = num_vars as usize;
        let mut lb: Vec<f64> = (0..nv).map(|_| bound(&mut g)).collect();
        let mut ub: Vec<f64> = (0..nv).map(|_| bound(&mut g)).collect();
        let mut ilb: Vec<f64> = (0..nv).map(|_| bound(&mut g)).collect();
        let mut iub: Vec<f64> = (0..nv).map(|_| bound(&mut g)).collect();
        let mut ilbs: Vec<HighsInt> = (0..nv).map(|_| g.range_i64(-1, num_sums as i64) as HighsInt).collect();
        let mut iubs: Vec<HighsInt> = (0..nv).map(|_| g.range_i64(-1, num_sums as i64) as HighsInt).collect();
        let len = 20 + g.below(300) as usize;
        let mut iops = Vec::new();
        let mut dops = Vec::new();
        for _ in 0..len {
            let op = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 9, 10][g.below(15) as usize];
            let op = if op == 10 && !g.coin(20) { 7 } else { op };
            let coef = if g.coin(10) { 0.0 } else { g.range_i64(-20, 20) as f64 * 0.25 + if g.coin(30) { 1e-9 } else { 0.0 } };
            let coef = if coef == 0.0 && op < 2 { 1.5 } else { coef };
            iops.extend_from_slice(&[
                op,
                g.below(64) as i32,
                g.below(nv as u64) as i32,
                if g.coin(50) { -1 } else { g.below(nv as u64) as i32 },
                g.range_i64(-1, num_sums as i64) as i32,
            ]);
            let x = if op == 6 { [2.0, -1.0, -0.5, 3.0, 1e-3][g.below(5) as usize] } else { bound(&mut g) };
            dops.extend_from_slice(&[coef, x, if g.coin(30) { -f64::INFINITY } else { bound(&mut g) }]);
        }
        let mut cres = vec![0u64; 4 * len];
        let mut cdig = vec![0u64; len];
        unsafe {
            f2::oracle_lsb_run(
                num_sums,
                num_vars,
                lb.as_ptr(),
                ub.as_ptr(),
                ilb.as_ptr(),
                iub.as_ptr(),
                ilbs.as_ptr(),
                iubs.as_ptr(),
                iops.as_ptr(),
                dops.as_ptr(),
                len,
                cres.as_mut_ptr(),
                cdig.as_mut_ptr(),
            )
        };
        let mut s = HighsLinearSumBounds::default();
        s.set_num_sums(num_sums);
        let mut cur_sums = num_sums;
        for i in 0..len {
            let io = &iops[5 * i..5 * i + 5];
            let d = &dops[3 * i..3 * i + 3];
            let (op, sum, var, bv, src) = (io[0], (io[1] as HighsInt) % cur_sums, io[2] as HighsInt, io[3] as HighsInt, io[4] as HighsInt);
            let (coef, x, y) = (d[0], d[1], d[2]);
            let mut r = [0u64; 4];
            let v = var as usize;
            macro_rules! b {
                () => {
                    BoundArrays {
                        var_lower: &lb,
                        var_upper: &ub,
                        impl_var_lower: &ilb,
                        impl_var_upper: &iub,
                        impl_var_lower_source: &ilbs,
                        impl_var_upper_source: &iubs,
                    }
                };
            }
            match op {
                0 => s.add(&b!(), sum, var, coef),
                1 => s.remove(&b!(), sum, var, coef),
                2 => {
                    let old = ub[v];
                    ub[v] = x;
                    s.updated_var_upper(&b!(), sum, var, coef, old);
                }
                3 => {
                    let old = lb[v];
                    lb[v] = x;
                    s.updated_var_lower(&b!(), sum, var, coef, old);
                }
                4 => {
                    let (old, olds) = (iub[v], iubs[v]);
                    iub[v] = x;
                    iubs[v] = src;
                    s.updated_impl_var_upper(&b!(), sum, var, coef, old, olds);
                }
                5 => {
                    let (old, olds) = (ilb[v], ilbs[v]);
                    ilb[v] = x;
                    ilbs[v] = src;
                    s.updated_impl_var_lower(&b!(), sum, var, coef, old, olds);
                }
                6 => s.sum_scaled(sum, x),
                7 => {
                    r[0] = s.get_residual_sum_lower(&b!(), sum, var, coef, bv, x, y).to_bits();
                    r[1] = s.get_residual_sum_upper(&b!(), sum, var, coef, bv, x, y).to_bits();
                    r[2] = s.get_residual_sum_lower_orig(&b!(), sum, var, coef, bv, x, y).to_bits();
                    r[3] = s.get_residual_sum_upper_orig(&b!(), sum, var, coef, bv, x, y).to_bits();
                }
                8 => {
                    r[0] = s.get_sum_lower(sum, x).to_bits();
                    r[1] = s.get_sum_upper(sum, x).to_bits();
                    r[2] = s.get_sum_lower_orig(sum, HighsCDouble::new(x) + y).to_bits();
                    r[3] = s.get_sum_upper_orig(sum, x).to_bits();
                }
                9 => r[0] = s.impl_bnds_valid_after_coef_change(&b!(), sum, var, coef, x) as u64,
                _ => {
                    let mut k: HighsInt = 0;
                    let new_idx: Vec<HighsInt> = (0..cur_sums)
                        .map(|j| {
                            if j % 3 == 2 && cur_sums > 3 {
                                -1
                            } else {
                                k += 1;
                                k - 1
                            }
                        })
                        .collect();
                    s.shrink(&new_idx, k);
                    cur_sums = k;
                }
            }
            let mut f = Fnv::default();
            f.i64(cur_sums as i64);
            for j in 0..cur_sums as usize {
                for c in [s.sum_lower[j], s.sum_upper[j], s.sum_lower_orig[j], s.sum_upper_orig[j]] {
                    let (hi, lo) = c.raw_parts();
                    f.f64(hi);
                    f.f64(lo);
                }
                f.i64(s.num_inf_sum_lower[j] as i64);
                f.i64(s.num_inf_sum_upper[j] as i64);
                f.i64(s.num_inf_sum_lower_orig[j] as i64);
                f.i64(s.num_inf_sum_upper_orig[j] as i64);
            }
            for k in 0..4 {
                let ok = cres[4 * i + k] == r[k] || (op >= 7 && op <= 8 && same(f64::from_bits(cres[4 * i + k]), f64::from_bits(r[k])));
                assert!(ok, "linear sum bounds step {i} op {op}: result {k}");
            }
            assert_eq!(cdig[i], f.0, "linear sum bounds step {i} op {op}: state");
            t.cases += 1;
        }
    }
    t.report("HighsLinearSumBounds operations");
}

// ---------------------------------------------------------------------------
// stringutil and HighsTimer
// ---------------------------------------------------------------------------

#[test]
fn stringutil_matches() {
    let mut g = Gen::new(320);
    let mut t = Tally::default();
    let alphabet: &[u8] = b" \t\n\r\x0b\x0cabcXYZ_-+.0129eE\xe9\xff";
    for _ in 0..n(100_000) {
        let len = g.below(24) as usize;
        let s: Vec<u8> = (0..len).map(|_| alphabet[g.below(alphabet.len() as u64) as usize]).collect();
        let nc = g.below(4) as usize;
        let chars: Vec<u8> = (0..nc).map(|_| alphabet[g.below(alphabet.len() as u64) as usize]).collect();
        let start = g.below(len as u64 + 2) as usize;
        let op = g.below(11) as i32;
        // first_word asserts a word exists after start
        if op == 5 && (start >= len || su::find_first_not_of(&s, b"\t\n\x0b\x0c\r ", start).is_none()) {
            continue;
        }
        if op == 9 && (s.contains(&0) || chars.contains(&0)) {
            continue;
        }
        let mut out = vec![0u8; 64];
        let k = unsafe {
            f2::oracle_stringutil(op, s.as_ptr() as *const _, len, chars.as_ptr() as *const _, nc, start, out.as_mut_ptr() as *mut _)
        };
        let c = out[..k].to_vec();
        let mut v = s.clone();
        let r: Vec<u8> = match op {
            0 => su::trim(&mut v, &chars).clone(),
            1 => su::ltrim(&mut v, &chars).clone(),
            2 => su::rtrim(&mut v, &chars).clone(),
            3 => {
                su::tolower(&mut v);
                v
            }
            4 => {
                su::toupper(&mut v);
                v
            }
            5 => su::first_word(&s, start),
            6 => su::first_word_end(&s, start).to_string().into_bytes(),
            7 => (if su::is_empty(&s, &chars) { "1" } else { "0" }).as_bytes().to_vec(),
            8 => (if su::is_end(&s, start, &chars) { "1" } else { "0" }).as_bytes().to_vec(),
            9 => (if su::is_substring_case(&s, &chars) { "1" } else { "0" }).as_bytes().to_vec(),
            _ => su::trim(&mut v, su::K_DEFAULT_NON_CHARS).clone(),
        };
        assert_eq!(c, r, "stringutil op {op} on {s:?} chars {chars:?} start {start}");
        t.cases += 1;
    }
    t.report("stringutil");
}

#[test]
fn timer_bookkeeping_and_reports_match() {
    let _lock = STDOUT_LOCK.lock().unwrap();
    let mut g = Gen::new(330);
    let mut t = Tally::default();
    let names = ["Build", "Solve phase 1", "A very long clock name exceeding", "x", "Dual simplex"];
    for _ in 0..n(300) {
        let len = 5 + g.below(40) as usize;
        let mut ops = Vec::new();
        let mut ia = Vec::new();
        let mut da = Vec::new();
        let mut strs: Vec<CString> = Vec::new();
        let mut lists: Vec<Vec<HighsInt>> = Vec::new();
        let mut num_clock: HighsInt = 4;
        for _ in 0..len {
            let op = [0, 0, 1, 1, 1, 1, 2, 3, 4, 5, 5, 6][g.below(12) as usize];
            ops.push(op);
            let list_ix = lists.len() as i64;
            match op {
                0 => num_clock += 1,
                3 => num_clock = 4,
                _ => {}
            }
            let clock = g.below(num_clock as u64) as i64;
            let list: Vec<HighsInt> = (0..g.below(num_clock as u64 + 1)).map(|_| g.below(num_clock as u64) as HighsInt).collect();
            lists.push(list);
            ia.extend_from_slice(&[if op == 5 { list_ix } else if op == 4 { g.below(2) as i64 } else { clock }, if op == 4 { g.below(2) as i64 } else { g.below(5) as i64 }, 0]);
            da.extend_from_slice(&[
                if op == 5 { [0.0, 3.5, 100.0][g.below(3) as usize] } else { (g.below(10_000) as f64) * 1e-3 },
                [0.0, 1.0, 5.0][g.below(3) as usize],
            ]);
            strs.push(CString::new(if op == 5 { "Grep".to_string() } else { names[g.below(names.len() as u64) as usize].to_string() }).unwrap());
        }
        let (lflat, loff) = flat_pool(&lists);
        let sptr: Vec<*const std::os::raw::c_char> = strs.iter().map(|s| s.as_ptr()).collect();
        let mut cdig = vec![0u64; len];
        let mut text = vec![0u8; 1 << 16];
        let mut tlen = 0usize;
        unsafe {
            f2::oracle_timer_run(
                ops.as_ptr(),
                ia.as_ptr(),
                da.as_ptr(),
                sptr.as_ptr(),
                lflat.as_ptr(),
                loff.as_ptr(),
                len,
                cdig.as_mut_ptr(),
                text.as_mut_ptr() as *mut _,
                text.len(),
                &mut tlen,
            )
        };
        let buf = std::rc::Rc::new(std::cell::RefCell::new(Vec::<u8>::new()));
        struct W(std::rc::Rc<std::cell::RefCell<Vec<u8>>>);
        impl std::io::Write for W {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.borrow_mut().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut tm = HighsTimer::new();
        tm.wall_clock = WallClock::Virtual(std::rc::Rc::new(std::cell::Cell::new(0.0)));
        tm.out = Some(Box::new(W(buf.clone())));
        for i in 0..len {
            match ops[i] {
                0 => {
                    tm.clock_def(strs[i].to_str().unwrap());
                }
                1 => tm.add(ia[3 * i] as HighsInt, ia[3 * i + 1] as HighsInt, da[2 * i]),
                2 => tm.zero_all_clocks(),
                3 => tm.reset_highs_timer(),
                4 => tm.set_printf_flag(ia[3 * i] != 0, ia[3 * i + 1] != 0),
                5 => {
                    let r = tm.report_on_tolerance(strs[i].to_str().unwrap(), &lists[ia[3 * i] as usize], da[2 * i], da[2 * i + 1]);
                    buf.borrow_mut().extend_from_slice(format!("[r={}]\n", r as i32).as_bytes());
                }
                _ => tm.write_all_clocks(),
            }
            let mut f = Fnv::default();
            f.i64(tm.num_clock as i64);
            f.u64(tm.clock_time.len() as u64);
            for &x in &tm.clock_time {
                f.f64(x);
            }
            for &x in &tm.clock_num_call {
                f.i64(x as i64);
            }
            for &x in &tm.clock_start {
                f.f64(x);
            }
            for s in &tm.clock_names {
                f.u64(s.len() as u64);
                f.bytes(s.as_bytes());
            }
            f.u64(tm.printf_flag as u64);
            f.i64(tm.presolve_clock as i64);
            f.i64(tm.solve_clock as i64);
            f.i64(tm.postsolve_clock as i64);
            assert_eq!(cdig[i], f.0, "timer step {i} op {}", ops[i]);
            t.cases += 1;
        }
        let ctext = &text[..tlen];
        let rtext = buf.borrow();
        assert_eq!(String::from_utf8_lossy(ctext), String::from_utf8_lossy(&rtext), "timer printed text");
    }
    t.report("HighsTimer bookkeeping and report text");
}
