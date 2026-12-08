//! The standardised genotype matrix X (samples x variants) as a linear operator on the stored
//! genotypes (2-bit codes or dosage bytes; see `store`), never stored as numbers. Each variant's
//! values are (dosage - 2p) / sd, with 0 for missing genotypes (i.e. mean imputation).
//!
//! Products are computed by tiles: a tile of genotypes (hundreds of samples x 128 variants) is
//! decoded into a small dense buffer and multiplied with the matching rows of the vectors by a
//! dense matrix product (faer, sequential within each task), so that each block of vectors is
//! read from memory once per tile of variants rather than once per variant.
//!
//! - X'W (phase 1) is parallel over chunks of variants; each task runs over all samples.
//! - X T (phase 2) is parallel over tiles of samples; each task runs over all variants.
//! - The fused product (X'W, X X'W), for the block Krylov method, runs both phases on blocks of
//!   variants (by default one block: all of them; see `GenOp::new`).
//!
//! With `Precision::Single`, tiles and vectors are f32 (twice the SIMD width, half the memory
//! traffic); each tile's product (a sum over at most 1024 samples or 128 variants) is added to an
//! f64 result, so long sums stay in f64. The solver works in f64 either way.

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use svd_core::LinOp;

use crate::store::{Kind, LEVEL_MISSING, LEVELS_PER_ALLELE, Store};

/// How variants are standardised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Stand {
    /// sd = sqrt(2p(1 - p)) (plink2, flashpca's default)
    Binom2,
    /// sd = sqrt(p(1 - p)) (flashpca's binom)
    Binom,
}

/// The precision of the tiles and vectors in the products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Precision {
    /// f32 tiles and vectors, each tile's product added to an f64 result
    Single,
    /// f64 throughout
    Double,
}

/// The element types of the tiles (f32 or f64).
trait Elem:
    faer::traits::ComplexField
    + Copy
    + Send
    + Sync
    + Default
    + std::ops::Mul<Output = Self>
    + std::ops::Add<Output = Self>
    + 'static
{
    fn of(x: f64) -> Self;
    fn of_u8(x: u8) -> Self;
    /// `x` as this type: borrowed for f64, converted in parallel for f32.
    fn slice(x: &[f64]) -> Cow<'_, [Self]>;
    fn f64(self) -> f64;
    /// Each variant's [a, b] (see `GenOp::tab`).
    fn tab<'b>(op: &'b GenOp) -> &'b [[Self; 2]];
    /// The dosages and presence flags of a byte's 4 genotype codes (see `code_tables`).
    fn code_tables() -> &'static ([[Self; 4]; 256], [[Self; 4]; 256]);
}

impl Elem for f64 {
    #[inline]
    fn of(x: f64) -> Self {
        x
    }
    #[inline]
    fn of_u8(x: u8) -> Self {
        x as f64
    }
    fn slice(x: &[f64]) -> Cow<'_, [f64]> {
        Cow::Borrowed(x)
    }
    #[inline]
    fn f64(self) -> f64 {
        self
    }
    fn tab<'b>(op: &'b GenOp) -> &'b [[f64; 2]] {
        &op.tab
    }
    fn code_tables() -> &'static ([[f64; 4]; 256], [[f64; 4]; 256]) {
        &CODE_TABLES_F64
    }
}

impl Elem for f32 {
    #[inline]
    fn of(x: f64) -> Self {
        x as f32
    }
    #[inline]
    fn of_u8(x: u8) -> Self {
        x as f32
    }
    fn slice(x: &[f64]) -> Cow<'_, [f32]> {
        Cow::Owned(
            x.par_iter()
                .with_min_len(1 << 16)
                .map(|&v| v as f32)
                .collect(),
        )
    }
    #[inline]
    fn f64(self) -> f64 {
        self as f64
    }
    fn tab<'b>(op: &'b GenOp) -> &'b [[f32; 2]] {
        &op.tab32
    }
    fn code_tables() -> &'static ([[f32; 4]; 256], [[f32; 4]; 256]) {
        &CODE_TABLES_F32
    }
}

/// For each byte of 2-bit codes (4 samples, the first in the low bits), the dosage of the counted
/// allele of each sample (code 00 -> 2, 10 -> 1, 11 -> 0; 01, missing -> 0) and whether it is
/// present (1) or missing (0), so a sample's standardised value is a * dosage + b * present.
macro_rules! code_tables {
    ($t:ty) => {{
        let mut d = [[0 as $t; 4]; 256];
        let mut m = [[0 as $t; 4]; 256];
        let mut b = 0;
        while b < 256 {
            let mut s = 0;
            while s < 4 {
                let c = (b >> (2 * s)) & 3;
                d[b][s] = [2.0, 0.0, 1.0, 0.0][c];
                m[b][s] = if c == 1 { 0.0 } else { 1.0 };
                s += 1;
            }
            b += 1;
        }
        (d, m)
    }};
}
static CODE_TABLES_F64: ([[f64; 4]; 256], [[f64; 4]; 256]) = code_tables!(f64);
static CODE_TABLES_F32: ([[f32; 4]; 256], [[f32; 4]; 256]) = code_tables!(f32);

pub struct GenOp<'a> {
    store: &'a Store,
    /// Per variant, [a, b] with standardised value = a * dosage + b for codes (dosage 0, 1, 2),
    /// a * byte + b for dosage bytes; missing genotypes are 0.
    tab: Vec<[f64; 2]>,
    /// `tab` as f32.
    tab32: Vec<[f32; 2]>,
    precision: Precision,
    /// Samples per tile in phase 2, a multiple of 4.
    ntile: usize,
    /// Samples per tile in phase 1, a multiple of 4.
    ns: usize,
    /// Variants per tile.
    vchunk: usize,
    /// Variants per block of the fused product.
    vblock: usize,
    /// On x86-64: decode with AVX2 (detected at run time; GPCA_NO_AVX2 turns it off, for comparison).
    avx2: bool,
    /// Thread time (ns, summed over tasks) spent decoding tiles and multiplying them.
    decode_ns: AtomicU64,
    matmul_ns: AtomicU64,
}

/// Thread time spent in the products so far (summed over tasks), in seconds.
#[derive(Debug, Clone, Copy)]
pub struct ProductTimes {
    pub decode: f64,
    pub matmul: f64,
}

/// Whether the CPU has AVX2 and FMA (always false off x86-64).
fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The standard deviation used for a variant of frequency p.
pub fn sd(p: f64, stand: Stand) -> f64 {
    match stand {
        Stand::Binom2 => (2.0 * p * (1.0 - p)).sqrt(),
        Stand::Binom => (p * (1.0 - p)).sqrt(),
    }
}

impl<'a> GenOp<'a> {
    pub fn new(store: &'a Store, stand: Stand, threads: usize, precision: Precision) -> Self {
        let tab: Vec<[f64; 2]> = store
            .freq
            .iter()
            .map(|&p| {
                let s = sd(p, stand);
                match store.kind {
                    Kind::Codes => [1.0 / s, -2.0 * p / s],
                    Kind::Levels => [1.0 / (LEVELS_PER_ALLELE * s), -2.0 * p / s],
                }
            })
            .collect();
        // enough sample tiles to keep the threads busy, within 64..=4096 (with 128 threads and
        // tens of thousands of samples, a minimum of 256 left a third of the threads idle in
        // phase 2)
        // tile sizes can be overridden for tuning (GPCA_NS, GPCA_NTILE, GPCA_VCHUNK, GPCA_VBLOCK)
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let ntile = env("GPCA_NTILE")
            .unwrap_or_else(|| (store.n_fit.div_ceil(4 * threads.max(1))).clamp(64, 4096))
            .max(4)
            .next_multiple_of(4);
        let ns = env("GPCA_NS").unwrap_or(1024).max(4).next_multiple_of(4);
        let tab32 = tab.iter().map(|t| t.map(|x| x as f32)).collect();
        GenOp {
            store,
            tab,
            tab32,
            precision,
            ntile,
            ns,
            vchunk: env("GPCA_VCHUNK").unwrap_or(128).max(1),
            // one block by default: with 128 threads, blocks of 16384 variants (to keep each block
            // of X'W in cache for phase 2) cost more in waiting for the slowest task of each phase
            // than they saved
            vblock: env("GPCA_VBLOCK").unwrap_or(usize::MAX).max(1),
            avx2: avx2_available() && std::env::var_os("GPCA_NO_AVX2").is_none(),
            decode_ns: AtomicU64::new(0),
            matmul_ns: AtomicU64::new(0),
        }
    }

    /// The instruction set the genotypes are decoded with (where there is a choice).
    pub fn decode_isa(&self) -> Option<&'static str> {
        if !cfg!(target_arch = "x86_64") {
            None
        } else if self.avx2 {
            Some("AVX2")
        } else {
            Some("baseline x86-64")
        }
    }

    /// Thread time spent decoding and multiplying tiles so far, summed over tasks.
    pub fn times(&self) -> ProductTimes {
        ProductTimes {
            decode: self.decode_ns.load(Relaxed) as f64 * 1e-9,
            matmul: self.matmul_ns.load(Relaxed) as f64 * 1e-9,
        }
    }

    /// Adds a task's times to the totals.
    fn add_times(&self, dec: u64, mm: u64) {
        self.decode_ns.fetch_add(dec, Relaxed);
        self.matmul_ns.fetch_add(mm, Relaxed);
    }

    /// Decodes column jk's samples i0..i0 + out.len() (i0 a multiple of 4) into out.
    #[inline]
    fn decode<T: Elem>(&self, jk: usize, i0: usize, out: &mut [T]) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 and FMA were detected at run time (`avx2_available`)
            unsafe { self.decode_avx2(jk, i0, out) };
            return;
        }
        self.decode_body(jk, i0, out)
    }

    /// `decode_body` compiled for AVX2 (the loops are written to vectorise; portable x86-64
    /// builds otherwise target SSE2).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn decode_avx2<T: Elem>(&self, jk: usize, i0: usize, out: &mut [T]) {
        self.decode_body(jk, i0, out)
    }

    #[inline(always)]
    fn decode_body<T: Elem>(&self, jk: usize, i0: usize, out: &mut [T]) {
        let [a, b] = T::tab(self)[jk];
        let spb = self.store.spb;
        // the samples' pieces, block by block: (block, first sample in it, output range)
        let pieces = {
            let len = out.len();
            let mut i = i0;
            std::iter::from_fn(move || {
                let o = i - i0;
                (o < len).then(|| {
                    let (sb, off) = (i / spb, i % spb);
                    let cnt = (spb - off).min(len - o);
                    i += cnt;
                    (sb, off, o..o + cnt)
                })
            })
        };
        match self.store.kind {
            Kind::Codes => {
                let (dos, pres) = T::code_tables();
                for (sb, off, r) in pieces {
                    let bytes = &self.store.block(jk, sb)[off / 4..];
                    let full = r.len() / 4;
                    let mut chunks = out[r].chunks_exact_mut(4);
                    for (o, &byte) in (&mut chunks).zip(bytes) {
                        let (d, m) = (&dos[byte as usize], &pres[byte as usize]);
                        for s in 0..4 {
                            o[s] = a * d[s] + b * m[s];
                        }
                    }
                    // a partial byte: only at the end of the samples (pieces start at multiples
                    // of 4)
                    let rem = chunks.into_remainder();
                    if !rem.is_empty() {
                        let byte = bytes[full] as usize;
                        let (d, m) = (&dos[byte], &pres[byte]);
                        for (s, o) in rem.iter_mut().enumerate() {
                            *o = a * d[s] + b * m[s];
                        }
                    }
                }
            }
            Kind::Levels => {
                for (sb, off, r) in pieces {
                    let bytes = &self.store.block(jk, sb)[off..];
                    for (o, &l) in out[r].iter_mut().zip(bytes) {
                        let v = T::of_u8(l) * a + b;
                        *o = if l == LEVEL_MISSING { T::default() } else { v };
                    }
                }
            }
        }
    }

    /// Phase 1: rows v0..v1 of X'W (W n x l, row-major), into out ((v1 - v0) x l, row-major).
    fn xt_w<T: Elem>(&self, w: &[T], l: usize, v0: usize, v1: usize, out: &mut [f64]) {
        let n = self.store.n_fit;
        let ns = self.ns.min(n.next_multiple_of(4)); // samples per tile (cache-sized)
        out.par_chunks_mut(self.vchunk * l)
            .enumerate()
            .for_each(|(c, oc)| {
                let j0 = v0 + c * self.vchunk;
                let vc = oc.len() / l;
                debug_assert!(j0 + vc <= v1);
                let mut buf = vec![T::default(); ns * vc];
                let mut part = vec![T::default(); vc * l];
                oc.fill(0.0);
                let (mut dec, mut mm) = (0u64, 0u64);
                for i0 in (0..n).step_by(ns) {
                    let nt = ns.min(n - i0);
                    let c0 = Instant::now();
                    for t in 0..vc {
                        self.decode(j0 + t, i0, &mut buf[t * nt..(t + 1) * nt]);
                    }
                    let c1 = Instant::now();
                    let tile = MatRef::from_column_major_slice(&buf[..nt * vc], nt, vc);
                    let wt = MatRef::from_row_major_slice(&w[i0 * l..(i0 + nt) * l], nt, l);
                    matmul(
                        MatMut::from_row_major_slice_mut(&mut part, vc, l),
                        Accum::Replace,
                        tile.transpose(),
                        wt,
                        T::of(1.0),
                        Par::Seq,
                    );
                    for (o, p) in oc.iter_mut().zip(&part) {
                        *o += p.f64();
                    }
                    let c2 = Instant::now();
                    dec += (c1 - c0).as_nanos() as u64;
                    mm += (c2 - c1).as_nanos() as u64;
                }
                self.add_times(dec, mm);
            });
    }

    /// Phase 2: y += X[:, v0..v1] t (t (v1 - v0) x l, row-major; y n x l, row-major).
    /// (Samples s0..s0 + y.len() / l, s0 a multiple of 4: y's rows.)
    fn x_t<T: Elem>(&self, t: &[T], l: usize, v0: usize, v1: usize, s0: usize, y: &mut [f64]) {
        let ntile = self.ntile;
        let vc = self.vchunk;
        y.par_chunks_mut(ntile * l)
            .enumerate()
            .for_each(|(ti, yt)| {
                let i0 = s0 + ti * ntile;
                let nt = yt.len() / l;
                let mut buf = vec![T::default(); nt * vc];
                let mut part = vec![T::default(); nt * l];
                let (mut dec, mut mm) = (0u64, 0u64);
                for j0 in (v0..v1).step_by(vc) {
                    let nv = vc.min(v1 - j0);
                    let c0 = Instant::now();
                    for s in 0..nv {
                        self.decode(j0 + s, i0, &mut buf[s * nt..(s + 1) * nt]);
                    }
                    let c1 = Instant::now();
                    let tile = MatRef::from_column_major_slice(&buf[..nt * nv], nt, nv);
                    let tt =
                        MatRef::from_row_major_slice(&t[(j0 - v0) * l..(j0 - v0 + nv) * l], nv, l);
                    matmul(
                        MatMut::from_row_major_slice_mut(&mut part, nt, l),
                        Accum::Replace,
                        tile,
                        tt,
                        T::of(1.0),
                        Par::Seq,
                    );
                    for (o, p) in yt.iter_mut().zip(&part) {
                        *o += p.f64();
                    }
                    let c2 = Instant::now();
                    dec += (c1 - c0).as_nanos() as u64;
                    mm += (c2 - c1).as_nanos() as u64;
                }
                self.add_times(dec, mm);
            });
    }
}

impl GenOp<'_> {
    /// The samples to project (the store's positions proj_off..proj_off + n_proj) times V
    /// (variants x l, row-major): n_proj x l, row-major. With V the right singular vectors, row i
    /// divided by the singular values is sample i's projection onto the left ones (its PCs).
    pub fn project(&self, v: &[f64], l: usize) -> Vec<f64> {
        let m = self.ncols();
        assert_eq!(v.len(), m * l);
        let mut y = vec![0f64; self.store.n_proj * l];
        if self.store.n_proj > 0 {
            match self.precision {
                Precision::Single => self.x_t(&f32::slice(v), l, 0, m, self.store.proj_off, &mut y),
                Precision::Double => self.x_t(&f64::slice(v), l, 0, m, self.store.proj_off, &mut y),
            }
        }
        y
    }

    fn mul_t<T: Elem>(&self, x: &[f64], l: usize) -> Vec<f64> {
        let m = self.ncols();
        assert_eq!(x.len(), m * l);
        let x = T::slice(x);
        let mut y = vec![0f64; self.store.n_fit * l];
        self.x_t(&x, l, 0, m, 0, &mut y);
        y
    }
    fn tmul_t<T: Elem>(&self, x: &[f64], l: usize) -> Vec<f64> {
        let m = self.ncols();
        assert_eq!(x.len(), self.store.n_fit * l);
        let x = T::slice(x);
        let mut t = vec![0f64; m * l];
        self.xt_w(&x, l, 0, m, &mut t);
        t
    }
    fn gram_t<T: Elem>(&self, x: &[f64], l: usize) -> (Vec<f64>, Vec<f64>) {
        let m = self.ncols();
        assert_eq!(x.len(), self.store.n_fit * l);
        let x = T::slice(x);
        let mut t = vec![0f64; m * l];
        let mut y = vec![0f64; self.store.n_fit * l];
        for v0 in (0..m).step_by(self.vblock) {
            let v1 = v0.saturating_add(self.vblock).min(m);
            let tb = &mut t[v0 * l..v1 * l];
            self.xt_w(&x, l, v0, v1, tb);
            let tbt = T::slice(tb);
            self.x_t(&tbt, l, v0, v1, 0, &mut y);
        }
        (t, y)
    }
}

impl LinOp for GenOp<'_> {
    fn nrows(&self) -> usize {
        self.store.n_fit
    }
    fn ncols(&self) -> usize {
        self.store.m()
    }
    fn mul(&self, x: &[f64], l: usize) -> Vec<f64> {
        match self.precision {
            Precision::Single => self.mul_t::<f32>(x, l),
            Precision::Double => self.mul_t::<f64>(x, l),
        }
    }
    fn tmul(&self, x: &[f64], l: usize) -> Vec<f64> {
        match self.precision {
            Precision::Single => self.tmul_t::<f32>(x, l),
            Precision::Double => self.tmul_t::<f64>(x, l),
        }
    }
    fn gram(&self, x: &[f64], l: usize) -> (Vec<f64>, Vec<f64>) {
        match self.precision {
            Precision::Single => self.gram_t::<f32>(x, l),
            Precision::Double => self.gram_t::<f64>(x, l),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use svd_core::Normal;

    /// Random codes (2-bit rows) or dosage bytes with some missing.
    /// `layout`: (variants per chunk, bytes per variant per block) of the store.
    fn store(kind: Kind, n: usize, m: usize, seed: u64, layout: (usize, usize)) -> Store {
        let mut rng = Normal::new(seed);
        let bpv = match kind {
            Kind::Codes => n.div_ceil(4),
            Kind::Levels => n,
        };
        let mut rows = Vec::new();
        let mut freq = Vec::new();
        for _ in 0..m {
            let p = 0.05 + 0.9 * rng.uniform();
            let mut row = vec![0u8; bpv];
            for i in 0..n {
                let miss = rng.uniform() < 0.03;
                let d = (rng.uniform() < p) as u8 + (rng.uniform() < p) as u8;
                match kind {
                    Kind::Codes => {
                        let c = if miss { 1 } else { [3u8, 2, 0][d as usize] };
                        row[i / 4] |= c << (2 * (i % 4));
                    }
                    Kind::Levels => {
                        row[i] = if miss {
                            LEVEL_MISSING
                        } else {
                            (d as f64 * 100.0 + 27.0 * rng.uniform()) as u8
                        };
                    }
                }
            }
            rows.push(row);
            freq.push(p);
        }
        Store::from_rows(kind, n, rows, freq, layout.0, layout.1)
    }

    /// The standardised value of sample i, variant jk, decoded one at a time.
    fn value(op: &GenOp, jk: usize, i: usize) -> f64 {
        let row = op.store.row(jk);
        let p = op.store.freq[jk];
        let z = |d: f64| (d - 2.0 * p) / sd(p, Stand::Binom2);
        match op.store.kind {
            // code 00 -> dosage 2, 01 -> missing, 10 -> 1, 11 -> 0
            Kind::Codes => match (row[i / 4] >> (2 * (i % 4))) & 3 {
                0 => z(2.0),
                1 => 0.0,
                2 => z(1.0),
                _ => z(0.0),
            },
            Kind::Levels => {
                if row[i] == LEVEL_MISSING {
                    0.0
                } else {
                    z(row[i] as f64 / LEVELS_PER_ALLELE)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check(
        kind: Kind,
        prec: Precision,
        n: usize,
        m: usize,
        l: usize,
        vchunk: usize,
        vblock: usize,
        layout: (usize, usize),
    ) {
        // rounding error relative to the sum of the absolute values of the terms
        let tol = match prec {
            Precision::Single => 1e-6,
            Precision::Double => 1e-14,
        };
        let close = |a: f64, e: f64, scale: f64| (a - e).abs() < tol * (1.0 + scale);
        let st = store(kind, n, m, 5, layout);
        let mut op = GenOp::new(&st, Stand::Binom2, 4, prec);
        op.vchunk = vchunk;
        op.vblock = vblock;
        op.ntile = 8;
        let x: Vec<f64> = (0..n)
            .flat_map(|i| (0..m).map(|jk| value(&op, jk, i)).collect::<Vec<_>>())
            .collect();
        let mut rng = Normal::new(9);
        let w: Vec<f64> = (0..n * l).map(|_| rng.sample()).collect();
        let v: Vec<f64> = (0..m * l).map(|_| rng.sample()).collect();
        // X'W
        let t = op.tmul(&w, l);
        for jk in 0..m {
            for c2 in 0..l {
                let e: f64 = (0..n).map(|i| x[i * m + jk] * w[i * l + c2]).sum();
                let sc: f64 = (0..n).map(|i| (x[i * m + jk] * w[i * l + c2]).abs()).sum();
                assert!(close(t[jk * l + c2], e, sc), "X'W [{jk}, {c2}]");
            }
        }
        // X V
        let y = op.mul(&v, l);
        for i in 0..n {
            for c2 in 0..l {
                let e: f64 = (0..m).map(|jk| x[i * m + jk] * v[jk * l + c2]).sum();
                let sc: f64 = (0..m)
                    .map(|jk| (x[i * m + jk] * v[jk * l + c2]).abs())
                    .sum();
                assert!(close(y[i * l + c2], e, sc), "XV [{i}, {c2}]");
            }
        }
        // fused
        let (t2, y2) = op.gram(&w, l);
        let y3 = op.mul(&t, l);
        // scales: X'W's entries are sums of up to n terms of size ~1, X T's of m terms of size ~n
        for (&a, &b) in t.iter().zip(&t2) {
            assert!(close(a, b, n as f64));
        }
        // y3 is X (X'W) from the f64 result of X'W; the fused product rounds X'W to the tile
        // precision first, as `mul` does with its input
        for (&a, &b) in y2.iter().zip(&y3) {
            assert!(close(a, b, (n * m) as f64));
        }
    }

    #[test]
    fn products_match_dense() {
        for kind in [Kind::Codes, Kind::Levels] {
            for p in [Precision::Double, Precision::Single] {
                // store layouts: small blocks of samples (4 bytes: 16 codes or 4 dosages) and
                // chunks of variants, so that tiles cross blocks and chunks; the default; and
                // a chunk size that isn't a power of 2
                for layout in [(5, 4), (3, 8), (64, 16), (60, 64)] {
                    // n not a multiple of 4; partial chunks and blocks
                    check(kind, p, 37, 23, 3, 4, 7, layout);
                    check(kind, p, 64, 10, 1, 256, 16384, layout);
                    check(kind, p, 64, 10, 2, 8, usize::MAX, layout); // one block (the default)
                    // more than one 1024-sample tile in phase 1
                    check(kind, p, 1030, 41, 5, 16, 20, layout);
                }
            }
        }
    }

    #[test]
    fn code_values() {
        let st = Store::from_rows(
            Kind::Codes,
            4,
            vec![vec![0b11_10_01_00]],
            vec![0.625],
            64,
            64,
        );
        let op = GenOp::new(&st, Stand::Binom2, 1, Precision::Double);
        let s = (2.0f64 * 0.625 * 0.375).sqrt();
        let e = [(2.0 - 1.25) / s, 0.0, (1.0 - 1.25) / s, -1.25 / s];
        let mut d64 = [0f64; 4];
        let mut d32 = [0f32; 4];
        op.decode(0, 0, &mut d64);
        op.decode(0, 0, &mut d32);
        for (i, ei) in e.iter().enumerate() {
            assert!((value(&op, 0, i) - ei).abs() < 1e-12);
            assert!((d64[i] - ei).abs() < 1e-12);
            assert!((d32[i] as f64 - ei).abs() < 1e-6);
        }
    }
}
