//! The genotypes in memory, read once from the input in parallel. Each thread stores the
//! variants it reads in its own chunk, so the pages are first touched (and placed, on a NUMA
//! machine) by the threads that read them; variants that are monomorphic or have too many
//! missing genotypes are left out as they are read.
//!
//! Two kinds: hard calls as 2-bit codes (PLINK 1 coding; ceil(n / 4) bytes per variant), or
//! dosages as one byte per genotype, the dosage times 127 rounded (0..=254; 255 = missing).
//!
//! Layout: within each chunk, the samples are in blocks of `bpb` bytes per variant (by default
//! 16 bytes: 64 samples of codes or 16 dosages), and each block holds that piece of every
//! variant in the chunk, one after another: [block 0: v0 v1 .. v63][block 1: ..]. With 128
//! threads on a 2-socket AMD EPYC machine, decoding took about half the thread time with 16 bytes
//! as with 64, and less than with 4 or 512 (and about a third of the time in rows, before this
//! layout). A range of samples across a chunk's variants (the products' sample tiles) is then one
//! contiguous stretch of memory instead of a short piece of each of 64 rows. The last block is
//! padded with zeros.

use anyhow::Result;
use rayon::prelude::*;

use crate::input::{Buffers, Input};

/// Missing, in a dosage byte.
pub const LEVEL_MISSING: u8 = 255;
/// Dosage = level / LEVELS_PER_ALLELE.
pub const LEVELS_PER_ALLELE: f64 = 127.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Codes,
    Levels,
}

/// Which input samples are stored, in what order: with `--fit-samples`, the fit samples first,
/// then (with `--project`) the samples to project, from `proj_off` (a multiple of 4).
pub struct Order {
    /// Input indices of the fit samples, in stored order.
    pub fit: Vec<usize>,
    /// Input indices of the samples to project, in stored order.
    pub proj: Vec<usize>,
}

pub struct Store {
    /// Fit samples: positions 0..n_fit (the SVD's rows).
    pub n_fit: usize,
    /// Samples to project: positions proj_off..proj_off + n_proj.
    pub proj_off: usize,
    pub n_proj: usize,
    pub kind: Kind,
    /// Bytes per variant (unpadded; read by tests).
    #[cfg_attr(not(test), allow(dead_code))]
    bpv: usize,
    /// Bytes per variant in each block of samples.
    bpb: usize,
    /// Samples per block.
    pub spb: usize,
    /// Blocks of samples.
    nblk: usize,
    chunks: Vec<Vec<u8>>,
    /// Variants in each chunk.
    chunk_nv: Vec<u32>,
    /// (chunk, variant within it) of each kept variant.
    loc: Vec<(u32, u32)>,
    /// Each kept variant's index in the input.
    pub vars: Vec<usize>,
    /// Each kept variant's frequency of the counted allele (among non-missing genotypes).
    pub freq: Vec<f64>,
    /// Each kept variant's sum over the fit samples' observed genotypes of (dosage - 2p)^2 (as
    /// stored), so the total variance of the standardised genotypes is known exactly.
    pub ssq: Vec<f64>,
    pub n_monomorphic: usize,
    pub n_missing: usize,
}

/// Samples per block of `bpb` bytes.
fn spb(kind: Kind, bpb: usize) -> usize {
    match kind {
        Kind::Codes => 4 * bpb,
        Kind::Levels => bpb,
    }
}

/// The number of samples with each code in a row of 2-bit codes (padding bits must be 0, and
/// are subtracted as code 00).
pub fn code_counts(row: &[u8], n: usize) -> [u64; 4] {
    let mut c = [0u64; 4];
    for &b in row {
        let lo = b & 0x55;
        let hi = (b >> 1) & 0x55;
        let c3 = (lo & hi).count_ones() as u64;
        let c2 = (hi & !lo).count_ones() as u64;
        let c1 = (lo & !hi).count_ones() as u64;
        c[3] += c3;
        c[2] += c2;
        c[1] += c1;
        c[0] += 4 - c1 - c2 - c3;
    }
    c[0] -= (4 * row.len() - n) as u64;
    c
}

/// A positive integer from the environment variable `k` (for tuning), else `default`.
fn env_or(k: &str, default: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
        .max(1)
}

/// Variants read per task, stored together (GPCA_CHUNK for tuning).
fn chunk_variants() -> usize {
    env_or("GPCA_CHUNK", 64)
}

/// Bytes per variant per block of samples (GPCA_BPB for tuning; rounded up to a multiple of 4).
fn bytes_per_block() -> usize {
    env_or("GPCA_BPB", 16).next_multiple_of(4)
}

/// `nv` rows of `bpv` bytes (one after another) in the blocked layout: `nblk` blocks of `bpb`
/// bytes per variant, zero-padded.
fn blocked(rows: &[u8], nv: usize, bpv: usize, bpb: usize, nblk: usize) -> Vec<u8> {
    let mut out = vec![0u8; nblk * nv * bpb];
    for v in 0..nv {
        let row = &rows[v * bpv..(v + 1) * bpv];
        for (sb, piece) in row.chunks(bpb).enumerate() {
            let o = (sb * nv + v) * bpb;
            out[o..o + piece.len()].copy_from_slice(piece);
        }
    }
    out
}

struct ChunkOut {
    data: Vec<u8>,
    /// (input index, frequency, sum of squares) of each kept variant.
    kept: Vec<(usize, f64, f64)>,
    mono: usize,
    miss: usize,
}

impl Store {
    /// Reads every variant of `input`. `max_missing`: the largest proportion of missing
    /// genotypes kept. `hard_calls`: read dosage data as hard calls (`hc_threshold`). `order`:
    /// the samples to store (default: all, in input order); allele frequencies, missingness and
    /// monomorphism are then those of the fit samples.
    pub fn load(
        input: &Input,
        hard_calls: bool,
        hc_threshold: f64,
        max_missing: f64,
        order: Option<&Order>,
    ) -> Result<Store> {
        let n_in = input.n();
        let m = input.variants.len();
        let kind = if input.has_dosages() && !hard_calls {
            Kind::Levels
        } else {
            Kind::Codes
        };
        let (n_fit, n_proj) = order.map_or((n_in, 0), |o| (o.fit.len(), o.proj.len()));
        let proj_off = if n_proj > 0 {
            n_fit.next_multiple_of(4)
        } else {
            n_fit
        };
        let n = proj_off + n_proj;
        let bytes = |n: usize| match kind {
            Kind::Codes => n.div_ceil(4),
            Kind::Levels => n,
        };
        let (bpv_in, bpv) = (bytes(n_in), bytes(n));
        let bpb = bytes_per_block();
        let chunk = chunk_variants();
        let nblk = bpv.div_ceil(bpb);
        let max_miss = (max_missing * n_fit as f64).floor() as u64;
        // (stored position, input index) of every stored sample, if reordered
        let src: Option<Vec<(usize, usize)>> = order.map(|o| {
            (o.fit.iter().copied().enumerate())
                .chain(o.proj.iter().enumerate().map(|(k, &i)| (proj_off + k, i)))
                .collect()
        });
        let outs: Vec<Result<ChunkOut>> = (0..m.div_ceil(chunk))
            .into_par_iter()
            .map_init(
                || {
                    let raw = vec![0u8; if src.is_some() { bpv_in } else { 0 }];
                    (Buffers::default(), Vec::<f64>::new(), vec![0u8; bpv], raw)
                },
                |(bufs, dos, row, raw), c| {
                    let (j0, j1) = (c * chunk, ((c + 1) * chunk).min(m));
                    let mut out = ChunkOut {
                        data: Vec::with_capacity((j1 - j0) * bpv),
                        kept: Vec::new(),
                        mono: 0,
                        miss: 0,
                    };
                    for j in j0..j1 {
                        // (frequency, observed, missing, sum of squares)
                        let (p, nobs, nmiss, ssq) = match kind {
                            Kind::Codes => {
                                match &src {
                                    None => input.read_codes(j, bufs, dos, hc_threshold, row)?,
                                    Some(src) => {
                                        input.read_codes(j, bufs, dos, hc_threshold, raw)?;
                                        // padding (after the fit samples, and at the end) stays
                                        // 00, as code_counts expects
                                        row.fill(0);
                                        for &(pos, i) in src {
                                            let g = (raw[i / 4] >> (2 * (i % 4))) & 3;
                                            row[pos / 4] |= g << (2 * (pos % 4));
                                        }
                                    }
                                }
                                // the fit samples' counts (positions 0..n_fit)
                                let ct = code_counts(&row[..n_fit.div_ceil(4)], n_fit);
                                let nobs = ct[0] + ct[2] + ct[3];
                                let p = (2 * ct[0] + ct[2]) as f64 / (2 * nobs.max(1)) as f64;
                                let ssq = ct[0] as f64 * (2.0 - 2.0 * p).powi(2)
                                    + ct[2] as f64 * (1.0 - 2.0 * p).powi(2)
                                    + ct[3] as f64 * (2.0 * p).powi(2);
                                (p, nobs, ct[1], ssq)
                            }
                            Kind::Levels => {
                                input.read_dosages(j, bufs, dos)?;
                                let level = |d: f64| {
                                    if d.is_nan() {
                                        LEVEL_MISSING
                                    } else {
                                        (d * LEVELS_PER_ALLELE).round().clamp(0.0, 254.0) as u8
                                    }
                                };
                                match &src {
                                    None => {
                                        for (o, &d) in row.iter_mut().zip(dos.iter()) {
                                            *o = level(d);
                                        }
                                    }
                                    Some(src) => {
                                        row.fill(LEVEL_MISSING);
                                        for &(pos, i) in src {
                                            row[pos] = level(dos[i]);
                                        }
                                    }
                                }
                                // the fit samples' frequency, from the input's dosages
                                let (mut s, mut nobs) = (0f64, 0u64);
                                for k in 0..n_fit {
                                    let d = dos[order.map_or(k, |o| o.fit[k])];
                                    if !d.is_nan() {
                                        s += d;
                                        nobs += 1;
                                    }
                                }
                                let p = s / (2 * nobs.max(1)) as f64;
                                // as stored (the fit samples are positions 0..n_fit)
                                let mut hist = [0u64; 256];
                                for &l in &row[..n_fit] {
                                    hist[l as usize] += 1;
                                }
                                let ssq: f64 = (hist[..LEVEL_MISSING as usize].iter())
                                    .enumerate()
                                    .map(|(l, &c)| {
                                        c as f64 * (l as f64 / LEVELS_PER_ALLELE - 2.0 * p).powi(2)
                                    })
                                    .sum();
                                (p, nobs, n_fit as u64 - nobs, ssq)
                            }
                        };
                        if nmiss > max_miss {
                            out.miss += 1;
                        } else if nobs == 0 || p <= 0.0 || p >= 1.0 {
                            out.mono += 1;
                        } else {
                            out.data.extend_from_slice(row);
                            out.kept.push((j, p, ssq));
                        }
                    }
                    out.data = blocked(&out.data, out.kept.len(), bpv, bpb, nblk);
                    Ok(out)
                },
            )
            .collect();
        let mut s = Store {
            n_fit,
            proj_off,
            n_proj,
            kind,
            bpv,
            bpb,
            spb: spb(kind, bpb),
            nblk,
            chunks: Vec::new(),
            chunk_nv: Vec::new(),
            loc: Vec::new(),
            vars: Vec::new(),
            freq: Vec::new(),
            ssq: Vec::new(),
            n_monomorphic: 0,
            n_missing: 0,
        };
        for o in outs {
            let o = o?;
            let c = s.chunks.len() as u32;
            for (r, &(j, p, ssq)) in o.kept.iter().enumerate() {
                s.loc.push((c, r as u32));
                s.vars.push(j);
                s.freq.push(p);
                s.ssq.push(ssq);
            }
            s.n_monomorphic += o.mono;
            s.n_missing += o.miss;
            s.chunk_nv.push(o.kept.len() as u32);
            s.chunks.push(o.data);
        }
        Ok(s)
    }

    /// A store of the given rows (all kept), for tests, in chunks of `chunk` variants with `bpb`
    /// bytes per variant per block.
    #[cfg(test)]
    pub fn from_rows(
        kind: Kind,
        n: usize,
        rows: Vec<Vec<u8>>,
        freq: Vec<f64>,
        chunk: usize,
        bpb: usize,
    ) -> Store {
        let bpv = rows[0].len();
        let m = rows.len();
        let nblk = bpv.div_ceil(bpb);
        let mut s = Store {
            n_fit: n,
            proj_off: n,
            n_proj: 0,
            kind,
            bpv,
            bpb,
            spb: spb(kind, bpb),
            nblk,
            chunks: Vec::new(),
            chunk_nv: Vec::new(),
            loc: Vec::new(),
            vars: (0..m).collect(),
            freq,
            ssq: Vec::new(),
            n_monomorphic: 0,
            n_missing: 0,
        };
        for (c, rs) in rows.chunks(chunk).enumerate() {
            s.chunks
                .push(blocked(&rs.concat(), rs.len(), bpv, bpb, nblk));
            s.chunk_nv.push(rs.len() as u32);
            s.loc.extend((0..rs.len() as u32).map(|r| (c as u32, r)));
        }
        s
    }

    /// Kept variant jk's bytes (unpadded), gathered from its blocks, for tests.
    #[cfg(test)]
    pub fn row(&self, jk: usize) -> Vec<u8> {
        let mut r: Vec<u8> = (0..self.nblk)
            .flat_map(|sb| self.block(jk, sb).to_vec())
            .collect();
        r.truncate(self.bpv);
        r
    }

    pub fn m(&self) -> usize {
        self.vars.len()
    }

    /// Bytes of genotypes held.
    pub fn bytes(&self) -> usize {
        self.m() * self.nblk * self.bpb
    }

    /// Kept variant jk's bytes in block sb of samples (`bpb` bytes, the last block zero-padded).
    #[inline]
    pub fn block(&self, jk: usize, sb: usize) -> &[u8] {
        let (c, r) = self.loc[jk];
        let o = (sb * self.chunk_nv[c as usize] as usize + r as usize) * self.bpb;
        &self.chunks[c as usize][o..o + self.bpb]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_match_codes() {
        // codes 0,1,2,3,3,3,2 (7 samples; padding 0)
        let row = [0b11_10_01_00u8, 0b00_10_11_11];
        assert_eq!(code_counts(&row, 7), [1, 1, 2, 3]);
        assert_eq!(code_counts(&[0xff, 0x3f], 7), [0, 0, 0, 7]);
    }
}
