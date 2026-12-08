//! Genotype inputs: PLINK 1 (.bed/.bim/.fam), PLINK 2 (.pgen/.pvar/.psam, through the `pgen`
//! crate of genotype-readers) and BGEN (through its `bgen` crate). Each variant is read either as
//! hard calls (2-bit codes, PLINK 1 coding: 00 = two copies of the counted allele, 01 = missing,
//! 10 = one copy, 11 = none) or as dosages of the counted allele (f64, NaN = missing).

use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::FileExt;

pub const MISSING: u8 = 1;

/// A sample: family ID (if the input has one) and individual ID.
pub struct Sample {
    pub fid: Option<String>,
    pub iid: String,
}

/// A variant: `a1` is the allele whose copies are counted, `a2` the other.
pub struct Variant {
    pub chr: String,
    pub id: String,
    pub pos: String,
    pub a1: String,
    pub a2: String,
}

pub enum Source {
    Bed {
        file: File,
        bpv: usize,
    },
    Pgen {
        file: pgen::PgenFile,
        dosage: bool,
    },
    Bgen {
        reader: bgen::BgenReader,
        vars: Vec<bgen::Variant>,
    },
}

pub struct Input {
    pub samples: Vec<Sample>,
    pub variants: Vec<Variant>,
    pub source: Source,
    pub format: &'static str,
}

/// Per-thread read buffers.
#[derive(Default)]
pub struct Buffers<'a> {
    bytes: Vec<u8>,
    pgen: Option<pgen::Reader<'a>>,
    bgen: Option<bgen::GenotypeBuffer>,
}

fn lines(path: &str) -> Result<Vec<String>> {
    let f = File::open(path).with_context(|| format!("can't open {path}"))?;
    let mut v = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.with_context(|| format!("can't read {path}"))?;
        let line = line.trim_end_matches('\r');
        if !line.trim().is_empty() {
            v.push(line.to_string());
        }
    }
    Ok(v)
}

fn read_fam(path: &str) -> Result<Vec<Sample>> {
    lines(path)?
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let f: Vec<&str> = l.split_whitespace().collect();
            ensure!(f.len() >= 2, "{path}, line {}: expected FID and IID", i + 1);
            Ok(Sample {
                fid: Some(f[0].to_string()),
                iid: f[1].to_string(),
            })
        })
        .collect()
}

fn read_bim(path: &str) -> Result<Vec<Variant>> {
    lines(path)?
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let f: Vec<&str> = l.split_whitespace().collect();
            ensure!(f.len() >= 6, "{path}, line {}: expected 6 columns", i + 1);
            Ok(Variant {
                chr: f[0].to_string(),
                id: f[1].to_string(),
                pos: f[3].to_string(),
                a1: f[4].to_string(),
                a2: f[5].to_string(),
            })
        })
        .collect()
}

/// A .psam file: a header line starting `#FID` or `#IID` (FID optional), or no header (then the
/// columns are those of a .fam file).
fn read_psam(path: &str) -> Result<Vec<Sample>> {
    let ls = lines(path)?;
    let start = ls
        .iter()
        .position(|l| !l.starts_with("##"))
        .unwrap_or(ls.len());
    let Some(head) = ls.get(start) else {
        bail!("{path} has no samples")
    };
    if !head.starts_with('#') {
        return read_fam(path);
    }
    let cols: Vec<&str> = head[1..].split_whitespace().collect();
    let fid = cols.iter().position(|&c| c == "FID");
    let iid = cols
        .iter()
        .position(|&c| c == "IID")
        .with_context(|| format!("{path}: no IID column in the header"))?;
    ls[start + 1..]
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let f: Vec<&str> = l.split_whitespace().collect();
            ensure!(
                f.len() == cols.len(),
                "{path}, line {}: expected {} columns",
                start + i + 2,
                cols.len()
            );
            Ok(Sample {
                fid: fid.map(|c| f[c].to_string()),
                iid: f[iid].to_string(),
            })
        })
        .collect()
}

/// A .pvar file with a `#CHROM` header line (`##` lines before it are skipped). ALT is counted.
fn read_pvar(path: &str) -> Result<Vec<Variant>> {
    let ls = lines(path)?;
    let start = ls
        .iter()
        .position(|l| !l.starts_with("##"))
        .unwrap_or(ls.len());
    let head = ls.get(start).map_or("", String::as_str);
    ensure!(
        head.starts_with("#CHROM"),
        "{path}: expected a header line starting #CHROM (.bim-style .pvar files aren't supported)"
    );
    let cols: Vec<&str> = head[1..].split_whitespace().collect();
    let col = |name: &str| {
        cols.iter()
            .position(|&c| c == name)
            .with_context(|| format!("{path}: no {name} column in the header"))
    };
    let (c_chr, c_pos, c_id, c_ref, c_alt) = (
        col("CHROM")?,
        col("POS")?,
        col("ID")?,
        col("REF")?,
        col("ALT")?,
    );
    ls[start + 1..]
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let f: Vec<&str> = l.split_whitespace().collect();
            ensure!(f.len() >= cols.len(), "{path}, line {}: expected {} columns", start + i + 2, cols.len());
            ensure!(
                !f[c_alt].contains(','),
                "{path}, line {}: variant {} is multiallelic; only biallelic variants are supported",
                start + i + 2,
                f[c_id]
            );
            Ok(Variant {
                chr: f[c_chr].to_string(),
                id: f[c_id].to_string(),
                pos: f[c_pos].to_string(),
                a1: f[c_alt].to_string(),
                a2: f[c_ref].to_string(),
            })
        })
        .collect()
}

impl Input {
    pub fn bed(prefix: &str) -> Result<Input> {
        let samples = read_fam(&format!("{prefix}.fam"))?;
        let variants = read_bim(&format!("{prefix}.bim"))?;
        let path = format!("{prefix}.bed");
        let file = File::open(&path).with_context(|| format!("can't open {path}"))?;
        let mut magic = [0u8; 3];
        file.read_exact_at(&mut magic, 0)
            .with_context(|| format!("{path} is too short"))?;
        ensure!(
            magic[..2] == [0x6c, 0x1b],
            "{path} is not a PLINK .bed file"
        );
        ensure!(
            magic[2] == 1,
            "{path} is sample-major; only variant-major .bed files are supported"
        );
        let (n, m) = (samples.len(), variants.len());
        let bpv = n.div_ceil(4);
        let len = file.metadata()?.len();
        ensure!(
            len == 3 + (m * bpv) as u64,
            "{path} has {len} bytes, but {n} samples and {m} variants need {}",
            3 + m * bpv
        );
        Ok(Input {
            samples,
            variants,
            source: Source::Bed { file, bpv },
            format: ".bed",
        })
    }

    pub fn pgen(prefix: &str) -> Result<Input> {
        let samples = read_psam(&format!("{prefix}.psam"))?;
        let variants = read_pvar(&format!("{prefix}.pvar"))?;
        let path = format!("{prefix}.pgen");
        let file = pgen::PgenFile::open(&path, Some(samples.len() as u32))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(
            file.variant_count() as usize == variants.len(),
            "{path} has {} variants, but its .pvar has {}",
            file.variant_count(),
            variants.len()
        );
        let dosage = file.dosage_present();
        Ok(Input {
            samples,
            variants,
            source: Source::Pgen { file, dosage },
            format: ".pgen",
        })
    }

    /// A BGEN file; sample IDs from `sample` (a .sample file) or else the file's own. The
    /// second allele is counted (its expected count is the dosage).
    pub fn bgen(path: &str, sample: Option<&str>) -> Result<Input> {
        let reader = bgen::BgenReader::open(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
        let n = reader.n_samples();
        let samples: Vec<Sample> = if let Some(sp) = sample {
            let sf = bgen::SampleFile::read(sp).map_err(|e| anyhow::anyhow!("{sp}: {e}"))?;
            sf.ids()
                .map(|(a, b)| match b {
                    Some(b) => Sample {
                        fid: Some(a.to_string()),
                        iid: b.to_string(),
                    },
                    None => Sample {
                        fid: None,
                        iid: a.to_string(),
                    },
                })
                .collect()
        } else {
            let ids = reader.sample_ids().with_context(|| {
                format!("{path} has no sample IDs; give a .sample file with --sample")
            })?;
            ids.iter()
                .map(|s| Sample {
                    fid: None,
                    iid: s.clone(),
                })
                .collect()
        };
        ensure!(
            samples.len() == n,
            "{path} has {n} samples, but the sample IDs number {}",
            samples.len()
        );
        let mut vars = Vec::new();
        let mut variants = Vec::new();
        for v in reader.variants() {
            let v = v.map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
            ensure!(
                v.alleles.len() == 2,
                "{path}: variant {} has {} alleles; only biallelic variants are supported",
                v.rsid,
                v.alleles.len()
            );
            variants.push(Variant {
                chr: v.chrom.clone(),
                id: if v.rsid.is_empty() {
                    v.id.clone()
                } else {
                    v.rsid.clone()
                },
                pos: v.position.to_string(),
                a1: v.alleles[1].clone(),
                a2: v.alleles[0].clone(),
            });
            vars.push(v);
        }
        Ok(Input {
            samples,
            variants,
            source: Source::Bgen { reader, vars },
            format: "BGEN",
        })
    }

    pub fn n(&self) -> usize {
        self.samples.len()
    }

    /// Whether the variants are read as dosages (BGEN; .pgen files with dosages), unless hard
    /// calls are asked for.
    pub fn has_dosages(&self) -> bool {
        match &self.source {
            Source::Bed { .. } => false,
            Source::Pgen { dosage, .. } => *dosage,
            Source::Bgen { .. } => true,
        }
    }

    /// Variant j as 2-bit codes (ceil(n / 4) bytes, padding bits 0) into `out`. For dosage data,
    /// dosages within `hc_threshold` of an integer give that hard call, others missing (as
    /// plink2's --hard-call-threshold); a .pgen file's stored hard calls are used as they are.
    pub fn read_codes<'a>(
        &'a self,
        j: usize,
        bufs: &mut Buffers<'a>,
        dos: &mut Vec<f64>,
        hc_threshold: f64,
        out: &mut [u8],
    ) -> Result<()> {
        let n = self.n();
        match &self.source {
            Source::Bed { file, bpv } => {
                file.read_exact_at(out, 3 + (j * bpv) as u64)
                    .with_context(|| format!("can't read variant {} of the .bed file", j + 1))?;
                // clear the padding bits so that every byte decodes alike
                if !n.is_multiple_of(4) {
                    let last = out.len() - 1;
                    out[last] &= (1u8 << (2 * (n % 4))) - 1;
                }
                Ok(())
            }
            Source::Pgen { file, .. } => {
                let r = pgen_reader(file, bufs)?;
                dos.resize(n, 0.0);
                // the value is the code: ALT count 0, 1, 2 -> 11, 10, 00; missing -> 01
                let codes = pgen::Codes::new([3.0, 2.0, 0.0], 1.0);
                r.read_hardcalls(j as u32, 1, &codes, dos)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                pack(dos.iter().map(|&c| c as u8), out);
                Ok(())
            }
            Source::Bgen { .. } => {
                self.read_dosages(j, bufs, dos)?;
                pack(dos.iter().map(|&d| hard_call(d, hc_threshold)), out);
                Ok(())
            }
        }
    }

    /// Variant j's dosages of the counted allele into `out` (NaN = missing).
    pub fn read_dosages<'a>(
        &'a self,
        j: usize,
        bufs: &mut Buffers<'a>,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = self.n();
        out.resize(n, 0.0);
        match &self.source {
            Source::Bed { .. } => {
                let mut bytes = std::mem::take(&mut bufs.bytes);
                bytes.resize(n.div_ceil(4), 0);
                let r = self.read_codes(j, bufs, &mut Vec::new(), 0.0, &mut bytes);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = [2.0, f64::NAN, 1.0, 0.0][((bytes[i / 4] >> (2 * (i % 4))) & 3) as usize];
                }
                bufs.bytes = bytes;
                r
            }
            Source::Pgen { file, .. } => {
                let r = pgen_reader(file, bufs)?;
                r.read_dosages(j as u32, 1, &pgen::Codes::counts(f64::NAN), out)
                    .map_err(|e| anyhow::anyhow!("{e}"))
            }
            Source::Bgen { reader, vars } => {
                let buf = bufs.bgen.get_or_insert_with(bgen::GenotypeBuffer::new);
                let g = reader
                    .read_genotypes(&vars[j], buf)
                    .map_err(|e| anyhow::anyhow!("variant {}: {e}", vars[j].rsid))?;
                g.dosages(out)
                    .map_err(|e| anyhow::anyhow!("variant {}: {e}", vars[j].rsid))
            }
        }
    }
}

fn pgen_reader<'a, 'b>(
    file: &'a pgen::PgenFile,
    bufs: &'b mut Buffers<'a>,
) -> Result<&'b mut pgen::Reader<'a>> {
    if bufs.pgen.is_none() {
        bufs.pgen = Some(file.reader().map_err(|e| anyhow::anyhow!("{e}"))?);
    }
    Ok(bufs.pgen.as_mut().unwrap())
}

/// The 2-bit code of a dosage: the nearest count if within `t` of it, else missing.
fn hard_call(d: f64, t: f64) -> u8 {
    if d.is_nan() {
        return MISSING;
    }
    let r = d.round();
    if (d - r).abs() > t || !(0.0..=2.0).contains(&r) {
        return MISSING;
    }
    [3u8, 2, 0][r as usize]
}

fn pack(codes: impl Iterator<Item = u8>, out: &mut [u8]) {
    out.fill(0);
    for (i, c) in codes.enumerate() {
        out[i / 4] |= c << (2 * (i % 4));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_calls() {
        assert_eq!(hard_call(0.05, 0.1), 3);
        assert_eq!(hard_call(1.0, 0.1), 2);
        assert_eq!(hard_call(1.95, 0.1), 0);
        assert_eq!(hard_call(1.5, 0.1), MISSING);
        assert_eq!(hard_call(f64::NAN, 0.1), MISSING);
        let mut b = [0u8; 2];
        pack([0u8, 1, 2, 3, 3].into_iter(), &mut b);
        assert_eq!(b, [0b11_10_01_00, 0b11]);
    }
}
