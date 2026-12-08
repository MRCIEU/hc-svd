//! gpca: principal components of genotype data (PLINK 1 .bed, PLINK 2 .pgen, BGEN).
//!
//! The genotypes are read once into memory, as 2-bit codes (hard calls) or one byte per dosage;
//! each variant is standardised on the fly, with missing genotypes mean-imputed. The top k singular vectors of the standardised matrix
//! (samples x variants) come from a block Krylov method that needs one pass over the genotypes per
//! iteration. Outputs follow plink2's --pca: eigenvectors (unit length) and eigenvalues of the
//! genetic relationship matrix X X' / M.

mod genop;
mod input;
mod shrink;
mod store;

use anyhow::{Result, ensure};
use clap::Parser;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use genop::{GenOp, Precision, Stand};
use svd_core::LinOp;
use svd_core::krylov::{Settings, block_krylov_svd};

#[derive(Parser, Debug)]
#[command(
    name = "gpca",
    version,
    about = "Principal components of genotype data (PLINK 1 .bed, PLINK 2 .pgen, BGEN)",
    disable_version_flag = true
)]
struct Args {
    /// PLINK 1 fileset prefix (.bed, .bim, .fam)
    #[arg(long, group = "input")]
    bfile: Option<String>,

    /// PLINK 2 fileset prefix (.pgen, .pvar, .psam)
    #[arg(long, group = "input")]
    pfile: Option<String>,

    /// BGEN file (v1.2/1.3, layout 2)
    #[arg(long, group = "input")]
    bgen: Option<String>,

    /// Sample file for --bgen (else the BGEN file's own sample IDs)
    #[arg(long, requires = "bgen")]
    sample: Option<String>,

    /// Read dosage data (BGEN, .pgen with dosages) as hard calls: 2 bits per genotype instead of
    /// a byte. A .pgen file's own hard calls are used; BGEN dosages within --hard-call-threshold of
    /// 0, 1 or 2 become that call, others missing
    #[arg(long = "hard-calls")]
    hard_calls: bool,

    /// See --hard-calls (as plink2's --hard-call-threshold)
    #[arg(long = "hard-call-threshold", default_value_t = 0.1)]
    hard_call_threshold: f64,

    /// Output prefix: <out>.eigenvec, <out>.eigenval, <out>.loadings
    #[arg(long, required_unless_present_any = ["licences", "licences_summary"], default_value = "", hide_default_value = true)]
    out: String,

    /// Number of principal components
    #[arg(short = 'k', long = "pcs", default_value_t = 10)]
    pcs: usize,

    /// Standardisation of each variant
    #[arg(long, value_enum, default_value_t = Stand::Binom2)]
    stand: Stand,

    /// File of sample IDs, one per line (IID, or FID and IID; lines starting with # are skipped):
    /// only these samples are used for the PCs (allele frequencies, standardisation and the SVD),
    /// e.g. unrelated samples, and only they get PCs, unless --project is given
    #[arg(long = "fit-samples")]
    fit_samples: Option<String>,

    /// With --fit-samples: also give the other samples PCs, by projecting their standardised
    /// genotypes (with the fit samples' frequencies) onto the loadings
    #[arg(long)]
    project: bool,

    /// With --project: leave the projected PCs as they are. By default each is divided by its
    /// expected shrinkage (projected / fitted spread, from the eigenvalues), so projected and
    /// fitted samples' PCs are on the same scale
    #[arg(long = "no-shrinkage-correction", requires = "project")]
    no_shrinkage_correction: bool,

    /// Leave out variants with more than this proportion of missing genotypes
    #[arg(long = "max-missing", default_value_t = 1.0)]
    max_missing: f64,

    /// Vectors per block [default: 2k + 10]
    #[arg(long)]
    block: Option<usize>,

    /// Columns of the Krylov basis before a restart [default: 4 blocks]
    #[arg(long = "max-width")]
    max_width: Option<usize>,

    /// Convergence tolerance: residual of each PC relative to the largest singular value
    #[arg(long, default_value_t = 1e-5)]
    tol: f64,

    /// Maximum passes over the genotypes
    #[arg(long = "max-passes", default_value_t = 500)]
    max_passes: usize,

    /// Precision of the genotype tiles and vectors in the products (the solver is f64 either way)
    #[arg(long, value_enum, default_value_t = Precision::Single)]
    precision: Precision,

    /// Random seed
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Don't print a progress line per pass
    #[arg(long)]
    quiet: bool,

    /// Threads [default: one per physical core]
    #[arg(long)]
    threads: Option<usize>,

    /// Print a summary of the licences (this program's and its dependencies')
    #[arg(short = 'l')]
    licences_summary: bool,

    /// Print the licences in full
    #[arg(long, alias = "licenses")]
    licences: bool,

    /// Print version
    #[arg(short = 'v', long, action = clap::ArgAction::Version)]
    version: Option<bool>,
}

/// The input samples listed in `path` (one per line: IID, or FID and IID; lines starting with #
/// skipped), in input order; with the number of IDs listed and of those not in the input. Two
/// columns match FID and IID when the input has family IDs, else the IID alone.
fn read_fit_samples(path: &str, samples: &[input::Sample]) -> Result<(Vec<usize>, usize, usize)> {
    use std::collections::HashMap;
    let text =
        std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("can't read {path}: {e}"))?;
    let mut by_iid: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_pair: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    for (i, s) in samples.iter().enumerate() {
        by_iid.entry(&s.iid).or_default().push(i);
        if let Some(f) = &s.fid {
            by_pair.entry((f, &s.iid)).or_default().push(i);
        }
    }
    let mut chosen = vec![false; samples.len()];
    let (mut ids, mut not_found) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() || f[0].starts_with('#') {
            continue;
        }
        ids += 1;
        let hit = match f.len() {
            1 => by_iid.get(f[0]),
            _ if by_pair.is_empty() => by_iid.get(f[1]),
            _ => by_pair.get(&(f[0], f[1])),
        };
        match hit {
            Some(v) => v.iter().for_each(|&i| chosen[i] = true),
            None => not_found += 1,
        }
    }
    let fit = (0..samples.len()).filter(|&i| chosen[i]).collect();
    Ok((fit, ids, not_found))
}

/// The NOTICE file: this program's licence, and the notices of its third-party dependencies
const NOTICE: &str = include_str!("../../../NOTICE");

fn main() {
    if let Err(e) = run(Args::parse()) {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}

fn run(a: Args) -> Result<()> {
    if a.licences {
        print!("{NOTICE}");
        return Ok(());
    }
    if a.licences_summary {
        print!("{}", NOTICE.split_once("\n---").map_or(NOTICE, |(s, _)| s));
        return Ok(());
    }
    let t0 = Instant::now();
    let threads = a.threads.unwrap_or_else(svd_core::threads::default_threads);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    // every parallel step runs in rayon tasks, with faer sequential inside them
    faer::set_global_parallelism(faer::Par::Seq);
    ensure!(a.pcs >= 1, "--pcs must be at least 1");
    ensure!(
        (0.0..=1.0).contains(&a.max_missing),
        "--max-missing must be between 0 and 1"
    );

    ensure!(
        (0.0..0.5).contains(&a.hard_call_threshold),
        "--hard-call-threshold must be at least 0 and below 0.5"
    );
    let input = match (&a.bfile, &a.pfile, &a.bgen) {
        (Some(p), None, None) => input::Input::bed(p)?,
        (None, Some(p), None) => input::Input::pgen(p)?,
        (None, None, Some(p)) => input::Input::bgen(p, a.sample.as_deref())?,
        _ => anyhow::bail!("give one of --bfile, --pfile and --bgen"),
    };
    let (n, m) = (input.n(), input.variants.len());
    eprintln!(
        "gpca {}: {} input, {n} samples, {m} variants, {threads} threads",
        env!("CARGO_PKG_VERSION"),
        input.format
    );
    ensure!(
        !a.project || a.fit_samples.is_some(),
        "--project needs --fit-samples"
    );
    let order = match &a.fit_samples {
        None => None,
        Some(path) => {
            let (fit, ids, not_found) = read_fit_samples(path, &input.samples)?;
            let is_fit = {
                let mut v = vec![false; n];
                fit.iter().for_each(|&i| v[i] = true);
                v
            };
            let proj: Vec<usize> = if a.project {
                (0..n).filter(|&i| !is_fit[i]).collect()
            } else {
                Vec::new()
            };
            eprintln!(
                "Fit samples: {} of {n} ({ids} IDs in {path}, {not_found} not in the input){}",
                fit.len(),
                if a.project {
                    format!("; projecting the other {}", proj.len())
                } else {
                    String::new()
                }
            );
            ensure!(!fit.is_empty(), "none of the IDs in {path} is in the input");
            Some(store::Order { fit, proj })
        }
    };

    // the genotypes, in memory
    let t = Instant::now();
    let store = store::Store::load(
        &input,
        a.hard_calls,
        a.hard_call_threshold,
        a.max_missing,
        order.as_ref(),
    )?;
    let nf = store.n_fit;
    let mk = store.m();
    eprintln!(
        "Reading genotypes: {:.2} s; {mk} variants used ({} monomorphic, {} with too many missing left out); {} ({:.2} GB)",
        t.elapsed().as_secs_f64(),
        store.n_monomorphic,
        store.n_missing,
        match store.kind {
            store::Kind::Codes => "hard calls, 2 bits each",
            store::Kind::Levels => "dosages, 1 byte each",
        },
        store.bytes() as f64 / 1e9
    );
    ensure!(
        a.pcs <= nf.min(mk),
        "--pcs must be at most min(fit samples, variants used) ({})",
        nf.min(mk)
    );

    let op = GenOp::new(&store, a.stand, threads, a.precision);
    if a.precision == Precision::Single && a.tol < 1e-6 {
        eprintln!(
            "Warning: with single-precision products (accurate to about 1e-7), --tol below 1e-6 may not be reached; use --precision double"
        );
    }
    let k = a.pcs;
    let block = a.block.unwrap_or(2 * k + 10);
    let s = Settings {
        block,
        max_width: a.max_width.unwrap_or(4 * block),
        tol: a.tol,
        max_passes: a.max_passes,
        seed: a.seed,
        progress: !a.quiet,
    };
    eprintln!(
        "Block Krylov SVD: {k} PCs, block {}, max width {}, tol {:e}, {} precision products{}",
        s.block,
        s.max_width,
        s.tol,
        match a.precision {
            Precision::Single => "single",
            Precision::Double => "double",
        },
        op.decode_isa()
            .map_or(String::new(), |isa| format!(", {isa} decode"))
    );
    let t = Instant::now();
    let svd = block_krylov_svd(&op, k, s)?;
    let el = t.elapsed().as_secs_f64();
    eprintln!(
        "  {} passes, {el:.2} s ({:.2} s per pass)",
        svd.iterations,
        el / svd.iterations as f64
    );
    // thread time in the products, summed over threads: decoding tiles vs multiplying them
    let pt = op.times();
    let tot = pt.decode + pt.matmul;
    if tot > 0.0 {
        eprintln!(
            "  products, thread time: decode {:.2} s ({:.1}%), multiply {:.2} s ({:.1}%); {:.2} s per pass",
            pt.decode,
            100.0 * pt.decode / tot,
            pt.matmul,
            100.0 * pt.matmul / tot,
            tot / svd.iterations as f64
        );
    }
    let kk = svd.k;
    if kk < k {
        eprintln!("  Warning: only {kk} non-zero singular values; writing {kk} PCs");
    }

    // the other samples' PCs: their standardised genotypes times the loadings, divided by the
    // singular values (for the fit samples this gives exactly their PCs)
    let proj = if store.n_proj > 0 {
        let t = Instant::now();
        let mut y = op.project(&svd.v, kk);
        // projected PCs are smaller in spread than the fit samples' (most for weak PCs): divide
        // by the expected ratio, from the spiked covariance model (shrink.rs)
        let ss: f64 = (store.ssq.iter().zip(&store.freq))
            .map(|(&q, &p)| q / genop::sd(p, a.stand).powi(2))
            .sum();
        let sh = shrink::shrinkage(&svd.d[..kk], nf, mk, ss);
        let scale: Vec<f64> = (0..kk)
            .map(|c| {
                let f = if a.no_shrinkage_correction {
                    1.0
                } else {
                    sh.factors[c]
                };
                if svd.d[c] > 0.0 {
                    1.0 / (svd.d[c] * f)
                } else {
                    0.0
                }
            })
            .collect();
        for row in y.chunks_mut(kk) {
            for (x, &s) in row.iter_mut().zip(&scale) {
                *x *= s;
            }
        }
        eprintln!(
            "Projection: {} samples, {:.2} s",
            store.n_proj,
            t.elapsed().as_secs_f64()
        );
        eprintln!(
            "  expected spread of projected / fitted PCs (noise variance {:.4}){}:\n  {}",
            sh.noise,
            if a.no_shrinkage_correction {
                ", not corrected (--no-shrinkage-correction)"
            } else {
                ", corrected for"
            },
            (sh.factors.iter().enumerate())
                .map(|(c, f)| format!("PC{} {f:.3}", c + 1))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let weak: Vec<String> = (sh.factors.iter().enumerate())
            .filter(|&(_, &f)| f < 0.8)
            .map(|(c, _)| format!("PC{}", c + 1))
            .collect();
        if !weak.is_empty() {
            eprintln!(
                "  Warning: {} {} close to the noise (expected ratio below 0.8): projections there are unreliable, and the correction only approximate",
                weak.join(", "),
                if weak.len() == 1 { "is" } else { "are" }
            );
        }
        y
    } else {
        Vec::new()
    };
    // each input sample's PCs: (row of svd.u or of proj), or none
    let mut pcs_of: Vec<Option<&[f64]>> = match &order {
        None => (0..n).map(|i| Some(&svd.u[i * kk..(i + 1) * kk])).collect(),
        Some(_) => vec![None; n],
    };
    if let Some(o) = &order {
        for (pos, &i) in o.fit.iter().enumerate() {
            pcs_of[i] = Some(&svd.u[pos * kk..(pos + 1) * kk]);
        }
        for (k2, &i) in o.proj.iter().enumerate() {
            pcs_of[i] = Some(&proj[k2 * kk..(k2 + 1) * kk]);
        }
    }

    // eigenvectors (unit length, as plink2), eigenvalues of X X' / M
    let mut w = BufWriter::new(File::create(format!("{}.eigenvec", a.out))?);
    let with_fid = input.samples.iter().any(|s| s.fid.is_some());
    write!(w, "{}", if with_fid { "#FID\tIID" } else { "#IID" })?;
    for c in 1..=kk {
        write!(w, "\tPC{c}")?;
    }
    writeln!(w)?;
    for (smp, pcs) in input.samples.iter().zip(&pcs_of) {
        let Some(pcs) = pcs else { continue };
        if with_fid {
            write!(w, "{}\t", smp.fid.as_deref().unwrap_or(&smp.iid))?;
        }
        write!(w, "{}", smp.iid)?;
        for x in pcs.iter() {
            write!(w, "\t{x}")?;
        }
        writeln!(w)?;
    }
    w.flush()?;
    let mut w = BufWriter::new(File::create(format!("{}.eigenval", a.out))?);
    for d in &svd.d {
        writeln!(w, "{}", d * d / mk as f64)?;
    }
    w.flush()?;
    // variant loadings: the right singular vectors (unit length), with the counted allele (A1)
    // and its frequency, so
    // new samples can be projected: PC = sum((dosage - 2p) / sd * loading) / d
    let mut w = BufWriter::new(File::create(format!("{}.loadings", a.out))?);
    write!(w, "#CHROM\tID\tPOS\tA1\tA2\tA1_FREQ")?;
    for c in 1..=kk {
        write!(w, "\tPC{c}")?;
    }
    writeln!(w)?;
    for (jk, &j) in store.vars.iter().enumerate() {
        let v = &input.variants[j];
        write!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}",
            v.chr, v.id, v.pos, v.a1, v.a2, store.freq[jk]
        )?;
        for c in 0..kk {
            write!(w, "\t{}", svd.v[jk * kk + c])?;
        }
        writeln!(w)?;
    }
    w.flush()?;
    debug_assert_eq!(op.ncols(), mk);
    eprintln!("Total time: {:.2} s", t0.elapsed().as_secs_f64());
    Ok(())
}
