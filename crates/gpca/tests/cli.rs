//! gpca end to end on a small simulated .bed (two populations, missing genotypes, a monomorphic
//! variant): PCs and eigenvalues against a dense eigendecomposition of the GRM X X' / M.
#![allow(clippy::needless_range_loop)]

use faer::{Mat, Side};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Rng(u64);
impl Rng {
    fn unif(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// Codes (variant-major) for n samples, m variants: populations differ in allele frequency.
fn simulate(n: usize, m: usize) -> Vec<Vec<u8>> {
    let mut r = Rng(42);
    (0..m)
        .map(|j| {
            let p0 = 0.1 + 0.8 * r.unif();
            let pd = [p0, (p0 + 0.3 * (r.unif() - 0.5)).clamp(0.02, 0.98)];
            (0..n)
                .map(|i| {
                    if j == 3 {
                        return 3; // monomorphic
                    }
                    if r.unif() < 0.02 {
                        return 1; // missing
                    }
                    let p = pd[(i * 3 / n).min(1)];
                    let d = (r.unif() < p) as usize + (r.unif() < p) as usize;
                    [3u8, 2, 0][d]
                })
                .collect()
        })
        .collect()
}

fn write_fileset(dir: &Path, codes: &[Vec<u8>]) -> String {
    let n = codes[0].len();
    let prefix = dir.join("g");
    let mut f = File::create(prefix.with_extension("fam")).unwrap();
    for i in 0..n {
        writeln!(f, "f{i} i{i} 0 0 0 -9").unwrap();
    }
    let mut b = File::create(prefix.with_extension("bim")).unwrap();
    for j in 0..codes.len() {
        writeln!(b, "1\tv{j}\t0\t{}\tA\tG", j + 1).unwrap();
    }
    let mut bed = File::create(prefix.with_extension("bed")).unwrap();
    bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    for r in codes {
        let mut bytes = vec![0u8; n.div_ceil(4)];
        for (i, &c) in r.iter().enumerate() {
            bytes[i / 4] |= c << (2 * (i % 4));
        }
        bed.write_all(&bytes).unwrap();
    }
    prefix.to_str().unwrap().to_string()
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gpca-cli-{name}-{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    d
}

/// The standardised matrix (binom2, missing -> 0), samples x polymorphic variants.
fn dense(codes: &[Vec<u8>]) -> Mat<f64> {
    let all: Vec<usize> = (0..codes[0].len()).collect();
    standardised(codes, &all, &all)
}

/// The standardised genotypes of samples `rows` (in that order), with each variant's frequency
/// from samples `fit`; variants monomorphic in `fit` left out.
fn standardised(codes: &[Vec<u8>], fit: &[usize], rows: &[usize]) -> Mat<f64> {
    let cols: Vec<Vec<f64>> = codes
        .iter()
        .filter_map(|r| {
            let (mut s, mut c) = (0f64, 0f64);
            for &i in fit {
                if r[i] != 1 {
                    s += [2.0, 0.0, 1.0, 0.0][r[i] as usize];
                    c += 2.0;
                }
            }
            let p = s / c;
            let sd = (2.0 * p * (1.0 - p)).sqrt();
            (sd > 0.0).then(|| {
                rows.iter()
                    .map(|&i| {
                        if r[i] == 1 {
                            0.0
                        } else {
                            ([2.0, 0.0, 1.0, 0.0][r[i] as usize] - 2.0 * p) / sd
                        }
                    })
                    .collect()
            })
        })
        .collect();
    Mat::from_fn(rows.len(), cols.len(), |i, j| cols[j][i])
}

#[test]
fn matches_dense_eigendecomposition() {
    check_dense("dense", "double", "1e-10", 1e-8);
}

/// Single-precision products (the default) are accurate to about 1e-7.
#[test]
fn matches_dense_eigendecomposition_single() {
    check_dense("dense_single", "single", "1e-6", 1e-6);
}

/// gpca with this --precision and --tol against a dense eigendecomposition: eigenvalues to
/// `eps` relative, eigenvectors to |u . u_exact| within `eps` of 1.
fn check_dense(name: &str, precision: &str, tol: &str, eps: f64) {
    let (n, m, k) = (203, 400, 5);
    let codes = simulate(n, m);
    let dir = tmpdir(name);
    let prefix = write_fileset(&dir, &codes);
    let out = dir.join("o");
    let o = Command::new(env!("CARGO_BIN_EXE_gpca"))
        .args(["--bfile", &prefix, "--out", out.to_str().unwrap(), "-k"])
        .arg(k.to_string())
        .args(["--tol", tol, "--precision", precision, "--threads", "2"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let log = String::from_utf8_lossy(&o.stderr);
    assert!(log.contains("399 variants used (1 monomorphic"), "{log}");

    let x = dense(&codes);
    let mk = x.ncols() as f64;
    let grm = &x * x.transpose() / mk;
    let evd = grm.self_adjoint_eigen(Side::Lower).unwrap();
    // eigenvalues
    let ev: Vec<f64> = fs::read_to_string(out.with_extension("eigenval"))
        .unwrap()
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    assert_eq!(ev.len(), k);
    for c in 0..k {
        let e = evd.S()[n - 1 - c];
        assert!(
            (ev[c] - e).abs() < eps * e,
            "eigenvalue {c}: {} vs {e}",
            ev[c]
        );
    }
    // eigenvectors, up to sign
    let txt = fs::read_to_string(out.with_extension("eigenvec")).unwrap();
    let mut lines = txt.lines();
    assert_eq!(lines.next().unwrap(), "#FID\tIID\tPC1\tPC2\tPC3\tPC4\tPC5");
    let u: Vec<Vec<f64>> = lines
        .map(|l| l.split('\t').skip(2).map(|v| v.parse().unwrap()).collect())
        .collect();
    assert_eq!(u.len(), n);
    for c in 0..k {
        let dot: f64 = (0..n).map(|i| u[i][c] * evd.U()[(i, n - 1 - c)]).sum();
        assert!(
            (dot.abs() - 1.0).abs() < eps,
            "PC{}: |u . u_exact| = {dot}",
            c + 1
        );
    }
    // loadings: one row per used variant, unit length
    let ld = fs::read_to_string(out.with_extension("loadings")).unwrap();
    let rows: Vec<&str> = ld.lines().skip(1).collect();
    assert_eq!(rows.len(), 399);
    assert!(!rows.iter().any(|r| r.starts_with("1\tv3\t")));
    for c in 0..k {
        let ss: f64 = rows
            .iter()
            .map(|r| {
                r.split('\t')
                    .nth(6 + c)
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
                    .powi(2)
            })
            .sum();
        assert!((ss - 1.0).abs() < 1e-8);
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rejects_bad_input() {
    let dir = tmpdir("bad");
    let prefix = write_fileset(&dir, &simulate(12, 6));
    // the .bed's size doesn't match the .fam
    let mut f = fs::OpenOptions::new()
        .append(true)
        .open(dir.join("g.fam"))
        .unwrap();
    writeln!(f, "x y 0 0 0 -9").unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_gpca"))
        .args(["--bfile", &prefix, "--out", dir.join("o").to_str().unwrap()])
        .args(["-k", "2"])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("bytes, but 13 samples"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn version_flag() {
    let o = Command::new(env!("CARGO_BIN_EXE_gpca"))
        .arg("-v")
        .output()
        .unwrap();
    assert!(o.status.success());
    assert!(String::from_utf8_lossy(&o.stdout).contains(env!("CARGO_PKG_VERSION")));
}

/// Runs gpca on test data (tests/data) with these input arguments; returns (eigenvalues, PCs
/// by sample, the .eigenvec header line, the log).
fn run_data(name: &str, input: &[&str]) -> (Vec<f64>, Vec<Vec<f64>>, String, String) {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");
    let dir = tmpdir(name);
    let out = dir.join("o");
    let args: Vec<String> = input.iter().map(|a| a.replace("DATA/", data)).collect();
    let o = Command::new(env!("CARGO_BIN_EXE_gpca"))
        .args(&args)
        .args([
            "--out",
            out.to_str().unwrap(),
            "-k",
            "3",
            "--tol",
            "1e-10",
            "--precision",
            "double",
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let ev = fs::read_to_string(out.with_extension("eigenval"))
        .unwrap()
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    let txt = fs::read_to_string(out.with_extension("eigenvec")).unwrap();
    let header = txt.lines().next().unwrap().to_string();
    // the last 3 columns are the PCs
    let pcs = txt
        .lines()
        .skip(1)
        .map(|l| {
            l.split('\t')
                .skip(l.split('\t').count() - 3)
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    fs::remove_dir_all(&dir).unwrap();
    (
        ev,
        pcs,
        header,
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn assert_same(
    a: &(Vec<f64>, Vec<Vec<f64>>, String, String),
    b: &(Vec<f64>, Vec<Vec<f64>>, String, String),
    tol: f64,
) {
    for c in 0..3 {
        assert!(
            (a.0[c] - b.0[c]).abs() <= tol * a.0[c],
            "eigenvalue {c}: {} vs {}",
            a.0[c],
            b.0[c]
        );
        let dot: f64 = a.1.iter().zip(&b.1).map(|(x, y)| x[c] * y[c]).sum();
        assert!(
            (dot.abs() - 1.0).abs() <= tol,
            "PC{}: |dot| = {}",
            c + 1,
            dot.abs()
        );
    }
}

#[test]
fn pgen_hard_calls_match_bed() {
    // dummy.bed is plink2's hard calls of dummy.pgen
    let bed = run_data("p-bed", &["--bfile", "DATA/dummy"]);
    let pgen = run_data("p-pgen", &["--pfile", "DATA/dummy", "--hard-calls"]);
    assert!(pgen.3.contains("hard calls, 2 bits each"));
    assert_same(&bed, &pgen, 1e-9);
    // the .psam has no FID column; the .fam does
    assert!(pgen.2.starts_with("#IID\tPC1"));
    assert!(bed.2.starts_with("#FID\tIID\tPC1"));
}

#[test]
fn pgen_dosages_match_bgen() {
    // dummy.bgen is plink2's 16-bit export of dummy.pgen's dosages
    let pgen = run_data("d-pgen", &["--pfile", "DATA/dummy"]);
    assert!(pgen.3.contains("dosages, 1 byte each"));
    let bgen = run_data(
        "d-bgen",
        &["--bgen", "DATA/dummy.bgen", "--sample", "DATA/dummy.sample"],
    );
    assert_same(&pgen, &bgen, 1e-6);
    // the BGEN file's own sample IDs
    let own = run_data("d-bgen-own", &["--bgen", "DATA/dummy.bgen"]);
    assert_same(&bgen, &own, 1e-12);
    // dosages differ from hard calls
    let hc = run_data("d-pgen-hc", &["--pfile", "DATA/dummy", "--hard-calls"]);
    assert!((hc.0[0] - pgen.0[0]).abs() > 1e-6 * pgen.0[0]);
}

/// Reads <out>.eigenvec: (IID, PCs) per line.
fn read_eigenvec(out: &Path) -> Vec<(String, Vec<f64>)> {
    let txt = fs::read_to_string(out.with_extension("eigenvec")).unwrap();
    let header = txt.lines().next().unwrap();
    let skip = if header.starts_with("#FID") { 2 } else { 1 };
    txt.lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (
                f[skip - 1].to_string(),
                f[skip..].iter().map(|v| v.parse().unwrap()).collect(),
            )
        })
        .collect()
}

fn gpca(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gpca"))
        .args(args)
        .args(["--threads", "2"])
        .output()
        .unwrap()
}

/// PCs from a subset of samples (--fit-samples), the others projected (--project): against a
/// dense SVD of the fit samples' standardised genotypes (with their allele frequencies), and the
/// others' standardised genotypes (with the same frequencies) times V / d.
#[test]
fn fit_samples_and_projection_match_dense() {
    let (n, m, k) = (203, 400, 5);
    let codes = simulate(n, m);
    let dir = tmpdir("project");
    let prefix = write_fileset(&dir, &codes);
    // fit: every sample but each third (as FID IID), with a header line and an unknown ID
    let fit: Vec<usize> = (0..n).filter(|i| i % 3 != 0).collect();
    let other: Vec<usize> = (0..n).filter(|i| i % 3 == 0).collect();
    let mut ids = String::from("#FID IID\n");
    for &i in &fit {
        ids += &format!("f{i} i{i}\n");
    }
    ids += "fx ix\n";
    let fit_file = dir.join("fit.txt");
    fs::write(&fit_file, ids).unwrap();
    let base = [
        "--bfile",
        &prefix,
        "-k",
        "5",
        "--tol",
        "1e-10",
        "--precision",
        "double",
        "--fit-samples",
        fit_file.to_str().unwrap(),
    ];
    let out = dir.join("p");
    let mut args = base.to_vec();
    args.extend([
        "--project",
        "--no-shrinkage-correction",
        "--out",
        out.to_str().unwrap(),
    ]);
    let o = gpca(&args);
    let log = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{log}");
    assert!(
        log.contains(&format!(
            "Fit samples: {} of {n} ({} IDs in",
            fit.len(),
            fit.len() + 1
        )),
        "{log}"
    );
    assert!(
        log.contains("1 not in the input); projecting the other 68"),
        "{log}"
    );

    let xf = standardised(&codes, &fit, &fit);
    let xo = standardised(&codes, &fit, &other);
    let svd = xf.thin_svd().unwrap();
    let (u, v) = (svd.U(), svd.V());
    let d: Vec<f64> = (0..k).map(|c| svd.S()[c]).collect();
    // eigenvalues: d^2 / M
    let ev: Vec<f64> = fs::read_to_string(out.with_extension("eigenval"))
        .unwrap()
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    for c in 0..k {
        let e = d[c] * d[c] / xf.ncols() as f64;
        assert!(
            (ev[c] - e).abs() < 1e-8 * e,
            "eigenvalue {c}: {} vs {e}",
            ev[c]
        );
    }
    // every sample, in input order
    let pcs = read_eigenvec(&out);
    assert_eq!(pcs.len(), n);
    for (i, (iid, _)) in pcs.iter().enumerate() {
        assert_eq!(iid, &format!("i{i}"));
    }
    let proj = &xo * v.get(.., 0..k);
    for c in 0..k {
        // the sign, from the fit samples
        let dot: f64 = fit
            .iter()
            .enumerate()
            .map(|(r, &i)| pcs[i].1[c] * u[(r, c)])
            .sum();
        assert!(
            (dot.abs() - 1.0).abs() < 1e-8,
            "PC{}: |u . u_exact| = {dot}",
            c + 1
        );
        let sign = dot.signum();
        for (r, &i) in other.iter().enumerate() {
            let e = proj[(r, c)] / d[c];
            assert!(
                (sign * pcs[i].1[c] - e).abs() < 1e-8,
                "projected sample {i}, PC{}: {} vs {e}",
                c + 1,
                pcs[i].1[c]
            );
        }
    }

    // with the shrinkage correction (the default): the fit samples' PCs are the same, and each
    // projected PC is scaled up by one factor
    let out3 = dir.join("c");
    let mut args = base.to_vec();
    args.extend(["--project", "--out", out3.to_str().unwrap()]);
    let o = gpca(&args);
    let log = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{log}");
    assert!(log.contains("corrected for:"), "{log}");
    let pcs3 = read_eigenvec(&out3);
    for &i in &fit {
        assert_eq!(pcs3[i], pcs[i]);
    }
    for c in 0..k {
        let f = pcs3[other[0]].1[c] / pcs[other[0]].1[c];
        assert!(f > 1.0 && f < 4.0, "PC{}: factor {f}", c + 1);
        for &i in &other {
            let x = pcs[i].1[c] * f;
            assert!((pcs3[i].1[c] - x).abs() < 1e-12 * (1.0 + x.abs()));
        }
    }

    // without --project: only the fit samples, with the same PCs
    let out2 = dir.join("f");
    let mut args = base.to_vec();
    args.extend(["--out", out2.to_str().unwrap()]);
    let o = gpca(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let pcs2 = read_eigenvec(&out2);
    assert_eq!(pcs2.len(), fit.len());
    for (r, &i) in fit.iter().enumerate() {
        assert_eq!(pcs2[r], pcs[i]);
    }

    // --project needs --fit-samples
    let o = gpca(&[
        "--bfile",
        &prefix,
        "--project",
        "--out",
        out2.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--project needs --fit-samples"));
}

/// Fitting on all samples (listed by --fit-samples, with --project) reorders nothing: the same
/// output as without, for hard calls and dosages.
#[test]
fn fit_samples_listing_everyone_changes_nothing() {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");
    let dir = tmpdir("fit-all");
    let iids: String = fs::read_to_string(format!("{data}dummy.psam"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| format!("{}\n", l.split_whitespace().next().unwrap()))
        .collect();
    let fit_file = dir.join("all.txt");
    fs::write(&fit_file, iids).unwrap();
    let f = fit_file.to_str().unwrap();
    for input in [["--bfile", "DATA/dummy"], ["--pfile", "DATA/dummy"]] {
        let plain = run_data("fit-all-plain", &input);
        let mut with = input.to_vec();
        with.extend(["--fit-samples", f, "--project"]);
        let fitted = run_data("fit-all-fit", &with);
        assert!(fitted.3.contains("projecting the other 0"), "{}", fitted.3);
        assert_eq!(plain.0, fitted.0);
        assert_eq!(plain.1, fitted.1);
    }
}
