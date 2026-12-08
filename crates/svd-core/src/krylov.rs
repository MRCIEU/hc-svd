//! Truncated SVD by a thick-restarted block Krylov (block Lanczos) method, for operators where each
//! product is a full pass over the data (e.g. a genotype file), so that one pass should serve a whole
//! block of vectors.
//!
//! The left basis K (nrows x w, orthonormal) is grown a block at a time: from the last block Q,
//! one pass gives Z = A'Q and Y = A Z; Y, orthogonalised against K (twice, classical Gram-Schmidt)
//! and QR-factorised as Q' R, is the next block. All of Z = A'K is kept, so the Rayleigh-Ritz
//! approximations come from the eigendecomposition Z'Z = X S^2 X' (w x w):
//! u = K x, v = Z x / s. As A Z_j lies in the span of K for every block but the last, the residual
//! |A v - s u| of each approximation is exactly |R x_last| / s (x_last: x's entries for the last
//! block), and the method stops when the top k residuals are below tol times the largest singular
//! value. When K would exceed `max_width` columns, it restarts from the top `block` Ritz vectors
//! and the new block (their products with A lie in that span, so the residuals stay exact).

use faer::{Mat, MatRef, Side};

use crate::op::LinOp;
use crate::rsvd::{Normal, Svd};
use crate::tall::{SeqGuard, ab, atb, from_rows, rows_of, sub_ab, tsqr};

/// Singular values below this times the largest are treated as zero (the eigendecomposition of
/// Z'Z resolves them only to about the square root of machine precision).
const ZERO: f64 = 1e-7;

/// Settings for the block Krylov SVD.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Vectors per block (at least k; more speeds convergence where singular values are close).
    pub block: usize,
    /// Maximum columns of the basis before a restart (at least 2 blocks). Memory is about
    /// (nrows + ncols) x max_width x 8 bytes.
    pub max_width: usize,
    /// Stop when every one of the top k residuals is below tol times the largest singular value.
    pub tol: f64,
    /// Maximum number of passes (each one product with A' and one with A).
    pub max_passes: usize,
    pub seed: u64,
    /// Print a line per pass: its time, how many of the top k have converged, the largest residual.
    pub progress: bool,
}

/// Orthogonalises the columns of y against the columns of k, twice.
fn orth_against(y: &mut Mat<f64>, k: MatRef<'_, f64>) {
    if k.ncols() == 0 {
        return;
    }
    for _ in 0..2 {
        let c = atb(k, y.as_ref());
        sub_ab(y.as_mut(), k, c.as_ref());
    }
}

/// A random unit vector orthogonal to the columns of k.
fn random_orth(rng: &mut Normal, k: MatRef<'_, f64>) -> Mat<f64> {
    assert!(
        k.ncols() < k.nrows(),
        "no direction is orthogonal to a full basis"
    );
    loop {
        let mut x = Mat::from_fn(k.nrows(), 1, |_, _| rng.sample());
        orth_against(&mut x, k);
        let nx = x.norm_l2();
        if nx > 1e-8 {
            return x / nx;
        }
    }
}

/// The top k singular triplets of a (nrows x ncols), as `Svd` (u, v row-major; zero singular
/// values dropped; each column of u with its largest absolute entry positive); `iterations` is
/// the number of passes over the data.
pub fn block_krylov_svd<A: LinOp>(a: &A, k: usize, s: Settings) -> anyhow::Result<Svd> {
    // the products below run in rayon tasks over chunks of rows (`tall`), each sequential
    let _seq = SeqGuard::new();
    let (n, m) = (a.nrows(), a.ncols());
    let r = n.min(m);
    anyhow::ensure!(
        k >= 1 && k <= r,
        "k ({k}) must be between 1 and min(nrows, ncols) ({r})"
    );
    let l = s.block.max(k).min(r);
    let maxw = s.max_width.max(2 * l).min(r);
    let mut rng = Normal::new(s.seed);
    let mut kb = Mat::<f64>::zeros(n, maxw); // left basis
    let mut zb = Mat::<f64>::zeros(m, maxw); // A' times the left basis

    // first block: random, orthonormal
    {
        let g = Mat::from_fn(n, l, |_, _| rng.sample());
        let (q, _) = tsqr(g.as_ref());
        kb.get_mut(.., 0..l).copy_from(&q);
    }
    let (mut b0, mut b1) = (0usize, l); // the last block's columns
    let mut passes = 0;
    let (x, sv) = loop {
        let t_pass = std::time::Instant::now();
        let lb = b1 - b0;
        let (t, y) = a.gram(&rows_of(kb.get(.., b0..b1)), lb);
        let t_prod = t_pass.elapsed().as_secs_f64();
        passes += 1;
        zb.get_mut(.., b0..b1).copy_from(&from_rows(&t, m, lb));
        let w = b1;
        let t_ritz0 = std::time::Instant::now();

        // Rayleigh-Ritz: the eigendecomposition of Z'Z = X S^2 X' (descending). A matrix product
        // and a small eigenproblem scale far better with threads than a tall SVD of Z; singular
        // values below ZERO times the largest, which it can't resolve, count as zero.
        let zs = zb.get(.., 0..w);
        let g = atb(zs, zs);
        let evd = g
            .self_adjoint_eigen(Side::Lower)
            .map_err(|e| anyhow::anyhow!("eigendecomposition of Z'Z failed: {e:?}"))?;
        let x = Mat::from_fn(w, w, |i, c| evd.U()[(i, w - 1 - c)]);
        let sv: Vec<f64> = (0..w).map(|c| evd.S()[w - 1 - c].max(0.0).sqrt()).collect();
        let smax = sv[0];
        let t_ritz = t_ritz0.elapsed().as_secs_f64();

        // the next block: A Z_last, orthogonal to K
        let t_orth0 = std::time::Instant::now();
        let mut ym = from_rows(&y, n, lb);
        orth_against(&mut ym, kb.get(.., 0..w));
        let t_orth = t_orth0.elapsed().as_secs_f64();
        let t_qr0 = std::time::Instant::now();
        // Y = Qn R with R = S W' (Qn orthonormal; S descending), from Y = Q R0 and the SVD of the
        // small R0 = Ur S W', so that directions lost to rank deficiency are identifiable by their
        // small singular values
        let (q0, r0) = tsqr(ym.as_ref());
        let rsvd = r0
            .thin_svd()
            .map_err(|e| anyhow::anyhow!("SVD of the new block's R failed: {e:?}"))?;
        let mut yorder: Vec<usize> = (0..lb).collect();
        yorder.sort_by(|&p, &q| rsvd.S()[q].total_cmp(&rsvd.S()[p]));
        let ys: Vec<f64> = yorder.iter().map(|&j| rsvd.S()[j]).collect();
        let ur = Mat::from_fn(lb, lb, |i, j| rsvd.U()[(i, yorder[j])]);
        let qn = ab(q0.as_ref(), ur.as_ref());
        let rr = Mat::from_fn(lb, lb, |j, c| ys[j] * rsvd.V()[(c, yorder[j])]);
        let t_qr = t_qr0.elapsed().as_secs_f64();

        // residuals of the top k, relative to the largest singular value (0 for zero ones)
        let rel: Vec<f64> = (0..k.min(w))
            .map(|c| {
                if sv[c] <= smax * ZERO {
                    return 0.0;
                }
                let xl = x.get(b0..b1, c);
                (&rr * xl).norm_l2() / sv[c] / smax
            })
            .collect();
        let converged = rel.iter().all(|&r| r <= s.tol);
        if s.progress {
            let nconv = rel.iter().filter(|&&r| r <= s.tol).count();
            let (worst, rmax) = rel
                .iter()
                .enumerate()
                .fold((0, 0.0), |b, (c, &r)| if r > b.1 { (c, r) } else { b });
            eprintln!(
                "  pass {passes}: {:.2} s (products {t_prod:.2}, Ritz {t_ritz:.2}, orth {t_orth:.2}, QR {t_qr:.2}); {nconv}/{k} converged; largest residual {rmax:.1e} (component {})",
                t_pass.elapsed().as_secs_f64(),
                worst + 1
            );
        }
        if converged || passes >= s.max_passes {
            if !converged {
                eprintln!(
                    "  Warning: block Krylov didn't converge in {} passes; increase --max-passes",
                    s.max_passes
                );
            }
            break (x, sv);
        }

        // append the new block, restarting first if it doesn't fit (the restarted basis lies in
        // the span of the old one, so qn stays orthogonal to it)
        let start = if w + lb > maxw {
            // keep the top `l` Ritz vectors (the new block shrinks if the basis is capped at
            // min(nrows, ncols) and can't hold both)
            let p = l.min(w).min(maxw - 1);
            let kx = ab(kb.get(.., 0..w), x.get(.., 0..p));
            let zx = ab(zb.get(.., 0..w), x.get(.., 0..p));
            kb.get_mut(.., 0..p).copy_from(&kx);
            zb.get_mut(.., 0..p).copy_from(&zx);
            p
        } else {
            w
        };
        let nb = lb.min(maxw - start);
        kb.get_mut(.., start..start + nb)
            .copy_from(qn.get(.., 0..nb));
        // a direction lost to rank deficiency (an invariant subspace) is replaced by a random one
        for (j, &yj) in ys.iter().enumerate().take(nb) {
            if yj <= smax * 1e-10 {
                let rv = random_orth(&mut rng, kb.get(.., 0..start + j));
                kb.col_mut(start + j).copy_from(rv.col(0));
            }
        }
        (b0, b1) = (start, start + nb);
    };

    // the top k approximations, dropping zero singular values
    let w = x.nrows();
    let keep: Vec<usize> = (0..k.min(w)).filter(|&c| sv[c] > sv[0] * ZERO).collect();
    let kk = keep.len();
    let xs = Mat::from_fn(w, kk, |i, c| x[(i, keep[c])]);
    let um = ab(kb.get(.., 0..w), xs.as_ref());
    let vm = ab(zb.get(.., 0..w), xs.as_ref());
    let mut u = vec![0f64; n * kk];
    let mut v = vec![0f64; m * kk];
    let mut d = vec![0f64; kk];
    for (out, &c) in keep.iter().enumerate() {
        d[out] = sv[c];
        let imax = (0..n)
            .max_by(|&p, &q| um[(p, out)].abs().total_cmp(&um[(q, out)].abs()))
            .unwrap_or(0);
        let sign = if um[(imax, out)] < 0.0 { -1.0 } else { 1.0 };
        for i in 0..n {
            u[i * kk + out] = sign * um[(i, out)];
        }
        for j in 0..m {
            v[j * kk + out] = sign * vm[(j, out)] / sv[c];
        }
    }
    Ok(Svd {
        k: kk,
        u,
        d,
        v,
        iterations: passes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::CsrPair;
    use crate::sparse::Csr;

    fn test_matrix(n: usize, m: usize, seed: u64, ncomp: usize, decay: f64) -> Csr {
        let mut rng = Normal::new(seed);
        let comps: Vec<(Vec<f64>, Vec<f64>, f64)> = (0..ncomp)
            .map(|c| {
                (
                    (0..n).map(|_| rng.sample()).collect(),
                    (0..m).map(|_| rng.sample()).collect(),
                    10.0 / ((c + 1) as f64).powf(decay),
                )
            })
            .collect();
        let mut a = Csr::new(m);
        for i in 0..n {
            let cols: Vec<u32> = (0..m as u32).collect();
            let vals: Vec<f32> = (0..m)
                .map(|j| {
                    (comps.iter().map(|(u, v, s)| s * u[i] * v[j]).sum::<f64>()
                        + 0.01 * rng.sample()) as f32
                })
                .collect();
            a.push_row(&cols, &vals);
        }
        a
    }

    fn exact(a: &Csr) -> Vec<f64> {
        let x = Mat::from_fn(a.nrows, a.ncols, |i, j| {
            let r = a.indptr[i] as usize..a.indptr[i + 1] as usize;
            a.indices[r.clone()]
                .iter()
                .position(|&c| c as usize == j)
                .map_or(0.0, |k| a.data[r.start + k] as f64)
        });
        let s = x.thin_svd().unwrap();
        let mut d: Vec<f64> = (0..s.S().dim()).map(|i| s.S()[i]).collect();
        d.sort_by(|x, y| y.total_cmp(x));
        d
    }

    fn run(a: &Csr, k: usize, s: Settings) -> Svd {
        let at = a.transpose();
        block_krylov_svd(&CsrPair::new(a, &at).unwrap(), k, s).unwrap()
    }

    fn check(a: &Csr, r: &Svd, k: usize) {
        let ex = exact(a);
        for c in 0..k {
            assert!(
                (r.d[c] - ex[c]).abs() < 1e-6 * ex[0],
                "singular value {c}: {} vs {}",
                r.d[c],
                ex[c]
            );
            let vcol: Vec<f64> = (0..a.ncols).map(|j| r.v[j * r.k + c]).collect();
            let av = a.mul_vec(&vcol);
            for (i, x) in av.iter().enumerate() {
                assert!((x - r.d[c] * r.u[i * r.k + c]).abs() < 1e-6 * ex[0]);
            }
            let nv: f64 = vcol.iter().map(|x| x * x).sum();
            assert!((nv - 1.0).abs() < 1e-8);
        }
    }

    fn settings(block: usize, max_width: usize) -> Settings {
        Settings {
            block,
            max_width,
            tol: 1e-10,
            max_passes: 1000,
            seed: 3,
            progress: false,
        }
    }

    #[test]
    fn matches_exact_svd() {
        let a = test_matrix(120, 90, 1, 8, 1.0);
        check(&a, &run(&a, 6, settings(10, 60)), 6);
    }

    #[test]
    fn converges_with_restarts() {
        let a = test_matrix(150, 140, 2, 40, 0.3);
        let r = run(&a, 8, settings(8, 16));
        assert!(r.iterations > 2, "expected restarts, got {}", r.iterations);
        check(&a, &r, 8);
    }

    #[test]
    fn wide_and_tall() {
        let a = test_matrix(40, 130, 4, 8, 1.0);
        check(&a, &run(&a, 5, settings(8, 32)), 5);
        let b = test_matrix(130, 40, 5, 8, 1.0);
        check(&b, &run(&b, 5, settings(8, 32)), 5);
    }

    #[test]
    fn rank_deficient_matrix() {
        let mut a = Csr::new(5);
        for i in 0..6 {
            let x = (i + 1) as f32;
            a.push_row(&[0, 1, 2, 3, 4], &[x, 2.0 * x, 0.5, 1.0, x - 3.0]);
        }
        let r = run(&a, 4, settings(2, 4));
        assert_eq!(r.k, 2);
        check(&a, &r, 2);
    }

    #[test]
    fn reproducible_with_a_seed() {
        let a = test_matrix(60, 60, 4, 8, 1.0);
        let (r1, r2) = (run(&a, 5, settings(8, 24)), run(&a, 5, settings(8, 24)));
        assert_eq!(r1.u, r2.u);
        assert_eq!(r1.d, r2.d);
    }
}
