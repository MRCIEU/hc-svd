//! The shrinkage of projected PCs. A sample projected onto PCs fitted on other samples (its
//! standardised genotypes times the loadings, divided by the singular values) gets PCs of
//! smaller spread than the fit samples': each fit sample's own noise contributes to the
//! loadings, so its PCs are inflated along them, and a new sample's are not. The weaker a PC
//! (the closer its eigenvalue to the noise), and the more variants per fit sample, the larger
//! the difference.
//!
//! The expected ratio of spreads (projected / fitted) for each PC follows from the spiked
//! covariance model (Paul 2007, Statistica Sinica; Lee, Zou & Wright 2010, Annals of
//! Statistics; as in the hdpca R package): a sample's p standardised genotypes have covariance
//! sigma^2 (I + sum_k (l_k - 1) v_k v_k'), with n fit samples and gamma = p / n. A PC whose
//! population eigenvalue l (in units of sigma^2) is above 1 + sqrt(gamma) has sample eigenvalue
//! (of X'X / n, in units of sigma^2) mu = l (1 + gamma / (l - 1)), and the sample loadings'
//! squared cosine with v is c^2 = (1 - gamma / (l - 1)^2) / (1 + gamma / (l - 1)). The fit
//! samples' PC variance is then mu, and a new sample's (1 + (l - 1) c^2), in units of sigma^2.
//! sigma^2 is estimated from the total variance (exact: the trace of X'X / n) minus the PCs'
//! share of it.
//!
//! Checked on 1000 Genomes (fit on a random half, 1,598 samples, 70,514 variants): correcting
//! PCs 1-7 left ratios of 0.92-1.00 (0.63-0.99 before), but PCs 8-20 (predicted 0.47-0.58) only
//! reached 0.39-0.86 (0.19-0.48 before): near the noise, the model is only approximate (and a PC
//! may describe structure in the fit samples only, such as a family).

/// Each PC's expected spread of projected PCs relative to fitted ones, and the noise estimate.
pub struct Shrinkage {
    /// Expected (projected / fitted) spread of each PC, at most 1.
    pub factors: Vec<f64>,
    /// The noise variance sigma^2 per standardised genotype.
    pub noise: f64,
}

/// The population eigenvalue l (units of sigma^2) of sample eigenvalue `m` (of X'X / n, units
/// of sigma^2), if above the noise bulk's edge.
fn spike(m: f64, gamma: f64) -> Option<f64> {
    let b = m + 1.0 - gamma;
    let disc = b * b - 4.0 * m;
    (m > (1.0 + gamma.sqrt()).powi(2) && disc > 0.0).then(|| (b + disc.sqrt()) / 2.0)
}

/// The expected projected / fitted spread for sample eigenvalue `m` (units of sigma^2).
fn ratio(m: f64, gamma: f64) -> f64 {
    let r2 = match spike(m, gamma) {
        Some(l) => {
            let c2 = (1.0 - gamma / (l - 1.0).powi(2)) / (1.0 + gamma / (l - 1.0));
            (1.0 + (l - 1.0) * c2) / m
        }
        // a new sample's projection onto a direction unrelated to the structure: variance
        // sigma^2 (the same at the bulk's edge as the formula above)
        None => 1.0 / m,
    };
    r2.sqrt().min(1.0)
}

/// From the singular values `d` of the fit samples' standardised genotypes X (n fit samples,
/// p variants) and X's total sum of squares `ss`.
pub fn shrinkage(d: &[f64], n: usize, p: usize, ss: f64) -> Shrinkage {
    let gamma = p as f64 / n as f64;
    let mu: Vec<f64> = d.iter().map(|d| d * d / n as f64).collect();
    let trace = ss / n as f64;
    // sigma^2 with sigma^2 (p + sum (l_k - 1)) = trace (the expected trace of X'X / n), by
    // bisection: negative near 0 (the PCs' sum is below the trace), not below at trace / p
    let excess = |s2: f64| -> f64 {
        s2 * (p as f64
            + mu.iter()
                .filter_map(|&m| spike(m / s2, gamma))
                .map(|l| l - 1.0)
                .sum::<f64>())
            - trace
    };
    let (mut lo, mut hi) = (0.0, trace / p as f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if excess(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let noise = 0.5 * (lo + hi);
    Shrinkage {
        factors: mu.iter().map(|&m| ratio(m / noise, gamma)).collect(),
        noise,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;
    use svd_core::Normal;

    #[test]
    fn known_values() {
        // gamma = 1: l = 4 gives mu = 16/3 and ratio 0.75; l = 20 gives sqrt(19 / (400/19))
        assert!((ratio(16.0 / 3.0, 1.0) - 0.75).abs() < 1e-12);
        assert!((ratio(400.0 / 19.0, 1.0) - (19.0 * 19.0 / 400.0f64).sqrt()).abs() < 1e-12);
        // continuous at the bulk's edge, (1 + sqrt(gamma))^2
        for gamma in [0.4, 1.0, 44.0] {
            let edge = (1.0 + f64::sqrt(gamma)).powi(2);
            let (a, b) = (ratio(edge * (1.0 + 1e-9), gamma), ratio(edge, gamma));
            assert!((a - b).abs() < 1e-3, "gamma {gamma}: {a} vs {b}");
        }
        // 1000 Genomes (fit on a random half: 1,601 samples, 70,514 variants; eigenvalues d^2 / p
        // of PCs 1-20), with sum of squares n p: PCs 1, 5, 10, 20 have ratios 0.991, 0.698,
        // 0.559, 0.507 (computed independently of this code)
        let (n, p) = (1_601, 70_514);
        let ev = [
            97.9781, 58.4555, 20.0373, 15.3129, 2.91517, 2.79172, 2.69134, 2.30959, 2.17270,
            2.00740, 1.98221, 1.94250, 1.89164, 1.85635, 1.84051, 1.83941, 1.82304, 1.82194,
            1.81052, 1.80418,
        ];
        let d: Vec<f64> = ev.iter().map(|e| (e * p as f64).sqrt()).collect();
        let s = shrinkage(&d, n, p, (n * p) as f64);
        assert!((s.noise - 0.8706).abs() < 0.001, "noise {}", s.noise);
        for (c, e) in [(0, 0.991), (4, 0.698), (9, 0.559), (19, 0.507)] {
            assert!(
                (s.factors[c] - e).abs() < 0.002,
                "PC{}: {} vs {e}",
                c + 1,
                s.factors[c]
            );
        }
    }

    /// Simulated spiked data (n fit samples, p variables, noise variance 2.25, population
    /// eigenvalues 4, 8 and 20 in units of it): the predicted ratios against those of new
    /// samples projected onto the fit samples' SVD.
    #[test]
    fn predicts_simulated_shrinkage() {
        let (n, n_new, p) = (500, 2000, 500);
        let spikes = [20.0, 8.0, 4.0];
        let sigma = 1.5;
        let mut rng = Normal::new(11);
        let mut sim = |rows: usize| {
            let mut x = Mat::<f64>::zeros(rows, p);
            for i in 0..rows {
                for j in 0..p {
                    x[(i, j)] = sigma * rng.sample();
                }
                for (k, l) in spikes.iter().enumerate() {
                    x[(i, k)] += sigma * (l - 1.0f64).sqrt() * rng.sample();
                }
            }
            x
        };
        let (xf, xn) = (sim(n), sim(n_new));
        let svd = xf.thin_svd().unwrap();
        let d: Vec<f64> = (0..spikes.len()).map(|c| svd.S()[c]).collect();
        let ss: f64 = (0..n)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| xf[(i, j)].powi(2))
            .sum();
        let s = shrinkage(&d, n, p, ss);
        assert!((s.noise - 2.25).abs() < 0.05, "noise {}", s.noise);
        let proj = &xn * svd.V().get(.., 0..spikes.len());
        for c in 0..spikes.len() {
            let rms_new = ((0..n_new).map(|i| proj[(i, c)].powi(2)).sum::<f64>() / n_new as f64)
                .sqrt()
                / d[c];
            let rms_fit = (1.0 / n as f64).sqrt(); // unit-length U
            let measured = rms_new / rms_fit;
            let theory = [0.950, 0.875, 0.750][c];
            assert!(
                (s.factors[c] - measured).abs() < 0.03,
                "PC{}: predicted {} (theory {theory}), measured {measured}",
                c + 1,
                s.factors[c]
            );
        }
    }
}
