//! Products and QR of tall, narrow matrices (many rows, tens to hundreds of columns), parallel over
//! chunks of rows in rayon tasks, each running a sequential faer product. faer's own parallelism
//! on these shapes (the long dimension being the one summed over, or a QR down the rows) scales
//! badly to many threads; chunks of rows scale like the rest of the program's rayon work.
//! Callers must have set faer's global parallelism to sequential (see `SeqGuard`), so that the
//! products inside the tasks don't nest further parallelism.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// Sets faer's global parallelism to sequential until dropped, then restores it.
pub struct SeqGuard(Par);

impl SeqGuard {
    pub fn new() -> Self {
        let p = faer::get_global_parallelism();
        faer::set_global_parallelism(Par::Seq);
        SeqGuard(p)
    }
}

impl Default for SeqGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SeqGuard {
    fn drop(&mut self) {
        faer::set_global_parallelism(self.0);
    }
}

/// The number of chunks of rows: enough tasks for the threads, each with at least `min` rows
/// (and 256), at most 16,384 rows. Chunk c is rows c * n / nch .. (c + 1) * n / nch.
fn n_chunks(n: usize, min: usize) -> usize {
    let t = rayon::current_num_threads().max(1);
    let ch = n.div_ceil(4 * t).clamp(min.max(256), 16384);
    (n / ch).max(1)
}

fn row(c: usize, n: usize, nch: usize) -> usize {
    c * n / nch
}

/// Calls f(chunk index, first row, chunk) for chunks c0..c1 of y's rows (y holds rows
/// row(c0)..row(c1)), in parallel.
fn for_chunks<F>(y: MatMut<'_, f64>, c0: usize, c1: usize, n: usize, nch: usize, f: &F)
where
    F: Fn(usize, usize, MatMut<'_, f64>) + Sync,
{
    if c1 - c0 == 1 {
        f(c0, row(c0, n, nch), y);
        return;
    }
    let cm = (c0 + c1) / 2;
    let (top, bot) = y.split_at_row_mut(row(cm, n, nch) - row(c0, n, nch));
    rayon::join(
        || for_chunks(top, c0, cm, n, nch, f),
        || for_chunks(bot, cm, c1, n, nch, f),
    );
}

/// Calls f(chunk index, first row, chunk) for every chunk of y's rows, in parallel.
fn for_row_chunks<F>(y: MatMut<'_, f64>, min: usize, f: &F)
where
    F: Fn(usize, usize, MatMut<'_, f64>) + Sync,
{
    let n = y.nrows();
    let nch = n_chunks(n, min);
    for_chunks(y, 0, nch, n, nch, f);
}

/// a' b (a: n x p, b: n x q): partial products of chunks of rows, summed.
pub fn atb(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    assert_eq!(a.nrows(), b.nrows());
    let n = a.nrows();
    let nch = n_chunks(n, 0);
    fn rec(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        c0: usize,
        c1: usize,
        n: usize,
        nch: usize,
    ) -> Mat<f64> {
        let (r0, r1) = (row(c0, n, nch), row(c1, n, nch));
        if c1 - c0 == 1 {
            let mut out = Mat::<f64>::zeros(a.ncols(), b.ncols());
            matmul(
                out.as_mut(),
                Accum::Replace,
                a.subrows(r0, r1 - r0).transpose(),
                b.subrows(r0, r1 - r0),
                1.0,
                Par::Seq,
            );
            return out;
        }
        let cm = (c0 + c1) / 2;
        let (mut x, y) = rayon::join(|| rec(a, b, c0, cm, n, nch), || rec(a, b, cm, c1, n, nch));
        x += &y;
        x
    }
    rec(a, b, 0, nch, n, nch)
}

/// a c (a: n x p, c: p x q, small).
pub fn ab(a: MatRef<'_, f64>, c: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), c.ncols());
    for_row_chunks(out.as_mut(), 0, &|_, r0, o: MatMut<'_, f64>| {
        let rows = o.nrows();
        matmul(o, Accum::Replace, a.subrows(r0, rows), c, 1.0, Par::Seq);
    });
    out
}

/// y -= a c.
pub fn sub_ab(y: MatMut<'_, f64>, a: MatRef<'_, f64>, c: MatRef<'_, f64>) {
    for_row_chunks(y, 0, &|_, r0, o: MatMut<'_, f64>| {
        let rows = o.nrows();
        matmul(o, Accum::Add, a.subrows(r0, rows), c, -1.0, Par::Seq);
    });
}

/// A matrix (n x l) from a row-major slice, filled in parallel.
pub fn from_rows(x: &[f64], n: usize, l: usize) -> Mat<f64> {
    assert_eq!(x.len(), n * l);
    let mut out = Mat::<f64>::zeros(n, l);
    for_row_chunks(out.as_mut(), 0, &|_, r0, mut o: MatMut<'_, f64>| {
        let src = MatRef::from_row_major_slice(&x[r0 * l..(r0 + o.nrows()) * l], o.nrows(), l);
        o.copy_from(src);
    });
    out
}

/// The rows of m as a row-major vector, filled in parallel.
pub fn rows_of(m: MatRef<'_, f64>) -> Vec<f64> {
    use rayon::prelude::*;
    let (n, l) = (m.nrows(), m.ncols());
    let mut x = vec![0f64; n * l];
    if l == 0 {
        return x;
    }
    let ch = n.div_ceil(4 * rayon::current_num_threads().max(1)).max(256);
    x.par_chunks_mut(ch * l).enumerate().for_each(|(c, xc)| {
        let rows = xc.len() / l;
        let mut dst = MatMut::from_row_major_slice_mut(xc, rows, l);
        dst.copy_from(m.subrows(c * ch, rows));
    });
    x
}

/// Thin QR of y (n x l, n >= l): Q (n x l, orthonormal columns) and R (l x l), by a tall-skinny
/// QR: each chunk of rows is factorised in parallel, then the stacked R factors.
pub fn tsqr(y: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let (n, l) = (y.nrows(), y.ncols());
    let nch = n_chunks(n, 4 * l.max(1));
    if nch == 1 || n < 4 * l {
        let qr = y.qr();
        return (qr.compute_thin_Q(), qr.thin_R().to_owned());
    }
    // each chunk (at least 4l rows): Q_i into q, R_i into its l rows of the stack
    let mut q = Mat::<f64>::zeros(n, l);
    let rs: Vec<std::sync::Mutex<Mat<f64>>> = (0..nch)
        .map(|_| std::sync::Mutex::new(Mat::zeros(l, l)))
        .collect();
    for_row_chunks(q.as_mut(), 4 * l, &|c, r0, mut o: MatMut<'_, f64>| {
        let qr = y.subrows(r0, o.nrows()).qr();
        o.copy_from(qr.compute_thin_Q());
        *rs[c].lock().unwrap() = qr.thin_R().to_owned();
    });
    let mut stack = Mat::<f64>::zeros(nch * l, l);
    for (c, r) in rs.iter().enumerate() {
        stack.subrows_mut(c * l, l).copy_from(&*r.lock().unwrap());
    }
    let qr2 = stack.qr();
    let q2 = qr2.compute_thin_Q();
    let r = qr2.thin_R().to_owned();
    // Q = blockdiag(Q_i) Q2: each chunk's Q_i times its l rows of Q2
    for_row_chunks(q.as_mut(), 4 * l, &|c, _, mut o: MatMut<'_, f64>| {
        let qi = o.to_owned();
        matmul(
            o.as_mut(),
            Accum::Replace,
            qi.as_ref(),
            q2.subrows(c * l, l),
            1.0,
            Par::Seq,
        );
    });
    (q, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(n: usize, l: usize, s: usize) -> Mat<f64> {
        Mat::from_fn(n, l, |i, j| {
            (((i * 31 + j * 17 + s) % 101) as f64 - 50.0) / 7.0 + (i == j) as u8 as f64
        })
    }

    #[test]
    fn products_match_faer() {
        let _g = SeqGuard::new();
        for n in [5, 300, 2000, 70_001] {
            let (a, b) = (m(n, 7, 1), m(n, 3, 2));
            let e = a.transpose() * &b;
            assert!((atb(a.as_ref(), b.as_ref()) - &e).norm_max() < 1e-8 * e.norm_max());
            let c = m(7, 4, 3);
            let e2 = &a * &c;
            assert!((ab(a.as_ref(), c.as_ref()) - &e2).norm_max() < 1e-9 * e2.norm_max());
            let mut y = m(n, 4, 4);
            let e3 = &y - &e2;
            sub_ab(y.as_mut(), a.as_ref(), c.as_ref());
            assert!((&y - &e3).norm_max() < 1e-9 * e3.norm_max());
            let rows = rows_of(a.as_ref());
            assert_eq!(from_rows(&rows, n, 7), a);
        }
    }

    #[test]
    fn tsqr_is_a_qr() {
        let _g = SeqGuard::new();
        for (n, l) in [(10, 3), (2000, 50), (70_001, 20), (70_001, 64)] {
            let y = m(n, l, 5);
            let (q, r) = tsqr(y.as_ref());
            assert!(
                (&q * &r - &y).norm_max() < 1e-9 * y.norm_max(),
                "Q R = Y at {n} x {l}"
            );
            let qtq = q.transpose() * &q;
            assert!(
                (qtq - Mat::<f64>::identity(l, l)).norm_max() < 1e-10,
                "Q'Q = I at {n} x {l}"
            );
        }
    }
}
