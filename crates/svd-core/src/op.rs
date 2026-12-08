//! The linear operator the solvers work on: products of a matrix A (nrows x ncols), and of its
//! transpose, with dense blocks of vectors. Blocks are row-major (x[i * l + j]).

use crate::sparse::Csr;

pub trait LinOp: Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    /// A X, for X ncols x l -> nrows x l.
    fn mul(&self, x: &[f64], l: usize) -> Vec<f64>;
    /// A' X, for X nrows x l -> ncols x l.
    fn tmul(&self, x: &[f64], l: usize) -> Vec<f64>;
    /// A x for one vector.
    fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        self.mul(x, 1)
    }
    /// A' x for one vector.
    fn tmul_vec(&self, x: &[f64]) -> Vec<f64> {
        self.tmul(x, 1)
    }
    /// (A' X, A A' X) for X nrows x l. Operators that can compute both in one pass over the data
    /// (e.g. one read of a genotype file) override this.
    fn gram(&self, x: &[f64], l: usize) -> (Vec<f64>, Vec<f64>) {
        let t = self.tmul(x, l);
        let y = self.mul(&t, l);
        (t, y)
    }
}

/// A sparse matrix with its transpose (both CSR), so that both products are row-parallel.
pub struct CsrPair<'a> {
    pub a: &'a Csr,
    pub at: &'a Csr,
}

impl<'a> CsrPair<'a> {
    pub fn new(a: &'a Csr, at: &'a Csr) -> anyhow::Result<Self> {
        anyhow::ensure!(
            at.nrows == a.ncols && at.ncols == a.nrows,
            "at is not the transpose of a"
        );
        Ok(CsrPair { a, at })
    }
}

impl LinOp for CsrPair<'_> {
    fn nrows(&self) -> usize {
        self.a.nrows
    }
    fn ncols(&self) -> usize {
        self.a.ncols
    }
    fn mul(&self, x: &[f64], l: usize) -> Vec<f64> {
        self.a.mul_dense(x, l)
    }
    fn tmul(&self, x: &[f64], l: usize) -> Vec<f64> {
        self.at.mul_dense(x, l)
    }
    fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        self.a.mul_vec(x)
    }
    fn tmul_vec(&self, x: &[f64]) -> Vec<f64> {
        self.at.mul_vec(x)
    }
}
