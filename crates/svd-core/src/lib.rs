//! Truncated SVD solvers over a generic linear operator ([`LinOp`]): implicitly restarted Lanczos
//! bidiagonalization (IRLBA), a randomised SVD with power iterations, and a block Krylov SVD.

pub mod krylov;
pub mod lanczos;
pub mod op;
pub mod rsvd;
pub mod sparse;
pub mod tall;
pub mod threads;

pub use op::LinOp;
pub use rsvd::{Normal, Svd};
