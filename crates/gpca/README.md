# gpca

`gpca` computes **principal components of genotype data** (PLINK 1 `.bed`, PLINK 2 `.pgen`, BGEN), for samples up to biobank scale: multithreaded, with memory close to the size of the 2-bit genotypes.

It gives the PCs of plink2's `--pca` (the eigenvectors of the genetic relationship matrix XX′/M of variance-standardised genotypes) without forming that matrix, by a truncated SVD of the standardised genotypes.

## Build

```
cargo build --release -p gpca
./target/release/gpca --help
```

## Use

Prepare the variants with plink2 first (QC, MAF filter, LD pruning, long-range LD regions removed); `gpca` uses every polymorphic variant it is given.

```
gpca --bfile pruned --out pcs -k 20 [--threads N]
gpca --pfile pruned --out pcs -k 20
gpca --bgen pruned.bgen --sample pruned.sample --out pcs -k 20 [--hard-calls]
gpca --bfile pruned --out pcs -k 20 --fit-samples unrelated.txt --project
```

| Option | |
|---|---|
| `--bfile` | PLINK 1 fileset prefix (`.bed`, variant-major; `.bim`; `.fam`) |
| `--pfile` | PLINK 2 fileset prefix (`.pgen`; `.pvar` with a `#CHROM` header; `.psam`). Biallelic variants only |
| `--bgen` | BGEN file (v1.2/v1.3, layout 2; zlib or zstd). Biallelic variants only |
| `--sample` | `.sample` file for `--bgen` (otherwise the BGEN file's own sample IDs) |
| `--hard-calls` | read dosage data as hard calls (below) |
| `--hard-call-threshold` | for `--hard-calls` with BGEN: a dosage within this of 0, 1 or 2 is that call, otherwise missing (default 0.1, as plink2) |
| `--out` | output prefix |
| `-k`, `--pcs` | number of PCs (default 10) |
| `--stand` | `binom2` (default; sd = √(2p(1−p)), as plink2 and flashpca) or `binom` (√(p(1−p))) |
| `--fit-samples FILE` | sample IDs, one per line (IID, or FID and IID; lines starting with `#` skipped): only these samples are used for the PCs (allele frequencies, missingness, standardisation, the SVD), and only they get PCs unless `--project` is given (below) |
| `--project` | with `--fit-samples`: the other samples get PCs too, by projection onto the fit samples' PCs, corrected for shrinkage (below) |
| `--no-shrinkage-correction` | with `--project`: leave the projected PCs uncorrected |
| `--max-missing` | leave out variants with more than this proportion of missing genotypes (default 1: keep all); with `--fit-samples`, among the fit samples |
| `--threads` | threads (default: one per physical core) |
| `--quiet` | no progress line per pass (its time, how many PCs have converged, the largest residual relative to `--tol`) |
| `--block`, `--max-width`, `--tol`, `--max-passes`, `--seed` | solver settings (below) |
| `--precision` | `single` (default): f32 genotype tiles and vectors in the products, or `double` (below) |
| `-l`, `--licences` | licence summary, full licences |
| `-v`, `--version` | version |

### Outputs

- **`<out>.eigenvec`:** `#FID IID PC1 … PCk` (`#IID …` when the input has no family IDs), unit-length eigenvectors, as plink2's `.eigenvec`.
- **`<out>.eigenval`:** the eigenvalues of XX′/M (M: variants used), as plink2 and flashpca.
- **`<out>.loadings`:** `#CHROM ID POS A1 A2 A1_FREQ PC1 … PCk`: each variant's loading (the right singular vectors, unit length) and the frequency of A1, the counted allele: the `.bim`'s 5th column, the `.pvar`'s ALT, or BGEN's second allele. A new sample's PC c is Σ (dosage − 2p)/sd × loading_c / √(M × eigenvalue_c).

Monomorphic variants are left out. Missing genotypes are mean-imputed (0 after standardisation), as flashpca does. plink2's exact `--pca` instead divides each pair of samples' relationship by the number of variants both have called, so with missing genotypes its eigenvalues are larger by about 1/(1 − missing rate)², and PCs in the bulk of near-equal eigenvalues, which are sensitive to small changes in the matrix, differ.

### Fitting on a subset; projection

With relatives in the data, the top PCs can capture family structure instead of population structure. The usual remedy is to compute the PCs on unrelated samples (`--fit-samples`, e.g. from `plink2 --king-cutoff` or a biobank's kinship data; `gpca` doesn't find relatives itself) and project everyone else (`--project`).

- The variants' frequencies, missingness and monomorphism, and so their standardisation, come from the fit samples. The eigenvalues and loadings are the fit samples'.
- A projected sample's PCs are its standardised genotypes (missing as 0) times the loadings, divided by the singular values: the same formula gives the fit samples exactly their own PCs. The genotypes are already in memory, so this costs about one pass.
- `<out>.eigenvec` has every sample (or, without `--project`, only the fit samples), in input order. It doesn't mark which were projected: the `--fit-samples` file records that.
- **Projected PCs shrink towards 0** compared with fitted samples of the same ancestry, a known bias of projection (Lee et al. 2010, Wang et al. 2015). The fit samples' own noise is part of the loadings, so their PCs are inflated along them; a new sample's are not. The effect is largest for PCs whose eigenvalues are close to the noise level, and grows with variants per fit sample.
- **gpca corrects for it by default:** each projected PC is divided by its expected ratio of projected to fitted spread. The ratio comes from the spiked covariance model (as in the R package hdpca), using the PC's eigenvalue, the variants per fit sample and the noise level. The noise level is the total variance, which is known exactly, minus the PCs' share of it. The log lists each PC's ratio, and warns about PCs whose ratio is below 0.8, where the correction is only approximate. `--no-shrinkage-correction` turns it off.
- **Checks** (fit on a random part, project the rest; spread of projected / fitted PCs):

  | | fit / projected / variants | PCs | uncorrected | corrected |
  |---|---|---|---|---|
  | 1000 Genomes | 1,598 / 1,604 / 70,514 | 1–7 | 0.63–0.99 | 0.92–1.00 |
  | | | 8–20 | 0.19–0.48 | 0.39–0.86 |

  Near the noise (1000 Genomes' PCs 8–20, with 44 variants per fit sample), the model is approximate: it under-corrects, and a PC may describe structure in the fit samples only (a family, for example), which no rescaling can fix. To check your own data, fit on a random part and project the rest.

## Genotypes in memory

`gpca` reads the genotypes once, in parallel, into memory, leaving out monomorphic variants and those over `--max-missing`; every pass of the solver then works from memory. Each thread keeps the variants it read, so on a multi-socket machine the genotypes are spread over the sockets' memory.

- **Hard calls** (`.bed`; `.pgen` without dosages; and `--hard-calls`): 2 bits per genotype, N × M / 4 bytes (about 18 GB for 500,000 samples × 150,000 variants).
- **Dosages** (BGEN; `.pgen` with dosages): 1 byte per genotype, the dosage rounded to a multiple of 1/127 (at most 0.004 from the input's dosage), so 4 times the memory of hard calls. Allele frequencies are computed from the input's dosages, before rounding. With `--hard-calls`, a `.pgen` file's own hard calls are used, and BGEN dosages are called with `--hard-call-threshold`.

## Method

Each variant is standardised on the fly, (dosage − 2p)/sd with 0 for missing genotypes, from a table of its genotype codes (or a linear function of its dosage bytes), so the genotypes are never stored as numbers.

The PCs are the top singular vectors of the standardised matrix X (N samples × M variants), from a **thick-restarted block Krylov (block Lanczos) method** (`svd-core`): each pass multiplies a block of vectors by X′ and then by X. Products decode small tiles of genotypes (hundreds of samples × 128 variants) into a dense buffer and use dense matrix products, parallel over variant chunks for X′W and over sample tiles for XT, so the vectors are read from memory once per tile rather than once per variant. The method stops when each of the top k approximations has a residual ‖Xv − σu‖ below `--tol` (default 10⁻⁵) times the largest singular value.

By default (`--precision single`) the tiles and vectors in the products are f32, which doubles the width of each SIMD instruction and halves the memory traffic; each tile's product (a sum over at most 1,024 samples or 128 variants) is added to an f64 result, and the solver itself is f64. On 1000 Genomes (k = 20) it took the same number of passes as `--precision double`, each about 1.5 times as fast, and every PC agreed to |correlation| ≥ 1 − 10⁻¹². The products are accurate to about 10⁻⁷, so for a `--tol` below 10⁻⁶ use `--precision double`.

The solver's memory, besides the genotypes, is about (N + M) × max-width × 8 bytes: for 500,000 samples, 150,000 variants and k = 20, under 3 GB.

`--block` (default 2k + 10) is the number of vectors per pass, and `--max-width` (default 4 blocks) the size of the basis before a restart. Requesting PCs beyond the population structure (in the bulk of near-equal eigenvalues) takes more passes, as it does for any iterative method; a larger block helps.

## Licence

MIT. See the repository's LICENSE and NOTICE. `gpca` uses the `pgen` and `bgen` crates of [genotype-readers](https://github.com/MRCIEU/genotype-readers); `pgen` compiles in pgenlib (PLINK 2's `.pgen` library), which is under the GNU LGPL, version 3 or later (see NOTICE).
