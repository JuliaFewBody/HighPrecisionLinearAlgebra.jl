# HighPrecisionLinearAlgebra.jl

[![Julia 1.12+](https://badgen.net/static/Julia/1.12%2B/007ec6?icon=https%3A%2F%2Fraw.githubusercontent.com%2FJuliaLang%2Fjulia-logo-graphics%2Fmaster%2Fimages%2Fjulia-dots.svg)](https://julialang.org/downloads/)
[![CI](https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24542848.svg)](https://doi.org/10.5281/zenodo.24542848)

Parallel dense linear algebra in extended precision (`BigFloat`, and `Float64x2`/`Float64x4` from MultiFloats.jl).

- Matrix products, the Cholesky, LU and QR factorizations and triangular solves put their cubic work into Ozaki-scheme
  products: the operands are scaled to integers, the integers are reduced modulo several primes, the residue products
  are computed exactly by Float64 BLAS, and the result is reconstructed by the Chinese remainder theorem and rounded once.
- Symmetric (generalized) eigendecompositions and singular value decompositions refine Float64 LAPACK results with the
  iterations of Ogita and Aishima, which consist of matrix products; clustered and graded spectra are handled.
- Extended-precision inner loops use in-place MPFR operations that do not allocate, so they scale with threads.
- `SymPacked` stores a symmetric `BigFloat` matrix in about 1/3 of the memory of a `Matrix{BigFloat}`, in RAM or in a
  memory-mapped file (`spill!`); `chol_lower_ozaki_ooc!` factors a matrix on disk within a given RAM budget.
- `chol_lower_crt_left!` is a left-looking Cholesky with Ozaki scheme II that keeps the residues of L and rounds every
  element once; it is the fastest for M ≳ 1000. On CPUs with AVX-512 IFMA (52-bit integer multiply-add) its residue products use
  primes below 2^52, otherwise Float64 dgemm. The right-looking `chol_lower_ozaki!` needs less memory and gives the same
  result as the out-of-core `chol_lower_ozaki_ooc!`.

## Functions

| | |
|---|---|
| Matrix products | `gemm_ozaki!`, `mul_ozaki`, `gemm_mt!` |
| Cholesky | `chol_lower_ozaki!`, `chol_lower_crt_left!`, `chol_lower_ozaki_ooc!`, `chol_lower!`, `chol_lower_persist!` |
| LU, QR and inverse | `lu_ozaki!`, `lu_solve!`, `qr_ozaki!`, `qr_mulQ!`, `qr_Q`, `inv_ozaki` |
| Triangular solves | `llt_solve!`, `lt_solve!`, `ltri_solve!`, `trsm_lower_ozaki!`, `trsm_lower_unit!`, `trsm_upper!` |
| Eigenvalues | `eigen_refine` (A x = λ x and A x = λ B x), `lowest_eig_si` (lowest eigenpair of H x = E S x), `eigen_mt`, `eigen_proj` |
| Singular values | `svd_refine` |
| Storage | `SymPacked`, `PackedMatrix`, `spill!`, `release_pages!`, `evict!`, `spilled` |
| MPFR | `mpfr_add!`, `mpfr_sub!`, `mpfr_mul!`, `mpfr_div!`, `mpfr_fma!`, `mpfr_sqrt!`, … |

Functions ending in `!` overwrite their arguments in place; a `BigFloat` matrix passed to them must hold distinct
objects (use `fresh`).

## Quick Start

Requires [Julia](https://julialang.org/install/) 1.12 or later.

```julia
import Pkg; Pkg.add(url="https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl.git")
using HighPrecisionLinearAlgebra, LinearAlgebra
setprecision(BigFloat, 320)
X = rand(BigFloat, 300, 300) .- 0.5
S = SymPacked(X * X' / 300 + I)
chol_lower_crt_left!(S)                    # S now holds the Cholesky factor L
b = [BigFloat(1) for _ in 1:300]
x = llt_solve!(b, S)                       # solves L Lᵀ x = b in place

A = fresh(X)
λ, V, info = eigen_refine(A + A')          # symmetric eigendecomposition
U, σ, W, info = svd_refine(A)              # singular value decomposition
```

Start Julia with threads (`julia -t 16`).

## Performance status

Only the Cholesky factorization is tuned so far (`chol_lower_crt_left!`, and `chol_lower_ozaki!` for its memory use and
the out-of-core version). The matrix product, LU, QR, the inverse, the triangular solves, `lowest_eig_si`, `eigen_refine`
and `svd_refine` are complete and tested for accuracy but not tuned further. Known limitations:

- Every residue product pays a reconstruction cost proportional to the size of its output, independent of the inner
  dimension. Products with short inner dimensions gain little; below 32 they fall back to `gemm_mt!`. LU, QR and their
  triangular solves, which issue many such products, gain least at small sizes: at n = 500 the `Float64x4` LU is no
  faster than element-wise multi-word kernels.
- QR: the narrowest levels of the recursive panel factorization (two to four columns) and the generation of the
  Householder vectors run serially. The `BigFloat` QR speeds up only about threefold from 1 to 10 threads.
- The residue products run Float64 BLAS with one thread per task, or AVX-512 IFMA kernels in `chol_lower_crt_left!`;
  there is no INT8 (AMX) or GPU back-end.

## Benchmarks: Cholesky

Time of one factorization of S = XᵀX/M + I (random X) on 2 × Intel Xeon Gold 6338 (Ice Lake, with AVX-512 IFMA),
Julia 1.12.6, 8 threads; the standard library's generic `cholesky!` runs on one thread. The machine is shared, so the
timings vary with its load. "≈" marks estimates, scaled as M³ from the largest size measured, not measurements.

- `chol_lower!`: unblocked, element-wise operations (allocation-free MPFR for `BigFloat`), threaded over columns.
- `chol_lower_crt_left!`: left-looking with Ozaki scheme II, residue products by AVX-512 IFMA; the "FP64 dgemm path"
  (`ifma=false`) is what runs on CPUs without IFMA.

**BigFloat 256 bits**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 93 µs | 83 µs | 499 µs | 208 µs | 0.17 |
| 100 | 43.7 ms | 27.3 ms | 6.8 ms | 11.5 ms | 4 |
| 500 | 5.9 s | 973 ms | 78.8 ms | 84.9 ms | 12 |
| 1000 | ≈ 47.2 s | 7.1 s | 202 ms | 289 ms | 35 |
| 2000 | ≈ 6.3 min | ≈ 56.8 s | 833 ms | 1.28 s | ≈ 68 |
| 4000 | ≈ 50 min | ≈ 7.6 min | 4.65 s | 6.43 s | ≈ 98 |
| 8000 | ≈ 6.7 h | ≈ 61 min | 21.3 s | 31.9 s | ≈ 171 |

**BigFloat 320 bits**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 83 µs | 68 µs | 450 µs | 320 µs | 0.15 |
| 100 | 38.4 ms | 28.8 ms | 9.94 ms | 13.9 ms | 2.9 |
| 500 | 7.41 s | 1.06 s | 124 ms | 122 ms | 8.5 |
| 1000 | ≈ 59.2 s | 7.15 s | 307 ms | 429 ms | 23 |
| 2000 | ≈ 7.9 min | ≈ 57.2 s | 1.06 s | 1.57 s | ≈ 54 |
| 4000 | ≈ 63 min | ≈ 7.6 min | 4.68 s | 8.46 s | ≈ 98 |
| 8000 | ≈ 8.4 h | ≈ 61 min | 25.7 s | 35.4 s | ≈ 142 |

**Float64x4**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 60 µs | 29 µs | 358 µs | 243 µs | 0.081 |
| 100 | 14.7 ms | 14.9 ms | 5.8 ms | 8.69 ms | 2.6 |
| 500 | 1.91 s | 655 ms | 76.8 ms | 84.3 ms | 8.5 |
| 1000 | 16.9 s | 3.54 s | 203 ms | 292 ms | 17 |
| 2000 | ≈ 2.3 min | ≈ 28.3 s | 674 ms | 1.07 s | ≈ 42 |
| 4000 | ≈ 18 min | ≈ 3.8 min | 3.29 s | 5.53 s | ≈ 69 |
| 8000 | ≈ 2.4 h | ≈ 30 min | 19.2 s | 28.1 s | ≈ 94 |

Below M ≈ 50 the unblocked `chol_lower!` is fastest, and near M = 500 the right-looking `chol_lower_ozaki!`, which
takes 34–52 s at M = 8000.
The Japanese page [`benchmark/README.ja.md`](benchmark/README.ja.md) has all sizes, the right-looking version, the
time of each phase and of single operations; the scripts are `benchmark/cholesky.jl` and `benchmark/kernels.jl`.

## Development

```shell
git clone https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl.git
cd HighPrecisionLinearAlgebra.jl
julia --project=. --startup-file=no -e "using Pkg; Pkg.test()"
```

## Code layout

The source is split into layers. Each file uses only names defined in itself or in files included before it
(the include order in `src/HighPrecisionLinearAlgebra.jl`; checked by the test "source layers"), so any part can be read, replaced or tuned together with
the layers below it only.

| Layer | Files | Contents |
|---|---|---|
| core | `numbers.jl`, `threads.jl`, `fileio.jl`, `storage.jl`, `disk.jl` | in-place MPFR operations and element access, thread and memory helpers, `SymPacked`/`PackedMatrix`, matrices on disk |
| ozaki | `residues.jl`, `residue_products.jl`, `reconstruct.jl`, `ifma.jl` | Ozaki scheme II as separate parts: residues modulo primes → products of residues → reconstruction; AVX-512 IFMA kernels |
| products | `syrk.jl`, `gemm.jl`, `symmetric.jl` | symmetric trailing updates, `gemm_ozaki!`/`mul_ozaki`, `symv!` and other symmetric operations |
| factor | `triangular.jl`, `cholesky.jl`, `cholesky_left.jl`, `cholesky_ooc.jl`, `lu.jl`, `qr.jl`, `inverse.jl` | triangular solves, Cholesky (right-looking, left-looking, out-of-core), LU, QR, inverse |
| eigen | `eigen_mt.jl`, `lowest.jl`, `refine.jl` | threaded direct eigensolver, lowest eigenpair by inverse iteration, Ogita–Aishima refinement |

For example, every residue product of the dgemm path is one call of `_residue_gemm!` (`ozaki/residue_products.jl`) on
Float64 arrays of residues, so another product kernel (GPU, INT8) is a change of that one function.

## Acknowledgments

This package is built on an initial project template generated using [Julia Package Factory](https://github.com/JuliaPackageFactory).
