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

Time of one factorization of a dense symmetric positive definite matrix (S = 2I + R, R random) on 2 × Intel Xeon
Gold 6338 (Ice Lake, with AVX-512 IFMA), Julia 1.12.6, 8 threads; the standard library's generic `cholesky!` runs on
one thread. The machine is shared, so the timings vary with its load. "≈" marks estimates, scaled as M³ from the
largest size measured, not measurements.

- `chol_lower!`: unblocked, element-wise operations (allocation-free MPFR for `BigFloat`), threaded over columns.
- `chol_lower_crt_left!`: left-looking with Ozaki scheme II, residue products by AVX-512 IFMA; the "FP64 dgemm path"
  (`ifma=false`) is what runs on CPUs without IFMA and gives the same result.

**BigFloat 256 bits**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 108 µs | 95 µs | 374 µs | 361 µs | 0.25 |
| 100 | 36.1 ms | 25.8 ms | 6.3 ms | 6.39 ms | 4.1 |
| 500 | 5.37 s | 855 ms | 84.5 ms | 98.8 ms | 10 |
| 1000 | ≈ 43 s | 7.72 s | 234 ms | 334 ms | 33 |
| 2000 | ≈ 5.7 min | ≈ 61.8 s | 839 ms | 1.13 s | ≈ 74 |
| 4000 | ≈ 46 min | ≈ 8.2 min | 3.3 s | 5.32 s | ≈ 150 |
| 8000 | ≈ 6.1 h | ≈ 66 min | 16.6 s | 21.6 s | ≈ 238 |
| 20000 | ≈ 3.98 d | ≈ 17 h | 4.2 min | 4 min | ≈ 246 |

**BigFloat 320 bits**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 112 µs | 87 µs | 447 µs | 427 µs | 0.19 |
| 100 | 41 ms | 32.8 ms | 7.47 ms | 6.82 ms | 4.4 |
| 500 | 6.64 s | 1 s | 96.6 ms | 100 ms | 10 |
| 1000 | ≈ 53.1 s | 8.07 s | 288 ms | 358 ms | 28 |
| 2000 | ≈ 7.1 min | ≈ 64.5 s | 987 ms | 1.27 s | ≈ 65 |
| 4000 | ≈ 57 min | ≈ 8.6 min | 4.07 s | 6.59 s | ≈ 127 |
| 8000 | ≈ 7.6 h | ≈ 69 min | 22 s | 30.6 s | ≈ 188 |
| 20000 | ≈ 4.92 d | ≈ 18 h | 4.8 min | 6.9 min | ≈ 223 |

**BigFloat 500 bits**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 107 µs | 70 µs | 552 µs | 567 µs | 0.13 |
| 100 | 49.8 ms | 28.8 ms | 12.2 ms | 11.7 ms | 2.4 |
| 500 | 8.82 s | 896 ms | 135 ms | 147 ms | 6.6 |
| 1000 | ≈ 70.5 s | 8.4 s | 351 ms | 483 ms | 24 |
| 2000 | ≈ 9.4 min | ≈ 67.2 s | 1.22 s | 1.97 s | ≈ 55 |
| 4000 | ≈ 75 min | ≈ 9 min | 5.77 s | 8.88 s | ≈ 93 |
| 8000 | ≈ 10 h | ≈ 72 min | 30.5 s | 50.4 s | ≈ 141 |
| 20000 | ≈ 6.53 d | ≈ 19 h | 7.8 min | 11 min | ≈ 144 |

**Float64x4**

| M | `cholesky!` (stdlib, 1 thread) | `chol_lower!` (unblocked) | `chol_lower_crt_left!` | same, FP64 dgemm path | unblocked / left-looking |
|---:|---:|---:|---:|---:|---:|
| 10 | 65 µs | 51 µs | 359 µs | 428 µs | 0.14 |
| 100 | 13.7 ms | 17.9 ms | 5.32 ms | 5.03 ms | 3.4 |
| 500 | 1.6 s | 540 ms | 64.1 ms | 67.8 ms | 8.4 |
| 1000 | 12 s | 3.71 s | 176 ms | 232 ms | 21 |
| 2000 | ≈ 96.3 s | ≈ 29.6 s | 680 ms | 989 ms | ≈ 44 |
| 4000 | ≈ 13 min | ≈ 4 min | 3.02 s | 5.03 s | ≈ 79 |
| 8000 | ≈ 103 min | ≈ 32 min | 17 s | 22.7 s | ≈ 111 |
| 20000 | ≈ 27 h | ≈ 8.2 h | 3.4 min | 4.5 min | ≈ 147 |

Below M ≈ 50 the unblocked `chol_lower!` is fastest, and near M = 500 the right-looking `chol_lower_ozaki!` is about
as fast as the left-looking one; at M = 8000 it takes 35–79 s. The Japanese page
[`benchmark/README.ja.md`](benchmark/README.ja.md) has all sizes, the right-looking version, the time of each phase
and of single operations; the scripts are `benchmark/cholesky.jl` and `benchmark/kernels.jl`.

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
