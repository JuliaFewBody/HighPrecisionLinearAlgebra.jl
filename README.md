# HighPrecisionLinearAlgebra.jl

[![Julia 1.12+](https://badgen.net/static/Julia/1.12%2B/007ec6?icon=https%3A%2F%2Fraw.githubusercontent.com%2FJuliaLang%2Fjulia-logo-graphics%2Fmaster%2Fimages%2Fjulia-dots.svg)](https://julialang.org/downloads/)
[![CI](https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24542848.svg)](https://doi.org/10.5281/zenodo.24542848)

Parallel dense linear algebra in extended precision (`BigFloat`, `Float64x2`/`Float64x4` from MultiFloats.jl, and the numbers of
[WideFloats.jl](https://github.com/JuliaFewBody/WideFloats.jl)).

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
  primes below 2^52, otherwise Float64 dgemm; with dgemm, the work on the numbers themselves is done eight rows at a time on the
  digits of WideFloats.jl for `Float64x3`, `Float64x4`, `WideFloat` and `BigFloat` up to 1041 bits. The right-looking `chol_lower_ozaki!` needs less memory and gives the same
  result as the out-of-core `chol_lower_ozaki_ooc!`.

## Functions

| | |
|---|---|
| Matrix products | `gemm_ozaki!`, `mul_ozaki`, `gemm_mt!` |
| Cholesky | `chol_lower_ozaki!`, `chol_lower_crt_left!`, `chol_lower_ozaki_ooc!`, `chol_lower!`, `chol_lower_persist!` |
| LU, QR and inverse | `lu_ozaki!`, `lu_solve!`, `solve_refine`, `qr_ozaki!`, `qr_mulQ!`, `qr_Q`, `inv_ozaki` |
| Triangular solves | `llt_solve!`, `lt_solve!`, `ltri_solve!`, `trsm_lower_ozaki!`, `trsm_lower_unit!`, `trsm_upper!` |
| Eigenvalues | `eigen_refine` (A x = λ x and A x = λ B x), `lowest_eig_si` (lowest eigenpair of H x = E S x), `eigen_mt`, `eigen_proj` |
| Singular values | `svd_refine` |
| Sparse matrices | `SparseElimination`, `eliminate`, `eliminate_mod`, `SparseSolver`, `sparse_solve` |
| Storage | `SymPacked`, `PackedMatrix`, `spill!`, `release_pages!`, `evict!`, `spilled` |
| MPFR | `mpfr_add!`, `mpfr_sub!`, `mpfr_mul!`, `mpfr_div!`, `mpfr_fma!`, `mpfr_sqrt!`, … |

Functions ending in `!` overwrite their arguments in place; a `BigFloat` matrix passed to them must hold distinct
objects (use `fresh`).

## Quick Start

Requires [Julia](https://julialang.org/install/) 1.12 or later.

```julia
import Pkg
Pkg.add(url="https://github.com/JuliaFewBody/WideFloats.jl")                      # first: a dependency
Pkg.add(url="https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl.git")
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

Start Julia with threads (`julia -t 16`). The installation compiles for several minutes, so that the first calls are fast.

## Other number types

After `using HighPrecisionLinearAlgebra, WideFloats`, dense matrices of `WideFloat` numbers work in `A * B`, `cholesky`, `lu`, `qr`,
`eigen`, `svd`, `A \ B`, `gemm_ozaki!`, `chol_lower_crt_left!`, `chol_lower_ozaki!` and `trsm_lower_ozaki!`, and the results have the
type of the input. The matrix is copied into BigFloat storage of the same precision and back, except in the Cholesky factorization on
CPUs without AVX-512 IFMA, which works on the digits of these numbers directly. For another real number type `T`, one line turns the same on:

```julia
HighPrecisionLinearAlgebra.@number_type T
```

### Complex matrices

`A * B`, `mul!`, `lu(A)`, `A \ B`, `inv(A)` and `det(A)` work on dense matrices of `Complex{T}` with `T` = `Float64x2` … `Float64x4`, `BigFloat`
or a `WideFloat` type; `gemm_ozaki!`, `lu_ozaki!` and `lu_solve!` take them too. Small MultiFloat blocks are computed eight rows at a time,
larger ones as one real Ozaki product. A complex product costs two residue products per prime instead of four. The LU of a 160 × 160 matrix
takes about 30 ms on one core (AVX-512) for `Complex{Float64x4}` and `Complex{Wide256}`.

`qr(A)` (also with `ColumnNorm()`), least squares `A \ b`, `cholesky(Hermitian(A))`, `eigen(Hermitian(A))`, `eigen(Hermitian(A), Hermitian(B))`,
`eigen(A)`, `svd(A)` and solves with triangular matrices take the same complex matrices. BigFloat elements of up to 1041 bits are computed as WideFloat
numbers; with more bits the generic methods are used, where there are any.

### Many small matrices

With many matrices, all threads for one after the other waste most of the time below a size of about 500. `batch_map` gives each matrix one thread instead,
keeps the working memory for the next one and starts with the largest; the sizes may differ:

```julia
x = batch_map(\, As, bs)                          # [A \ b for (A, b) in zip(As, bs)]
F = batch_map(lu, As)                             # also qr, cholesky, A -> eigen(Symmetric(A)), …, real or complex
gemm_ozaki_batch!(Cs, As, Bs)                     # C += A * B for each three matrices
r = lu_batch!(As)                                 # in place: (ipiv, info) for each matrix, then lu_solve!(b, As[i], r[i][1])
```

### Sparse matrices

For many sparse matrices with nonzeros at the same places, the order of the elimination is found once and then repeated with other numbers,
eight matrices at a time (SIMD) and on all threads:

```julia
using HighPrecisionLinearAlgebra, WideFloats, SparseArrays

# D - C A⁻¹ B for the rows [A B; C D]: pivots[i] is the column that row i eliminates, 0 for the rows of the result
S = SparseElimination(M, pivots)                  # M::SparseMatrixCSC
R = eliminate(S, V)                               # V[:, j]: nonzeros of matrix j; R[:, j]: its results, at result_positions(S)
R, loss = eliminate(S, V; loss=true)              # and about how many bits cancellation cost in the pivots, for each column
R, ok = eliminate_mod(S, N, elimination_primes(size(N, 2)))      # integers, each column modulo its own prime below 2^50

F = SparseSolver(A)                               # A x = b for many matrices like A
X = sparse_solve(F, V, B)                         # V[:, j]: nonzeros, B[:, j]: right-hand side

x = sparse_solve(A, b)                            # one matrix: Float64 factorization, corrected to full precision
```

The number types are `Float64x2` … `Float64x4`, all `WideFloat` types and complex numbers of these. `SparseElimination` can also be made without
SparseArrays, from entries that are integer multiples of parameters, and from the recorded steps of another program (see its documentation).
Entries that cancel for all parameters are found and left out. An elimination with 1.2 × 10⁸ multiply-adds takes 0.1 s (`Float64x2`), 0.4 s (`Float64x4`) or
0.7 s (`Wide256`) for each matrix on one core with AVX-512. When the working data is larger than the caches, or there are fewer matrices than threads,
several threads share the elimination of the same eight matrices.

Dense blocks are not used: this suits matrices that stay very sparse. Pivots are fixed, so they must be suitable for all matrices.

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

## Benchmarks

Time of one Cholesky factorization with `chol_lower_crt_left!`, in seconds (8 threads, Intel Xeon Gold 6338 with
AVX-512 IFMA):

| M | Float64x4 | BigFloat 256 bits | BigFloat 320 bits | BigFloat 500 bits |
|---:|---:|---:|---:|---:|
| 1000 | 0.16 s | 0.21 s | 0.29 s | 0.35 s |
| 8000 | 17 s | 17 s | 22 s | 30 s |
| 20000 | 202 s | 251 s | 289 s | 468 s |

Compared with other libraries at M = 1000:

| M = 1000 | Float64x4 | BigFloat 256 bits | BigFloat 320 bits | BigFloat 500 bits |
|---|---:|---:|---:|---:|
| This package (IFMA) | 0.16 s | 0.21 s | 0.29 s | 0.35 s |
| This package (FP64) | 0.22 s | 0.32 s | 0.37 s | 0.47 s |
| MPLAPACK 3.0.1 `Rpotrf` | 9.6 s | 18 s | 15 s | 19 s |
| Arb `arb_mat_cho` | 19 s | 21 s | 23 s | 36 s |
| GenericLinearAlgebra.jl | 30 s | 52 s | 71 s | 69 s |

Arb and GenericLinearAlgebra.jl run on one thread; the Arb column for Float64x4 uses 212 bits and MPLAPACK uses its QD
back end. FLINT's `nfloat` matrices have no Cholesky factorization, so they are not compared. All sizes from 10 to 20000, the
comparison at other sizes, the method details and how to run the benchmarks: [`benchmark/README.md`](benchmark/README.md).

## Development

```shell
git clone https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl.git
cd HighPrecisionLinearAlgebra.jl
julia --project=. --startup-file=no -e "using Pkg; Pkg.test()"                              # every test file in its own process
julia --project=. --startup-file=no -e 'using Pkg; Pkg.test(test_args=["sparse", "linalg"])'  # the files with these words in their names
```

## Code layout

The source is split into layers. Each file uses only names defined in itself or in files included before it
(the include order in `src/HighPrecisionLinearAlgebra.jl`; checked by `test/layers.jl`), so any part can be read, replaced or tuned together with
the layers below it only.

| Layer | Files | Contents |
|---|---|---|
| core | `numbers.jl`, `threads.jl`, `fileio.jl`, `storage.jl`, `disk.jl` | in-place MPFR operations and element access, thread and memory helpers, `SymPacked`/`PackedMatrix`, matrices on disk |
| ozaki | `residues.jl`, `residue_products.jl`, `reconstruct.jl`, `ifma.jl` | Ozaki scheme II as separate parts: residues modulo primes → products of residues → reconstruction; AVX-512 IFMA kernels |
| products | `syrk.jl`, `gemm.jl`, `symmetric.jl` | symmetric trailing updates, `gemm_ozaki!`/`mul_ozaki`, `symv!` and other symmetric operations |
| factor | `triangular.jl`, `cholesky.jl`, `cholesky_left.jl`, `cholesky_ooc.jl`, `lu.jl`, `qr.jl`, `inverse.jl` | triangular solves, Cholesky (right-looking, left-looking, out-of-core), LU, QR, inverse |
| sparse | `plan.jl`, `kernels.jl`, `eliminate.jl`, `solve.jl` | order of a sparse elimination, sums rounded once for eight matrices at a time, sparse systems |
| eigen | `eigen_mt.jl`, `lowest.jl`, `refine.jl` | threaded direct eigensolver, lowest eigenpair by inverse iteration, Ogita–Aishima refinement |

For example, every residue product of the dgemm path is one call of `_residue_gemm!` (`ozaki/residue_products.jl`) on
Float64 arrays of residues, so another product kernel (GPU, INT8) is a change of that one function.

## Acknowledgments

This package is built on an initial project template generated using [Julia Package Factory](https://github.com/JuliaPackageFactory).
