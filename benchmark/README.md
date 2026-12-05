# Benchmarks

Time of one Cholesky factorization of a dense symmetric positive definite M × M matrix, in seconds.

- Machine: 2 × Intel Xeon Gold 6338 (with AVX-512 IFMA), Julia 1.12.6, 8 threads. The machine is shared, so the
  timings vary with its load.
- Matrix: S = 2I + R, with R symmetric and its entries uniform in (−1, 1)/M.
- "about" marks estimates: the time at the largest size measured, scaled as M³.

## Cholesky of this package (`chol_lower_crt_left!`)

| M | Float64x4 | BigFloat 256 bits | BigFloat 320 bits | BigFloat 500 bits |
|---:|---:|---:|---:|---:|
| 100 | 0.0053 s | 0.0063 s | 0.0075 s | 0.012 s |
| 1000 | 0.18 s | 0.23 s | 0.29 s | 0.35 s |
| 4000 | 3.0 s | 3.3 s | 4.1 s | 5.8 s |
| 8000 | 17 s | 17 s | 22 s | 30 s |
| 20000 | 202 s | 251 s | 289 s | 468 s |

On CPUs without AVX-512 IFMA the residue products are Float64 dgemms (`ifma=false`); the result is the same, and
the time at M = 8000 with BigFloat 256 bits is 22 s.

## Compared with other methods (BigFloat 256 bits)

| M | Standard library `cholesky!` (1 thread) | Naive, element by element (`chol_lower!`) | Blocked, right-looking (`chol_lower_ozaki!`) | This package (`chol_lower_crt_left!`) |
|---:|---:|---:|---:|---:|
| 100 | 0.036 s | 0.026 s | 0.011 s | 0.0063 s |
| 1000 | about 43 s | 7.7 s | 0.38 s | 0.23 s |
| 4000 | about 2800 s | about 490 s | 9.0 s | 3.3 s |
| 8000 | about 22000 s | about 4000 s | 57 s | 17 s |
| 20000 | about 340000 s | about 62000 s | about 880 s | 251 s |

- Naive: the textbook algorithm, one element at a time with MPFR operations that do not allocate, threaded over
  columns. It is the fastest for M below about 50.
- Right-looking: after each block of columns is factored, the whole remaining matrix is updated with matrix products
  (Ozaki scheme II), and every element of it is rounded back to BigFloat at each update.
- This package: each block of columns is computed from all the finished columns at once, from their residues, so
  every element of L is rounded back to BigFloat only once.

## Running

```shell
REPS=3 julia -t 8 --project=. benchmark/benchmark_cholesky.jl 1000,8000 bf256 left
julia -t 1 --project=. benchmark/benchmark_kernels.jl
```

`benchmark_cholesky.jl` takes the sizes, the type (`bfN` for BigFloat with N bits, `x4` for Float64x4) and the
methods (`stdlib`, `elementwise`, `right`, `left`, `left_dgemm`), and prints the best time of `REPS` runs (default 1)
and the time of each phase. `benchmark_kernels.jl` prints the cost of the single operations (MPFR arithmetic,
residues, residue products, reconstruction).
