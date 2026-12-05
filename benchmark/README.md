# Benchmarks

Time of one Cholesky factorization of a dense symmetric positive definite M × M matrix.

- Machine: 2 × Intel Xeon Gold 6338 (with AVX-512 IFMA), Julia 1.12.6, 8 threads. The machine is shared, so the
  timings vary with its load.
- Matrix: S = 2I + R, with R symmetric and its entries uniform in (−1, 1)/M.

## `chol_lower_crt_left!`

| M | BigFloat 256 bits | BigFloat 320 bits | BigFloat 500 bits | Float64x4 |
|---:|---:|---:|---:|---:|
| 100 | 6.3 ms | 7.5 ms | 12 ms | 5.3 ms |
| 1000 | 0.23 s | 0.29 s | 0.35 s | 0.18 s |
| 4000 | 3.3 s | 4.1 s | 5.8 s | 3.0 s |
| 8000 | 17 s | 22 s | 31 s | 17 s |
| 20000 | 4.2 min | 4.8 min | 7.8 min | 3.4 min |

On CPUs without AVX-512 IFMA the residue products are Float64 dgemms (`ifma=false`); the result is the same and
the time at M = 8000 with 320 bits is 31 s.

## Compared with other methods (BigFloat 320 bits)

| M | `cholesky!` (standard library, 1 thread) | `chol_lower!` (unblocked, 8 threads) | `chol_lower_crt_left!` (8 threads) |
|---:|---:|---:|---:|
| 100 | 41 ms | 33 ms | 7.5 ms |
| 500 | 6.6 s | 1.0 s | 0.097 s |
| 1000 | — | 8.1 s | 0.29 s |

For M below about 50 the unblocked `chol_lower!` is the fastest.

## Running

```shell
REPS=3 julia -t 8 --project=. benchmark/benchmark_cholesky.jl 1000,8000 bf320 left
julia -t 1 --project=. benchmark/benchmark_kernels.jl
```

`benchmark_cholesky.jl` takes the sizes, the type (`bfN` for BigFloat with N bits, `x4` for Float64x4) and the
methods (`stdlib`, `elementwise`, `right`, `left`, `left_dgemm`), and prints the best time of `REPS` runs (default 1)
and the time of each phase of the left-looking factorization. `benchmark_kernels.jl` prints the cost of the single operations (MPFR arithmetic,
residues, residue products, reconstruction).
