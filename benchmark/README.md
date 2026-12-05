# Benchmarks

Time of one Cholesky factorization of a dense symmetric positive definite M × M matrix, in seconds.

- Machine: 2 × Intel Xeon Gold 6338 (with AVX-512 IFMA), Julia 1.12.6, 8 threads. The machine is shared, so the
  timings vary with its load.
- Matrix: S = 2I + R, with R symmetric and its entries uniform in (−1, 1)/M, given at full precision.
- "est." marks estimates: the time at the largest size measured with that method, scaled as M³.

## This package (`chol_lower_crt_left!`)

![Time of chol_lower_crt_left! against M for the four types, with IFMA and with FP64 residue products](cholesky_time.svg)

Solid lines: AVX-512 IFMA residue products (the default on CPUs that have them). Dashed lines: Float64 dgemm residue
products (`ifma=false`, used on other CPUs).

### IFMA

| M | Float64x4 | BigFloat 256 bits | BigFloat 320 bits | BigFloat 500 bits |
|---:|---:|---:|---:|---:|
| 10 | 0.00036 s | 0.00037 s | 0.00045 s | 0.00055 s |
| 20 | 0.00063 s | 0.00071 s | 0.00092 s | 0.0012 s |
| 50 | 0.0027 s | 0.0027 s | 0.0027 s | 0.0043 s |
| 100 | 0.0053 s | 0.0063 s | 0.0075 s | 0.012 s |
| 200 | 0.017 s | 0.020 s | 0.024 s | 0.039 s |
| 500 | 0.062 s | 0.084 s | 0.11 s | 0.14 s |
| 1000 | 0.16 s | 0.21 s | 0.29 s | 0.35 s |
| 2000 | 0.70 s | 0.85 s | 1.0 s | 1.3 s |
| 3000 | 1.5 s | 1.7 s | 2.1 s | 3.2 s |
| 4000 | 3.0 s | 3.3 s | 4.1 s | 5.8 s |
| 6000 | 8.1 s | 9.2 s | 9.8 s | 10 s |
| 8000 | 17 s | 17 s | 22 s | 30 s |
| 12000 | 49 s | 62 s | 74 s | 105 s |
| 16000 | 86 s | 126 s | 154 s | 226 s |
| 20000 | 202 s | 251 s | 289 s | 468 s |

### FP64 (`ifma=false`)

| M | Float64x4 | BigFloat 256 bits | BigFloat 320 bits | BigFloat 500 bits |
|---:|---:|---:|---:|---:|
| 10 | 0.00043 s | 0.00036 s | 0.00043 s | 0.00057 s |
| 20 | 0.00072 s | 0.00064 s | 0.00086 s | 0.0010 s |
| 50 | 0.0021 s | 0.0019 s | 0.0025 s | 0.0042 s |
| 100 | 0.0050 s | 0.0064 s | 0.0068 s | 0.012 s |
| 200 | 0.016 s | 0.021 s | 0.024 s | 0.042 s |
| 500 | 0.070 s | 0.082 s | 0.12 s | 0.15 s |
| 1000 | 0.22 s | 0.32 s | 0.37 s | 0.47 s |
| 2000 | 0.99 s | 1.2 s | 1.4 s | 1.8 s |
| 3000 | 2.3 s | 2.7 s | 3.4 s | 4.5 s |
| 4000 | 5.0 s | 5.3 s | 6.6 s | 8.9 s |
| 6000 | 11 s | 13 s | 15 s | 15 s |
| 8000 | 23 s | 22 s | 31 s | 50 s |
| 12000 | 61 s | 82 s | 98 s | 148 s |
| 16000 | 156 s | 172 s | 202 s | 330 s |
| 20000 | 270 s | 239 s | 414 s | 636 s |

## Compared with other libraries

### Methods

- **This package (IFMA)**: `chol_lower_crt_left!` with AVX-512 IFMA residue products.
- **This package (FP64)**: `chol_lower_crt_left!(S; ifma=false)`, with Float64 dgemm residue products, used on CPUs
  without AVX-512 IFMA. The result is the same.
- **MPLAPACK 3.0.1 `Rpotrf`**: the MPFR back end for BigFloat and the QD back end (`qd_real`, about 212 bits) for
  Float64x4, with OpenMP on 8 threads.
- **Arb `arb_mat_cho`** (FLINT 3.6.0): ball arithmetic, one thread. The Float64x4 column uses 212 bits.
- **GenericLinearAlgebra.jl** 0.4.2: the fastest of `cholUnblocked!`, `cholBlocked!` and `cholRecursive!` at each size.
  These routines use one thread.

FLINT's `nfloat` matrices have no Cholesky factorization, so they are not compared.

#### Float64x4

| M | This package (IFMA) | This package (FP64) | MPLAPACK `Rpotrf` | Arb `arb_mat_cho` | GenericLinearAlgebra.jl |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.062 s | 0.070 s | 1.8 s | 2.5 s | 3.4 s |
| 1000 | 0.16 s | 0.22 s | 9.6 s | 19 s | 30 s |
| 2000 | 0.70 s | 0.99 s | 54 s | est. 150 s | est. 240 s |
| 4000 | 3.0 s | 5.0 s | est. 430 s | est. 1200 s | est. 1900 s |
| 8000 | 17 s | 23 s | est. 3500 s | est. 9600 s | est. 15000 s |
| 20000 | 202 s | 270 s | est. 54000 s | est. 150000 s | est. 240000 s |

#### BigFloat 256 bits

| M | This package (IFMA) | This package (FP64) | MPLAPACK `Rpotrf` | Arb `arb_mat_cho` | GenericLinearAlgebra.jl |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.084 s | 0.082 s | 2.6 s | 2.2 s | 6.3 s |
| 1000 | 0.21 s | 0.32 s | 18 s | 21 s | 52 s |
| 2000 | 0.85 s | 1.2 s | 125 s | 145 s | est. 410 s |
| 4000 | 3.3 s | 5.3 s | est. 1000 s | est. 1200 s | est. 3300 s |
| 8000 | 17 s | 22 s | est. 8000 s | est. 9300 s | est. 27000 s |
| 20000 | 251 s | 239 s | est. 120000 s | est. 150000 s | est. 410000 s |

#### BigFloat 320 bits

| M | This package (IFMA) | This package (FP64) | MPLAPACK `Rpotrf` | Arb `arb_mat_cho` | GenericLinearAlgebra.jl |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.11 s | 0.12 s | 2.5 s | 2.9 s | 8.9 s |
| 1000 | 0.29 s | 0.37 s | 15 s | 23 s | 71 s |
| 2000 | 1.0 s | 1.4 s | 129 s | 167 s | est. 560 s |
| 4000 | 4.1 s | 6.6 s | est. 1000 s | est. 1300 s | est. 4500 s |
| 8000 | 22 s | 31 s | est. 8200 s | est. 11000 s | est. 36000 s |
| 20000 | 289 s | 414 s | est. 130000 s | est. 170000 s | est. 560000 s |

#### BigFloat 500 bits

| M | This package (IFMA) | This package (FP64) | MPLAPACK `Rpotrf` | Arb `arb_mat_cho` | GenericLinearAlgebra.jl |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.14 s | 0.15 s | 3.0 s | 4.2 s | 7.4 s |
| 1000 | 0.35 s | 0.47 s | 19 s | 36 s | 69 s |
| 2000 | 1.3 s | 1.8 s | 140 s | 247 s | est. 560 s |
| 4000 | 5.8 s | 8.9 s | est. 1100 s | est. 2000 s | est. 4400 s |
| 8000 | 30 s | 50 s | est. 8900 s | est. 16000 s | est. 36000 s |
| 20000 | 468 s | 636 s | est. 140000 s | est. 250000 s | est. 560000 s |

## Running

```shell
REPS=3 julia -t 8 --project=. benchmark/benchmark_cholesky.jl 1000,8000 bf256 left left_dgemm
julia -t 1 --project=. benchmark/benchmark_kernels.jl
```

`benchmark_cholesky.jl` takes the sizes, the type (`bfN` for BigFloat with N bits, `xN` for Float64xN) and the
methods (`stdlib`, `elementwise`, `right`, `left`, `left_dgemm`), and prints the best time of `REPS` runs (default 1)
and the time of each phase. `benchmark_kernels.jl` prints the cost of the single operations (MPFR arithmetic,
residues, residue products, reconstruction).
