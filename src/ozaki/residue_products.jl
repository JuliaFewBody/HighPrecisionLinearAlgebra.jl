# Ozaki scheme with residues, part 2: products of residues. For each prime p_m, G[:, :, m] = FAᵀ FB with the
# symmetric residues F[k, i, m] from residues.jl; the sums are exact in Float64 (K((p−1)/2)² < 2^53). Every residue
# product of the dgemm path goes through `_residue_gemm!`, so another kernel (GPU, INT8, …) is a change of this one
# function; the callers (products/, factor/cholesky_left.jl) only choose the blocks and run them in parallel tasks,
# one BLAS thread each. The IFMA path (ifma.jl) has its own layout and kernel.

"""
    _residue_gemm!(G, FA, FB, β=0.0) -> G

G ← FAᵀ FB + β G for one prime (Float64 matrices of residues; K × m, K × n and m × n). Exact as long as the sums stay
below 2^53, which the choice of primes guarantees for β ∈ {0, 1} and the inner lengths used by the callers.
"""
@inline _residue_gemm!(G, FA, FB, β::Float64=0.0) = BLAS.gemm!('T', 'N', 1.0, FA, FB, β, G)
