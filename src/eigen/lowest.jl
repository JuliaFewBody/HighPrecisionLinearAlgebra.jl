# Lowest eigenpair of H x = E S x by shifted inverse iteration (P = L⁻¹HL⁻ᵀ is never formed).

"""
    lowest_eig_si(H, S, σ; x0, chol!, maxit=30, rounds=6, tol=10eps (of H's elements), work, lift, etol, etol_dx, prods)
        -> (E, x, nit, converged, σ) or nothing

Lowest eigenpair of H x = E S x (H, S symmetric, S positive definite) by shifted inverse iteration x ← (H − σS)⁻¹ S x.
σ must lie below the lowest eigenvalue so that H − σS is positive definite; otherwise `nothing` is returned and the
caller lowers σ. x is S-normalized and E is the Rayleigh quotient. Each iteration costs one S·vector product and one
triangular solve (xᵀHx follows from (H − σS) x_new = S x_old; only the final E uses H·vector directly).

Convergence: the change of x (largest component ratio) is below `tol` or stops shrinking (it has reached the rounding
level); since the error of E is the square of that of x, E is then at that level too. With `etol`, iteration also stops from the second
step once the change of E is ≤ etol while x shrinks fast (change ≤ 1e-3 of the previous) and is ≤ `etol_dx`.
The change of x shrinks by (E₁ − σ)/(E₂ − σ) per iteration, slowly if E₂ is close. When the measured rate predicts that a shift
closer to E saves more iterations than a new factorization costs, σ is moved there (E₁ is estimated from the decrease of E; the
factorization checks that σ is below it). If there is still no convergence within `maxit` iterations, σ is moved closer
(E − gap/f, f = 10, 3, 1.5). At most `rounds` − 1 moves of each kind.

- `chol!`: Cholesky that overwrites the lower triangle (`chol_lower!`, `chol_lower_ozaki!`, …).
- `work`: storage of H's shape (e.g. an unneeded factor) to hold H − σS without allocating another matrix.
- `prods::Ref`: receives (H x, S x) of the final x.
- `lift = (X, c)`: excited states. With X the converged lower eigenvectors (XᵀSX = I), B = H − σS + c·(SX)(SX)ᵀ moves
  them to E_m − σ + c; for c > σ − E_m, B is positive definite and the iteration converges to the lowest state not in X.

BigFloat: computed at the precision of H's elements, whatever `precision(BigFloat)` is (since 2026-12-12; review #3:
E and x had the global precision).
"""
function lowest_eig_si(H::AbstractMatrix{T}, S::AbstractMatrix{T}, σ::T; x0=nothing, chol! = chol_lower!,
                       maxit::Int=30, rounds::Int=6, tol=nothing, work=nothing, lift=nothing, etol=nothing, etol_dx=Inf, prods=nothing) where {T}
    T === BigFloat && !isempty(H) && _prec(H) != precision(BigFloat) &&
        return _at_prec(() -> lowest_eig_si(H, S, σ; x0, chol!, maxit, rounds, tol, work, lift, etol, etol_dx, prods), H)
    tol === nothing && (tol = 10eps(T))
    M = LinearAlgebra.checksquare(H)
    size(S) == (M, M) || throw(DimensionMismatch("S is $(size(S)), H is $M × $M"))
    work === nothing || size(work) == (M, M) || throw(DimensionMismatch("work is $(size(work)), H is $M × $M"))
    x0 === nothing || length(x0) == M || throw(DimensionMismatch("x0 has length $(length(x0)), H is $M × $M"))
    lift === nothing || size(lift[1], 1) == M || throw(DimensionMismatch("lift[1] has $(size(lift[1], 1)) rows, H is $M × $M"))
    SX = lift === nothing ? nothing : reduce(hcat, [symv!(Vector{T}(undef, M), S, lift[1][:, m]) for m in axes(lift[1], 2)])
    fillA!(A, σ) = (shifted_lower!(A, H, S, σ); SX === nothing || add_lowrank_lower!(A, SX, lift[2]); A)
    A = work === nothing ? shifted_lower(H, S, σ) : shifted_lower!(work, H, S, σ)
    SX === nothing || add_lowrank_lower!(A, SX, lift[2])
    chol!(A) || return nothing
    x = x0 === nothing ? T[one(T) for _ in 1:M] : T[T(v) for v in x0]
    Sx = symv!(Vector{T}(undef, M), S, x)
    s = sqrt(dot(x, Sx)); x = x ./ s; Sx = Sx ./ s
    E = T(Inf); Eprev = T(Inf); conv = false; nit = 0
    round = 1; moves = 0
    while true
        dxprev = Inf; ρprev = Inf; δ = 0.0
        for k in 1:maxit
            xold = x
            x = llt_solve!(fresh(Sx), A)                 # (H − σS) x_new = S x
            Sxn = symv!(Vector{T}(undef, M), S, x)
            xSx = dot(x, Sxn); E = σ + dot(x, Sx) / xSx  # x_newᵀ H x_new = σ x_newᵀ S x_new + x_newᵀ S x_old
            s = sqrt(xSx); x = x ./ s; Sx = Sxn ./ s
            nit += 1
            dx = Float64(maximum(abs, x - xold) / maximum(abs, x))
            # Do not compare the change of E with eps: with an ill-conditioned S the Rayleigh quotient fluctuates far above eps.
            conv = nit >= 2 && abs(E - Eprev) <= sqrt(sqrt(eps(T))) * abs(E) && (dx <= Float64(tol) || dx >= dxprev)
            conv |= etol !== nothing && nit >= 2 && abs(E - Eprev) <= etol && dx <= 1e-3 * dxprev && dx <= etol_dx
            conv && break
            ρ = dx / dxprev
            if k >= 4 && moves < rounds - 1
                δ = _closer_shift(Float64(E - σ), Float64(Eprev - E), ρ, ρprev, dx, Float64(tol), M)
                δ > 0 && break
            end
            Eprev = E; dxprev = dx; ρprev = ρ
        end
        conv && break
        if δ > 0
            moves += 1; gap = Float64(E - σ); ok = false
            while δ < gap / 1.5
                σn = E - T(δ)
                fillA!(A, σn)
                chol!(A) && (σ = σn; ok = true; break)
                δ *= 10
            end
            ok && continue
            fillA!(A, σ); chol!(A)                      # none factored: go on with the old shift, no more such moves
            moves = rounds
            continue
        end
        round == rounds && break
        round += 1
        gap = E - σ
        ok = false
        for f in (10.0, 3.0, 1.5)                      # rebuild in the same storage
            σn = E - gap / f
            fillA!(A, σn)
            chol!(A) && (σ = σn; ok = true; break)
        end
        if !ok                                          # none factored: restore the old shift and stop
            fillA!(A, σ); chol!(A)
            break
        end
    end
    Hx = symv!(Vector{T}(undef, M), H, x)
    E = dot(x, Hx) / dot(x, Sx)
    prods === nothing || (prods[] = (Hx, Sx))
    (E, x, nit, conv, σ)
end

"""
Distance δ below E of a shift worth a new factorization, or 0. `gap` = E − σ, `dE` the last decrease of E, ρ and `ρprev` the last two
ratios of the changes of x (`dx` is the last change). The rule depends only on the iterates, not on measured times.
"""
function _closer_shift(gap, dE, ρ, ρprev, dx, tol, M)
    (0 < ρ < 1 && dE > 0 && gap > 0 && abs(ρ - ρprev) <= 0.1 * (1 - ρ) + 0.02) || return 0.0
    left = log(tol / dx) / log(ρ)                       # iterations left with the present shift
    cost = 4 + M / 500                                  # a factorization in units of iterations (measured: 5–8 at M = 2000)
    left > cost + 2 || return 0.0
    err = dE * ρ^2 / (1 - ρ^2)                          # E − E₁ if E decreases geometrically (by ρ² per iteration)
    δ = max(10err, gap / 1000)
    δ < gap / 3 || return 0.0
    Δ = gap * (1 / ρ - 1)                               # E₂ − E₁ from the rate
    left > cost + log(tol / dx) / log(δ / (δ + Δ)) ? δ : 0.0
end
