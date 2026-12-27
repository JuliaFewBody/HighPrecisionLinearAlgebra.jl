# Julia compiles a function together with all functions that inference finds in it. The AVX-512 IFMA instructions cannot be compiled for a
# CPU without them (LLVM: "Cannot select ... VPMADD52H", Julia 1.13 on a Xeon W-2155, 2026-12-27), so no entry point may reach them except through `_late`.
@testset "IFMA instructions are not reached by inference" begin
    "The first function with an IFMA instruction among those that a call with these argument types is compiled with; nothing: there is none."
    function reaches_ifma(tt)
        todo = Any[tt]; seen = Base.IdSet{Any}(); n = 0
        while !isempty(todo)
            t = pop!(todo); t in seen && continue; push!(seen, t)
            for (ci, _) in Base.code_typed_by_type(t), x in ci.code
                while x isa Expr && x.head === :(=); x = x.args[2]; end
                x isa Expr || continue
                if x.head === :foreigncall
                    occursin("vpmadd52", string(x.args[1])) && return t
                elseif x.head === :invoke
                    m = x.args[1]; m isa Core.CodeInstance && (m = m.def); m isa Core.MethodInstance && m.def.module === HP && push!(todo, m.specTypes)
                elseif x.head === :new                              # a closure without arguments: the work of a task
                    c = x.args[1]; c isa GlobalRef && (c = getglobal(c.mod, c.name))
                    c isa DataType && c <: Function && isconcretetype(c) && parentmodule(c) === HP && !isempty(Base._methods_by_ftype(Tuple{c}, -1, Base.get_world_counter())) && push!(todo, Tuple{c})
                end
            end
        end
        nothing
    end
    @test Sys.ARCH !== :x86_64 || reaches_ifma(Tuple{typeof(HP._mulmod52),HP._NT8,HP._NT8,HP._NT8,HP._NT8}) !== nothing
    # On a CPU with IFMA, WideFloats.jl is compiled with these instructions, and every function may use its products.
    HP.WideFloats.IFMA || for T in (Float64x2, Float64x4, HP.WideFloat{6}, HP.WideFloat{11}, BigFloat, Complex{Float64x4}, Complex{HP.WideFloat{6}}, Complex{BigFloat})
        M = Matrix{T}; V = Vector{T}; H = Hermitian{T,M}; P = Vector{Int}; L = LowerTriangular{T,M}; cx = T <: Complex
        calls = [(*, M, M), (*, M, V), (*, L, M), (*, H, M), (*, Adjoint{T,M}, M), (mul!, M, M, M, Int, Int), (\, M, V), (\, M, M), (\, L, M), (\, L, V), (lu, M), (qr, M),
                 (qr, M, ColumnNorm), (cholesky, H), (eigen, H), (eigvals, H), (eigen, H, H), (eigen, M), (svd, M), (svdvals, M), (inv, M), (gemm_ozaki!, M, M, M), (lu_ozaki!, M),
                 (lu_solve!, M, M, P), (qr_ozaki!, M), (chol_lower_ozaki!, M), (chol_lower_crt_left!, M), (trsm_lower_ozaki!, M, M), (llt_solve!, V, M), (eigen_refine, M), (svd_refine, M)]
        cx || append!(calls, [(chol_lower!, M), (inv_ozaki, M), (lowest_eig_si, M, M), (HP.eigen_mt, H)])
        for c in calls
            tt = Tuple{typeof(c[1]),c[2:end]...}; r = reaches_ifma(tt)
            r === nothing || println("reached from ", tt, ": ", r)
            @test r === nothing
        end
    end
end
