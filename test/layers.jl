@testset "source layers" begin
    # Each source file may use only names defined in itself or in files included before it.
    src = joinpath(pkgdir(HighPrecisionLinearAlgebra), "src")
    files = [m.captures[1] for m in eachmatch(r"^include\(\"(.+)\"\)"m, read(joinpath(src, "HighPrecisionLinearAlgebra.jl"), String))]
    exprs = [Meta.parseall(read(joinpath(src, f), String); filename=f) for f in files]
    defname(e) = e isa Symbol ? e :
                 !(e isa Expr) ? nothing :
                 e.head in (:call, :where, :(::), :curly, :<:) ? defname(e.args[1]) : nothing
    function topdefs!(s, e)
        e isa Expr || return s
        if e.head in (:toplevel, :block); foreach(x -> topdefs!(s, x), e.args)
        elseif e.head === :macrocall; foreach(x -> topdefs!(s, x), e.args[2:end])
        elseif e.head in (:function, :(=)) && (n = defname(e.args[1])) isa Symbol && (e.head === :function || e.args[1] isa Expr); push!(s, n)
        elseif e.head === :struct; (n = defname(e.args[2])) isa Symbol && push!(s, n)
        elseif e.head === :const; topdefs!(s, e.args[1])
        elseif e.head === :(=) && e.args[1] isa Symbol; push!(s, e.args[1])
        end
        s
    end
    syms!(s, e) = (e isa Symbol ? push!(s, e) : e isa Expr && e.head !== :. && foreach(x -> syms!(s, x), e.args); s)
    owner = Dict{Symbol,Int}()
    for (i, e) in enumerate(exprs), n in topdefs!(Set{Symbol}(), e); get!(owner, n, i); end
    bad = String[]
    for (i, e) in enumerate(exprs), n in syms!(Set{Symbol}(), e)
        j = get(owner, n, 0)
        j > i && push!(bad, "$(files[i]) uses $n from $(files[j])")
    end
    isempty(bad) || foreach(println, bad)
    @test isempty(bad)
end
