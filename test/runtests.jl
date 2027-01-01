# Every test file runs in its own process, several at a time: most of the time is compilation, which one process does one after the other.
#   Pkg.test("HighPrecisionLinearAlgebra")                                    all files
#   Pkg.test("HighPrecisionLinearAlgebra"; test_args=["sparse", "linalg"])    the files whose names contain one of these words
# HPLA_TEST_JOBS: number of processes (default: one per CPU, at most 4). One file alone, in an environment with the packages of
# test/Project.toml: julia -e 'include("test/setup.jl"); include("test/sparse.jl")'
using HighPrecisionLinearAlgebra
const FILES = [                      # the longest ones first
    "linalg_eigen.jl", "scaled_values.jl", "triangular_forms.jl", "eigen_cluster.jl", "factor_review.jl", "wide_products.jl", "parallel_wide.jl", "threads_paths.jl", "complex.jl", "linalg_qr.jl",
    "linalg_structured.jl", "products.jl", "linalg_lu.jl", "complex_factor.jl", "qr_left.jl", "batch.jl", "linalg_chol.jl", "refine.jl", "cholesky.jl",
    "numbertypes.jl", "linalg_mul.jl", "linalg_eigen_general.jl", "cholesky_wide.jl", "sparse.jl", "linalg_eigen_gen.jl", "lu_left.jl", "storage.jl",
    "cholesky_left_sme.jl", "linalg_qrcp.jl", "gemm_review.jl", "int8.jl", "wide_packed.jl", "bigfloat_entry.jl", "gemm_memory.jl", "ifma_reach.jl", "solve_refine.jl", "layers.jl"]
sort(setdiff(filter(endswith(".jl"), readdir(@__DIR__)), ["runtests.jl", "setup.jl"])) == sort(FILES) || error("the list FILES does not match the folder")

function run_file(f)
    code = "include($(repr(joinpath(@__DIR__, "setup.jl")))); include($(repr(joinpath(@__DIR__, f))))"
    cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -e $code`, "JULIA_PROJECT" => Base.active_project(),
                 "JULIA_LOAD_PATH" => join(LOAD_PATH, Sys.iswindows() ? ';' : ':'), "OPENBLAS_NUM_THREADS" => get(ENV, "OPENBLAS_NUM_THREADS", "1"))
    log = IOBuffer(); t = @elapsed p = run(pipeline(ignorestatus(cmd); stdout=log, stderr=log))
    success(p), t, String(take!(log))
end

files = isempty(ARGS) ? FILES : filter(f -> any(w -> occursin(w, f), ARGS), FILES)
isempty(files) && error("no test file for $ARGS")
jobs = something(tryparse(Int, get(ENV, "HPLA_TEST_JOBS", "")), clamp(Sys.CPU_THREADS, 1, 4))
println("Julia $VERSION, $(Sys.cpu_info()[1].model), $(HighPrecisionLinearAlgebra.cpu_features()), $jobs processes")
failed = String[]; out = ReentrantLock()
@time asyncmap(files; ntasks=jobs) do f
    ok, t, log = run_file(f)
    lock(out) do
        println("── $f: ", ok ? "passed" : "FAILED", ", $(round(Int, t)) s\n", log); flush(stdout)
        ok || push!(failed, f)
    end
end
isempty(failed) || error("failed: ", join(failed, ", "))
