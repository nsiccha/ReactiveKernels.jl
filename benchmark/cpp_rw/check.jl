using ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsPPL, BayesianRegressionModels
using Enzyme, ADTypes, LogDensityProblems, Test, Libdl, SHA
import Eigen_jll

const CHECK = get(ENV, "RK_RW_CHECK_OUTPUT", isempty(ARGS) ? mktempdir() : abspath(only(ARGS)))
const PLUGIN = ENV["RK_CPP_ENZYME_PLUGIN"]
mkpath(CHECK)
println("JULIA=", VERSION, " commit=", Base.GIT_VERSION_INFO.commit_short)
for pkg in (ReactiveKernels, ReactiveKernelsPPL, BayesianRegressionModels, Enzyme)
    println(nameof(pkg), " version=", pkgversion(pkg), " source=", pathof(pkg))
    println(nameof(pkg), " revision=", strip(read(`git -C $(pkgdir(pkg)) rev-parse HEAD`, String)))
end
println("NATIVE_ENZYME=", Enzyme.dogfood_libenzyme())
@assert Enzyme.dogfood_libenzyme().matches
println("STATIC_PLUGIN_SHA256=", bytes2hex(sha256(read(PLUGIN))))

# These retain the original dense-response and restricted-prior model blocks.
# Only the observation law is respelled, as BRM 0.3.0 requires.
function plain_model(d)
    @brm d begin
        sigma ~ Exponential(1)
        mu ~ 1 + rw(week)
        sd(mu, rw(week)) ~ Normal(0, 0.5)
        y .~ Normal.(mu, sigma)
    end
end
function restricted_model(d)
    @brm d begin
        sigma ~ Exponential(1)
        mu ~ 1 + rw(week)
        sd(mu, rw(week)) ~ restricted(Normal(0, 0.5); lower=0.0)
        y .~ Normal.(mu, sigma)
    end
end

# Test-only C descriptor serialization. Julia's pointer-rich arrays are not
# C descriptor arrays. Keep each newly packed buffer alive through the call.
struct VectorABI{T}
    data::Ptr{T}
    length::Int64
end
struct MatrixABI{T}
    data::Ptr{T}
    rows::Int64
    cols::Int64
end
pack(x::Number, keep) = x
pack(x::Union{Tuple,NamedTuple}, keep) = map(y -> pack(y, keep), Tuple(x))
pack(x::AbstractRange, keep) = pack(collect(x), keep)
function pack(x::Array, keep)
    a = eltype(x) <: Number ? x : map(y -> pack(y, keep), x)
    push!(keep, a)
    ndims(a) == 1 ? VectorABI(pointer(a), length(a)) : MatrixABI(pointer(a), size(a)...)
end

function compile_fixture(dir, entry)
    mkpath(dir)
    cpp, ll, ell, so = (joinpath(dir, "rw" * ext) for ext in (".cpp", ".ll", ".e.ll", ".so"))
    write(cpp, entry.source)
    write(joinpath(dir, "rw.h"), cpp_header(entry))
    eigen = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")
    boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    boost_flags = isempty(boost) ? `` : `-isystem $boost`
    clang = get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")
    opt = get(ENV, "RK_CPP_ENZYME_OPT", "opt-21")
    run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -isystem $eigen $boost_flags -S -emit-llvm $cpp -o $ll`)
    run(pipeline(`$opt -load-pass-plugin=$PLUGIN -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
        stderr=joinpath(dir, "enzyme.log")))
    run(`$clang -O2 -fPIC -shared $ell -o $so`)
    Libdl.dlopen(so)
end

function check_model(family, build, response)
    source = nothing
    header = nothing
    library = nothing
    maximum_error = 0.0
    try
        # nt=10 with one week is the reported zero-innovation case.
        # nt=61 adds groups; nt=1 checks a singleton observation and week.
        for (nt, single_week) in ((25, false), (10, true), (61, false), (1, true))
            week = single_week ? ones(Int, nt) : [div(t - 1, 7) + 1 for t in 1:nt]
            d = (; week, y=response(0.2 .* (1:nt) ./ nt))
            rk = RKBRMI(build(d))
            plan = rk_bound_plan(rk)
            n = rk.model.layout.total
            @test n == maximum(week) + 2
            println("CASE ", family, " nt=", nt, " weeks=", maximum(week), " coordinates=", n,
                " response_type=", typeof(d.y))
            entry = cpp_entry(rk.model, plan; want=:sampler, name=:rw_nested, gradient=:unconstrained)
            write(joinpath(CHECK, "$(family)_$(nt).cpp"), entry.source)
            if source === nothing
                source, header = entry.source, cpp_header(entry)
                library = compile_fixture(joinpath(CHECK, String(family)), entry)
            else
                @test entry.source == source
                @test cpp_header(entry) == header
            end
            data = entry_data(rk.model, plan)
            saved_data = deepcopy(data)
            native = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            for scale in (0.0, 1.0, -2.0)
                u = [scale * 0.1 * (0.3 + 0.1 * mod(i, 5)) for i in 1:n]
                expected_value, expected_gradient = LogDensityProblems.logdensity_and_gradient(native, u)
                values = merge((; unconstrained=u), data)
                keep = Any[]
                input = Ref(Tuple(pack(getproperty(values, key), keep) for key in entry.record.have))
                value, gradient = Ref(NaN), fill(NaN, n)
                saved = deepcopy(values)
                GC.@preserve keep values input begin
                    @test ccall(Libdl.dlsym(library, :rw_nested), Cint,
                        (Ptr{Cvoid}, Ref{Float64}), input, value) == 0
                    @test value[] ≈ expected_value rtol=2e-11 atol=2e-11
                    for repeat in 1:2
                        fill!(gradient, NaN)
                        @test ccall(Libdl.dlsym(library, :rw_nested_gradient), Cint,
                            (Ptr{Cvoid}, Ref{Float64}, Ptr{Float64}), input, value, gradient) == 0
                        @test value[] ≈ expected_value rtol=2e-11 atol=2e-11
                        @test gradient ≈ expected_gradient rtol=2e-10 atol=2e-10
                        @test values == saved
                    end
                end
                @test data == saved_data
                error = maximum(abs.(gradient .- expected_gradient))
                maximum_error = max(maximum_error, error)
                println("RESULT ", family, " nt=", nt, " scale=", scale,
                    " value=", value[], " value_error=", abs(value[] - expected_value),
                    " gradient_max_error=", error, " source_bytes=", sizeof(entry.source))
            end
        end
    finally
        library === nothing || Libdl.dlclose(library)
    end
    println("MAX_GRADIENT_ERROR ", family, " ", maximum_error)
end

@testset "BRM rw(week), runtime recursive C++ inputs" begin
    @testset "Dense response, original Normal prior" begin
        check_model(:dense, plain_model, collect)
    end
    @testset "Range response, original restricted Normal prior" begin
        check_model(:range, restricted_model, identity)
    end
end
