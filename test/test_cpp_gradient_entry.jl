module CppGradientEntryTests
# `cpp_source(...; gradient = ports)`: the value-and-gradient entry that asks
# static Enzyme for the ordinary reverse derivative (src/cpp_gradient.jl).
# Gradients are checked against their closed forms, an independent reference.
# The compiled checks run only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin; `RK_CPP_BOOST_INCLUDE` names Boost's headers if the compiler
# does not find them (the internal `digamma` uses Boost.Math).
using ReactiveKernels, SpecialFunctions, Test, Libdl

@kernel ge_model(q::Vector{Float64}, w::Float64, n::Int64, on::Bool) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += w * loggamma(q[i] + 3.0)
        end
        on ? s - n * q[1] * q[1] : s
    end
end
@kernel ge_model32(q::Vector{Float32}, w::Float32) = begin
    lp = begin
        s = 0.0f0
        for i in 1:length(q)
            s += w * loggamma(q[i] + 3.0f0)
        end
        s
    end
end
@kernel ge_plain(q::Vector{Float64}, s::Float64) = begin
    lp = begin
        v = 0.0
        for i in 1:length(q)
            v += s * q[i] * q[i]
        end
        v
    end
end
@kernel ge_vector(q::Vector{Float64}) = begin
    r = q .* 2.0
end
@kernel ge_tuple(t::Tuple{Float64,Float64}) = begin
    y = t[1] * t[2]
end

const GE_PREPARED = Dict{Any,Any}()
native(spec, args...) = get!(() -> prepare(spec; want = :lp), GE_PREPARED, spec)(args...)

ge_value(q, w, n, on) = sum(w * loggamma(x + 3) for x in q; init = 0.0) - (on ? n * q[1]^2 : 0.0)
ge_dq(q, w, n, on) = [w * digamma(q[i] + 3) - (on && i == 1 ? 2n * q[1] : 0.0) for i in eachindex(q)]

@testset "cpp_source gradient entries" begin
    model = cpp_source(ge_model; want = :lp, name = :ge, runtime = :portable, gradient = :q)
    header = cpp_header(model)
    @test occursin("int ge(const double* rk_q_data, int64_t rk_q_size, double rk_w, int64_t rk_n, bool rk_on, double* rk_result_data);", header)
    @test occursin("int ge_gradient(const double* rk_q_data, int64_t rk_q_size, double rk_w, int64_t rk_n, bool rk_on, double* rk_result_data, double* rk_q_gradient);", header)
    # Ordinary static activity: the active port is duplicated, all else constant.
    @test occursin("enzyme_dup, rk_q_data, rk_q_gradient, enzyme_const, rk_q_size, enzyme_const, &rk_w_input", model)
    @test occursin("__enzyme_autodiff_rk_gradient(", model)
    # Enzyme's derivative of `lgamma` calls `digamma`; the source keeps an
    # internal one, and no `digammaf` without a Float32 log-gamma.
    @test occursin("__attribute__((used)) static double digamma(double x) { return rk_cpp::digamma(x); }", model)
    @test !occursin("digammaf", model)
    @test model == cpp_source(ge_model; want = :lp, name = :ge, runtime = :portable, gradient = :q)
    # Without `gradient` the source is the primal alone.
    primal = cpp_source(ge_model; want = :lp, name = :ge, runtime = :portable)
    @test !occursin("_gradient", primal) && !occursin("enzyme", primal)
    @test !occursin("digamma", primal)
    # Derivatives follow the order `gradient` names the ports in.
    ordered = cpp_source(ge_model; want = :lp, name = :gw, runtime = :portable, gradient = (:w, :q))
    @test occursin("double* rk_result_data, double* rk_w_gradient, double* rk_q_gradient);", cpp_header(ordered))
    model32 = cpp_source(ge_model32; want = :lp, name = :ge32, runtime = :portable, gradient = :q)
    @test occursin("int ge32_gradient(const float* rk_q_data, int64_t rk_q_size, float rk_w, float* rk_result_data, float* rk_q_gradient);", cpp_header(model32))
    @test occursin("static float digammaf(float x)", model32)
    plain = cpp_source(ge_plain; want = :lp, name = :gp, runtime = :portable, gradient = (:q, :s))
    @test !occursin("digamma", plain) && !occursin("boost", plain)

    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :exceptions, gradient = :q)
    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = :zz)
    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = (:q, :q))
    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = ("q",))
    @test_throws CppEmissionError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = :n)
    @test_throws CppEmissionError cpp_source(ge_vector; want = :r, runtime = :portable, gradient = :q)
    @test_throws CppEmissionError cpp_source(ge_tuple; want = :y, runtime = :portable, gradient = :t)

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    flags = isempty(boost) ? String[] : ["-isystem", boost]
    mktempdir() do dir
        file = joinpath(dir, "entries.cpp")
        # The sources are one translation unit, as a consumer includes them.
        write(file, model * ordered * model32 * plain)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $flags -S -emit-llvm $file -o $(joinpath(dir, "p.ll"))`)
        ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
            stderr = joinpath(dir, "enzyme.log")))
        ok || error("static Enzyme failed:\n" * read(joinpath(dir, "enzyme.log"), String))
        ir = read(joinpath(dir, "e.ll"), String)
        # Enzyme resolved its derivative's `digamma` to the internal definitions.
        @test !occursin(r"declare [^\n]*@digamma\(", ir)
        @test !occursin(r"declare [^\n]*@digammaf\(", ir)
        @test !occursin(r"call [^\n]*@__enzyme_autodiff", ir)
        run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
        library = joinpath(dir, "entries." * Libdl.dlext)
        run(`$clang -shared -fPIC $(joinpath(dir, "o.bc")) -o $library`)
        # Nothing but the entries is exported: the `digamma`s stay internal.
        exported = filter(l -> occursin(r" T ", l), readlines(`nm -D --defined-only $library`))
        @test sort!([split(l)[end] for l in exported]) ==
            ["ge", "ge32", "ge32_gradient", "ge_gradient", "gp", "gp_gradient", "gw", "gw_gradient"]
        handle = Libdl.dlopen(library)
        try
            ge, ge_gradient = Libdl.dlsym(handle, :ge), Libdl.dlsym(handle, :ge_gradient)
            for (q, w, n, on) in (([0.5, 1.5, 2.5], 2.0, 4, true), ([0.5, 1.5, 2.5], 2.0, 4, false),
                                  ([-0.25], 0.5, 3, true), (Float64[], 1.0, 2, false),
                                  (collect(range(-2.5, 7.0; length = 17)), 1.25, 1, true))
                on && isempty(q) && continue
                value, dq = Ref(NaN), fill(NaN, length(q))
                status = ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                    q, length(q), w, n, on, value, dq)
                @test status == 0
                primal = Ref(NaN)
                @test ccall(ge, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}),
                    q, length(q), w, n, on, primal) == 0
                # The entry's value is the primal's, bit for bit; C's `lgamma`
                # and Julia's `loggamma` may differ in the last bit.
                @test value[] === primal[]
                @test value[] ≈ native(ge_model, q, w, n, on) rtol = 1e-14
                @test value[] ≈ ge_value(q, w, n, on) rtol = 1e-14
                @test dq ≈ ge_dq(q, w, n, on) rtol = 1e-13 atol = 1e-14
            end
            # An error: the status comes back, the value is unchanged and the
            # gradient is exactly zero (log-gamma of -0.5 has a negative gamma).
            q, value, dq = [-3.5, 1.0], Ref(-1.0), fill(7.0, 2)
            @test ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                q, 2, 2.0, 4, true, value, dq) == 4
            @test value[] == -1.0 && dq == [0.0, 0.0]
            @test ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ptr{Float64}, Ptr{Float64}),
                [1.0], 1, 2.0, 4, true, C_NULL, [0.0]) == 1
            @test ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                [1.0], 1, 2.0, 4, true, Ref(0.0), C_NULL) == 1

            q, w = [0.5, 1.5, 2.5], 2.0
            value, dw, dq = Ref(NaN), Ref(NaN), fill(NaN, 3)
            @test ccall(Libdl.dlsym(handle, :gw_gradient), Cint,
                (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ref{Float64}, Ptr{Float64}),
                q, 3, w, 4, true, value, dw, dq) == 0
            @test dw[] ≈ sum(loggamma.(q .+ 3)) rtol = 1e-14
            @test dq ≈ ge_dq(q, w, 4, true) rtol = 1e-13

            q32, w32 = Float32[0.5, 1.5, 2.5], 2.0f0
            value32, dq32 = Ref(NaN32), fill(NaN32, 3)
            @test ccall(Libdl.dlsym(handle, :ge32_gradient), Cint,
                (Ptr{Float32}, Int64, Float32, Ref{Float32}, Ptr{Float32}), q32, 3, w32, value32, dq32) == 0
            @test value32[] ≈ native(ge_model32, q32, w32) rtol = 1e-6
            @test dq32 ≈ w32 .* digamma.(q32 .+ 3.0f0) rtol = 1e-6

            q, s = [1.0, -2.0, 0.5], 1.5
            value, dq, ds = Ref(NaN), fill(NaN, 3), Ref(NaN)
            @test ccall(Libdl.dlsym(handle, :gp_gradient), Cint,
                (Ptr{Float64}, Int64, Float64, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                q, 3, s, value, dq, ds) == 0
            @test value[] == native(ge_plain, q, s)
            @test dq == 2s .* q
            @test ds[] ≈ sum(abs2, q) rtol = 1e-15
        finally
            Libdl.dlclose(handle)
        end
    end
end
end
