module CppUnaryOperatorTests
# Julia's one-operand `*`, `+`, `&`, `|` and `xor` return their operand, and
# `+` of a Bool is an Int. `cpp_source` spelled them as C++ operators, which
# read as a dereference (`(*n)` did not compile), an address-of (`(&)(false)`
# compiled to `true`), no expression (`|`, `xor`) and a promotion to `int`
# (`+` of a Bool). Snag unary-multiplica-9c7a936d: BRM's generated product of
# a vector geometry's one shape extent is `*(n)`.

using ReactiveKernels, Test, Libdl, Enzyme

@kernel integer_product(n::Int64) = *(n)
@kernel floating_product(x::Float64) = *(x)
@kernel int32_identities(m::Int32) = *(m) + +(m) + (m & m) + (&)(m) + |(m) + xor(m) - -(m)
@kernel uint64_identities(u::UInt64) = *(u) + +(u) + (&)(u) + |(u) + xor(u)
@kernel float32_identities(x::Float32) = *(x) + +(x) - -(x)
@kernel bool_times(b::Bool) = *(b)
@kernel bool_and(b::Bool) = (&)(b)
@kernel bool_or(b::Bool) = |(b)
@kernel bool_xor(b::Bool) = xor(b)
@kernel bool_plus(b::Bool) = +(b)
@kernel bool_minus(b::Bool) = -(b)
@kernel sign_float64(x::Float64) = sign(x)
@kernel sign_float32(x::Float32) = sign(x)
@kernel sign_int64(x::Int64) = sign(x)
@kernel sign_int32(x::Int32) = sign(x)
@kernel sign_uint64(x::UInt64) = sign(x)
@kernel sign_uint32(x::UInt32) = sign(x)
@kernel sign_bool(x::Bool) = sign(x)
# `+` of a Bool, an Int64, stored into an Int64 vector.
@kernel bool_plus_store(b::Vector{Bool}) = begin
    r = begin
        out = zeros(Int64, length(b))
        for i in eachindex(b)
            out[i] = +(b[i])
        end
        out
    end
end
@kernel complex_identities(x::Float64, y::Float64) = begin
    result = begin
        z = Complex(x, y)
        w = *(z) + +(z)
        real(w) + 10.0 * imag(w)
    end
end
# One emitted loop for every length; ordinary reverse passes through each
# one-operand call.
@kernel unary_density(u::Vector{Float64}, s::Float64) = begin
    lp = begin
        t = 0.0
        for i in eachindex(u)
            t += *(s * u[i]) * +(u[i])
        end
        *(t)
    end
end

const SCALARS = (
    (:integer_product, integer_product, (Int64,), Int64, [(-3,), (0,), (3,), (typemax(Int64),)]),
    (:floating_product, floating_product, (Float64,), Float64, [(-1.5,), (0.0,), (1.5,), (Inf,), (NaN,)]),
    (:int32_identities, int32_identities, (Int32,), Int32, [(Int32(-7),), (Int32(0),), (typemax(Int32),)]),
    (:uint64_identities, uint64_identities, (UInt64,), UInt64, [(UInt64(0),), (UInt64(5),), (typemax(UInt64),)]),
    (:float32_identities, float32_identities, (Float32,), Float32, [(-2.5f0,), (0.0f0,), (1.25f0,)]),
    (:bool_times, bool_times, (Bool,), Bool, [(false,), (true,)]),
    (:bool_and, bool_and, (Bool,), Bool, [(false,), (true,)]),
    (:bool_or, bool_or, (Bool,), Bool, [(false,), (true,)]),
    (:bool_xor, bool_xor, (Bool,), Bool, [(false,), (true,)]),
    (:bool_plus, bool_plus, (Bool,), Int64, [(false,), (true,)]),
    (:bool_minus, bool_minus, (Bool,), Int64, [(false,), (true,)]),
    (:sign_float64, sign_float64, (Float64,), Float64, [(-Inf,), (-1.5,), (-0.0,), (0.0,), (1.5,), (Inf,), (NaN,)]),
    (:sign_float32, sign_float32, (Float32,), Float32, [(-Inf32,), (-0.0f0,), (0.0f0,), (1.5f0,), (Inf32,), (NaN32,)]),
    (:sign_int64, sign_int64, (Int64,), Int64, [(typemin(Int64),), (Int64(0),), (typemax(Int64),)]),
    (:sign_int32, sign_int32, (Int32,), Int32, [(typemin(Int32),), (Int32(0),), (typemax(Int32),)]),
    (:sign_uint64, sign_uint64, (UInt64,), UInt64, [(UInt64(0),), (typemax(UInt64),)]),
    (:sign_uint32, sign_uint32, (UInt32,), UInt32, [(UInt32(0),), (typemax(UInt32),)]),
    (:sign_bool, sign_bool, (Bool,), Bool, [(false,), (true,)]),
    (:complex_identities, complex_identities, (Float64, Float64), Float64, [(0.5, -2.0), (-1.0, 3.0)]),
)
# `ccall` types must be static: each case's types are spliced into its call.
@generated exceptions_call(fn, ::Type{T}, args...) where {T} =
    :(ccall(fn, $T, ($(args...),), $((:(args[$i]) for i in eachindex(args))...)))
@generated portable_call(fn, out::Base.RefValue{T}, args...) where {T} =
    :(ccall(fn, Cint, ($(args...), Ref{$T}), $((:(args[$i]) for i in eachindex(args))...), out))
const VECTORS = (Float64[], [0.25], [-1.0, 2.0], fill(0.5, 31))
const FLAGS = (Bool[], [false], [true, false, true])

@testset "C++ one-operand operators keep Julia's values and types" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            sources = [cpp_source(case[2]; name = case[1], runtime) for case in SCALARS]
            push!(sources, cpp_source(bool_plus_store; want = :r, name = :bool_plus_store, runtime))
            push!(sources, cpp_source(unary_density; want = :lp, name = :unary_density, runtime))
            mktempdir() do dir
                file, library = joinpath(dir, "unary.cpp"), joinpath(dir, "unary." * Libdl.dlext)
                write(file, join(sources, "\n"))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, spec, types, T, points) in SCALARS
                        fn, native = Libdl.dlsym(handle, name), prepare(spec)
                        for args in points
                            expected = native(args...)
                            if runtime === :portable
                                out = Ref{T}(zero(T))
                                @test portable_call(fn, out, args...) == 0
                                actual = out[]
                            else
                                actual = exceptions_call(fn, T, args...)
                            end
                            @test typeof(actual) === typeof(expected) === T
                            @test isequal(actual, expected)
                        end
                    end
                    density, native_density = Libdl.dlsym(handle, :unary_density), prepare(unary_density)
                    for u in VECTORS
                        before = copy(u)
                        if runtime === :portable
                            lp = Ref(91.0)
                            @test ccall(density, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}),
                                        u, length(u), 1.5, lp) == 0
                            lp = lp[]
                        else
                            lp = ccall(density, Float64, (Ptr{Float64}, Int64, Float64), u, length(u), 1.5)
                        end
                        @test isequal(lp, native_density(u, 1.5))
                        @test isequal(u, before)
                    end
                    store, native_store = Libdl.dlsym(handle, :bool_plus_store), prepare(bool_plus_store; want = :r)
                    for b in FLAGS
                        out = fill(Int64(-7), 4)
                        if runtime === :portable
                            len = Ref{Int64}(-1)
                            @test ccall(store, Cint, (Ptr{Bool}, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                                        b, length(b), out, length(out), len) == 0
                            len = len[]
                        else
                            len = ccall(store, Int64, (Ptr{Bool}, Int64, Ptr{Int64}, Int64),
                                        b, length(b), out, length(out))
                        end
                        @test len == length(b)
                        @test out[1:len] == native_store(b) == Int64.(b)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# `/` has no one-operand method and a one-operand comparison is a function
# (`Base.Fix2`): neither is a C++ value, so emission refuses rather than
# writing `(<x)`.
@kernel unary_comparison(x::Float64) = <(x)
@testset "C++ one-operand comparisons are refused" begin
    @test prepare(unary_comparison)(1.0) isa Base.Fix2
    err = try cpp_source(unary_comparison); nothing catch e; e end
    @test err isa CppEmissionError
    @test occursin("Base.Fix2", sprint(showerror, err))
end

@testset "C++ one-operand operators: native and static ordinary reverse" begin
    f = prepare(unary_density; want = :lp)
    gradients = [only(Enzyme.gradient(Enzyme.Reverse, x -> f(x, 1.5), u)) for u in VECTORS]
    for (u, du) in zip(VECTORS, gradients)
        @test du ≈ 3.0 .* u
    end
    g = prepare(floating_product)
    @test Enzyme.autodiff(Enzyme.Reverse, g, Enzyme.Active, Enzyme.Active(1.5))[1][1] == 1.0
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        source = cpp_source(unary_density; want = :lp, name = :unary_density_ad,
                            runtime = :portable, gradient = :u) * "\n" *
                 cpp_source(floating_product; name = :floating_product_ad, runtime = :portable,
                            gradient = :x) * "\n" *
                 cpp_source(sign_float64; name = :sign_ad, runtime = :portable, gradient = :x)
        mktempdir() do dir
            file, ll, ell, bc, library = (joinpath(dir, "unary" * ext)
                for ext in (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            run(`$clang -shared -fPIC $bc -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry = Libdl.dlsym(handle, :unary_density_ad_gradient)
                for (u, expected) in zip(VECTORS, gradients)
                    before, out, du = copy(u), Ref(91.0), fill(7.0, length(u))
                    status = ccall(entry, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}, Ptr{Float64}),
                                   u, length(u), 1.5, out, du)
                    @test status == 0
                    @test isequal(out[], f(u, 1.5))
                    @test du ≈ expected
                    @test isequal(u, before)
                end
                scalar = Libdl.dlsym(handle, :floating_product_ad_gradient)
                for x in (-1.5, 0.0, 2.0)
                    value, dx = Ref(91.0), Ref(91.0)
                    @test ccall(scalar, Cint, (Float64, Ref{Float64}, Ref{Float64}), x, value, dx) == 0
                    @test value[] === g(x)
                    @test dx[] === 1.0
                end
                sign_entry = Libdl.dlsym(handle, :sign_ad_gradient)
                native_sign = prepare(sign_float64)
                for x in (-1.5, -0.0, 0.0, 2.0)
                    value, dx = Ref(91.0), Ref(91.0)
                    @test ccall(sign_entry, Cint, (Float64, Ref{Float64}, Ref{Float64}), x, value, dx) == 0
                    @test value[] === native_sign(x)
                    @test dx[] == Enzyme.autodiff(Enzyme.Reverse, native_sign, Enzyme.Active, Enzyme.Active(x))[1][1]
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
