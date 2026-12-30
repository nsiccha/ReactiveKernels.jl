module CppBoundsTests
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, Enzyme
using ReactiveKernels: @traceable

@kernel bounds_dot(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += x[i] * x[n - i + 1]
    end
    s
end
@kernel bounds_break(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        if i > n
            break
        end
        s += x[i]
    end
    s
end
@kernel bounds_continue(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        if i <= n
            continue
        end
        s += x[i]
    end
    s
end
@kernel bounds_domain(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += log(x[i])
    end
    s
end
@kernel bounds_lazy(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += on ? x[i] : 0.0
    end
    s
end
@kernel bounds_rebind(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    j = n
    for i in lo:hi
        s += x[j]
        j += 1
    end
    s
end
@kernel bounds_array_rebind(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    a = copy(x)
    s = 0.0
    for i in lo:hi
        if i > n
            a = x[1:1]
        end
        s += a[i]
    end
    s
end
@kernel bounds_shadow(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += let i = n
            x[i]
        end
    end
    s
end
@kernel bounds_overflow(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += x[(i + n) - n]
    end
    s
end
@kernel bounds_product(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += x[i * n]
    end
    s
end
@kernel bounds_nested(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        for j in 1:min(i, n)
            s += x[i - j + 1]
        end
    end
    s
end
@kernel bounds_minmax(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += x[min(max(i, 1), n)]
    end
    s
end
@kernel bounds_generator(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for t in lo:hi
        s += sum(x[t - k] * x[length(x) - k] for k in 0:min(n, t - 1); init = 0.0)
    end
    s
end
@kernel bounds_store(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    a = copy(x)
    for i in lo:hi
        if i > n
            break
        end
        a[i] = a[i] * 2.0
    end
    sum(a)
end
@kernel bounds_gather(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) = y = begin
    s = 0.0
    for i in lo:hi
        s += x[Int64(x[i])]
    end
    s
end

@kernel bounds_multi_generator(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) =
    y = sum(x[i] * x[j] for i in lo:hi, j in 1:n; init = 0.0)

# If both the slice and the square root fail, the first one computed decides the error.
@traceable slice_first(x, lo, hi) = sum((a for a in x[lo:hi]); init = sqrt(x[1]))
@traceable init_first(x, lo, hi) = sum(init = sqrt(x[1]), (a for a in x[lo:hi]))
@kernel bounds_slice_first(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) =
    y = slice_first(x, lo, hi)
@kernel bounds_init_first(x::Vector{Float64}, lo::Int64, hi::Int64, n::Int64, on::Bool) =
    y = init_first(x, lo, hi)

const CASES = (
    (:dot, bounds_dot, [([1., 2., 4.], 1, 3, 3, true), (Float64[], 1, 0, 0, true),
                        ([1., 2.], 1, 3, 3, true)]),
    (:break, bounds_break, [([2.], 1, 5, 1, true), (Float64[], 1, 5, 0, true)]),
    (:continue, bounds_continue, [([2., 3.], -3, 2, 0, true)]),
    (:domain, bounds_domain, [([-1.], 1, 5, 0, true), ([2.], 1, 5, 0, true)]),
    (:lazy, bounds_lazy, [(Float64[], 1, 4, 0, false), (Float64[], 1, 0, 0, true)]),
    (:rebind, bounds_rebind, [([1., 2.], 1, 2, 1, true), ([1.], 1, 2, 1, true)]),
    (:array_rebind, bounds_array_rebind, [([1., 2., 3.], 1, 3, 1, true)]),
    (:shadow, bounds_shadow, [([2.], 1, 1, 2, true), ([2., 3.], 1, 4, 2, true)]),
    (:overflow, bounds_overflow, [([2.], 1, 1, typemax(Int64), true),
                                  ([2.], 1, 2, typemax(Int64), true),
                                  ([2.], 1, 1, typemin(Int64), true)]),
    (:product, bounds_product, [([1., 2., 3., 4.], 1, 2, 2, true),
                                ([1.], 0, 1, typemax(Int64), true),
                                ([2.], typemax(Int64), typemax(Int64), typemax(Int64), true)]),
    (:minmax, bounds_minmax, [([2., 3.], -3, 5, 2, true), ([2.], 1, 2, 0, true)]),
    (:nested, bounds_nested, [([1., 2., 3.], 1, 3, 2, true), ([1.], 1, 2, 2, true)]),
    (:generator, bounds_generator, [([1., 2., 3.], 1, 3, 2, true),
                                    (Float64[], 1, 0, 2, true), ([1.], 1, 2, 2, true)]),
    (:store, bounds_store, [([1., 2.], 1, 5, 2, true), ([1., 2.], 1, 5, 3, true)]),
    (:gather, bounds_gather, [([2., 1.], 1, 2, 0, true), ([3., 1.], 1, 2, 0, true)]),
    (:multi_generator, bounds_multi_generator, [([1., 2., 3.], 1, 3, 2, true),
                                                (Float64[], 1, 0, 2, true), ([1.], 1, 2, 2, true)]),
    (:slice_first, bounds_slice_first, [([-0.5, 4.], 1, 3, 2, true), ([1., 4.], 1, 2, 2, true)]),
    (:init_first, bounds_init_first, [([-0.5, 4.], 1, 3, 2, true), ([1., 4.], 1, 2, 2, true)]),
)

function native(kernel, args)
    try
        (0, prepare(kernel; want = :y)(args...))
    catch e
        e isa BoundsError && return (3, nothing)
        e isa DomainError && return (4, nothing)
        rethrow()
    end
end

@testset "portable loop bounds preserve execution and errors" begin
    sources = Dict(name => cpp_source(kernel; have = (:x, :lo, :hi, :n, :on),
        want = :y, name = Symbol(:bounds_, name), runtime = :portable)
        for (name, kernel, _) in CASES)
    @test occursin("rk_cpp::bounded_get(rk_context", sources[:dot])
    @test occursin("rk_cpp::bounded_get(rk_context", sources[:generator])
    @test occursin("rk_cpp::bounded_store(rk_context", sources[:store])
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    if clang === nothing
        @test_skip "C++ bounds execution needs clang++"
    else
        dir = get(ENV, "RK_BOUNDS_TEST_OUTPUT", mktempdir())
        mkpath(dir)
        file = joinpath(dir, "bounds.cpp")
        write(file, join([sources[name] for (name, _, _) in CASES], "\n") * raw"""
extern "C" bool bounds_exact(int op, int64_t a, int64_t b, int64_t* out) {
  return op == 0 ? rk_cpp::index_add_exact(a, b, *out) :
         op == 1 ? rk_cpp::index_sub_exact(a, b, *out) : rk_cpp::index_mul_exact(a, b, *out);
}
""")
        lib = joinpath(dir, "bounds." * Libdl.dlext)
        run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -shared $file -o $lib`)
        handle = Libdl.dlopen(lib)
        try
            exact = Libdl.dlsym(handle, :bounds_exact)
            edges = (typemin(Int64), typemin(Int64) + 1, -3, -1, 0, 1, 3,
                     typemax(Int64) - 1, typemax(Int64))
            for (op, f) in enumerate((+, -, *)), a in edges, b in edges
                expected = f(big(a), big(b))
                fits = typemin(Int64) <= expected <= typemax(Int64)
                out = Ref(Int64(0))
                valid = ccall(exact, Bool, (Cint, Int64, Int64, Ref{Int64}), op - 1, a, b, out)
                @test valid == fits
                valid && @test out[] == expected
            end
            for (name, kernel, cases) in CASES
                f = Libdl.dlsym(handle, Symbol(:bounds_, name))
                for args in cases
                    expected, value = native(kernel, args)
                    x, lo, hi, n, on = args
                    out = Ref(-999.0)
                    code = ccall(f, Cint, (Ptr{Float64}, Int64, Int64, Int64, Int64, Bool, Ref{Float64}),
                                 x, length(x), lo, hi, n, on, out)
                    @test (name, args, code) == (name, args, expected)
                    @test expected == 0 ? out[] ≈ value : out[] === -999.0
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "loop range proofs and ordinary reverse" begin
    if any(isnothing, cpp_library_tools())
        @test_skip "ordinary static reverse needs RK_CPP_ENZYME_PLUGIN and LLVM tools"
    else
        dir = get(ENV, "RK_BOUNDS_TEST_OUTPUT", mktempdir())
        mkpath(dir)
        selected = ((:dot, bounds_dot), (:generator, bounds_generator),
                    (:store, bounds_store), (:domain, bounds_domain),
                    (:multi_generator, bounds_multi_generator))
        source = join([cpp_source(kernel; have = (:x, :lo, :hi, :n, :on), want = :y,
            name = Symbol(:ad_bounds_, name), runtime = :portable, gradient = :x)
            for (name, kernel) in selected], "\n")
        handle = Libdl.dlopen(cpp_library(source; dir, name = "gradient",
            flags = ["-fno-vectorize", "-fno-slp-vectorize", "-fno-unroll-loops"]))
        try
            for (name, kernel) in selected, size in (0, 1, 3, 19)
                x = Float64.(1:size) ./ 5
                lo, hi, n, on = Int64(1), Int64(size), Int64(size), true
                prepared = prepare(kernel; want = :y)
                expected_dx = zeros(size)
                Enzyme.autodiff(Enzyme.Reverse, prepared, Enzyme.Active,
                    Enzyme.Duplicated(copy(x), expected_dx), Enzyme.Const(lo),
                    Enzyme.Const(hi), Enzyme.Const(n), Enzyme.Const(on))
                output, dx = Ref(NaN), fill(NaN, size)
                f = Libdl.dlsym(handle, Symbol(:ad_bounds_, name, :_gradient))
                code = ccall(f, Cint,
                    (Ptr{Float64}, Int64, Int64, Int64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                    x, length(x), lo, hi, n, on, output, dx)
                @test code == 0
                @test output[] ≈ prepared(x, lo, hi, n, on)
                @test dx ≈ expected_dx rtol = 1e-12 atol = 1e-12
            end
            # A failed whole-loop proof must not replace the first iteration's
            # domain error with a later bounds error, even under ordinary AD.
            x, output, dx = [-1.0], Ref(-999.0), [7.0]
            f = Libdl.dlsym(handle, :ad_bounds_domain_gradient)
            code = ccall(f, Cint,
                (Ptr{Float64}, Int64, Int64, Int64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                x, 1, 1, 5, 0, true, output, dx)
            @test code == 4
            @test output[] === -999.0 && dx == [0.0]
        finally
            Libdl.dlclose(handle)
        end
    end
end
end
