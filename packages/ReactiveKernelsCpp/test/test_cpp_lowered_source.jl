module CppLoweredSourceTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

# A plain helper, with neither `@traceable` nor a provider's source, is read
# from its lowered code, as `jax_source` reads it: straight-line code and
# forward branches. Some here are generated per length by a top-level `@eval`
# loop, as a package generates one method per size, so no source is recorded
# for any of them.
for N in (2, 3)
    entries = Expr(:tuple, (:(M[$i, $j]) for j in 1:N for i in 1:N)...)
    rows = map(1:N) do i
        foldl((acc, j) -> :($acc + P[$(i + (j - 1) * N)] * s[$j]), 2:N; init = :(P[$i] * s[1]))
    end
    bumped = (:(ifelse($i == k, s[$i] + delta, s[$i])) for i in 1:N)
    @eval begin
        lowered_entries(::Val{$N}, M) = $entries
        lowered_apply(P::Tuple, s::NTuple{$N,Any}) = $(Expr(:tuple, rows...))
        lowered_bump(s::NTuple{$N,Any}, k, delta) = $(Expr(:tuple, bumped...))
        lowered_add(a::NTuple{$N,Any}, b::NTuple{$N,Any}) =
            $(Expr(:tuple, (:(a[$i] + b[$i]) for i in 1:N)...))
    end
end
# Calls other plain helpers.
lowered_step(P::Tuple, s::Tuple, b::Tuple) = lowered_add(lowered_apply(P, s), b)
# Selected by a function's type; trailing arguments it does not read.
lowered_ratio(::typeof(sin), s, scale, _...) = (s[1] / scale,)
lowered_ratio(::typeof(cos), s, scale, _...) = (s[1] / scale, (s[1] - s[2]) / scale)

@kernel lowered_tuples(x::Vector{Float64}, a::Float64, b::Float64, k::Int64, delta::Float64) = begin
    total = begin
        P = lowered_entries(Val(2), reshape(x, 2, 2))
        s = lowered_bump((a, b), k, delta)
        moved = lowered_step(P, s, (delta, a))
        r = lowered_ratio(sin, moved, b, a, delta)
        q = lowered_ratio(cos, moved, b)
        moved[1] + 2.0 * moved[2] + r[1] + q[2]
    end
end
@kernel lowered_tuples3(x::Vector{Float64}, a::Float64, b::Float64, c::Float64, k::Int64) = begin
    total = begin
        P = lowered_entries(Val(3), reshape(x, 3, 3))
        moved = lowered_step(P, lowered_bump((a, b, c), k, a), (c, b, a))
        moved[1] - moved[2] + 3.0 * moved[3]
    end
end

# Forward branches: arms that each return, arms that join, an early return,
# a `&&` condition, an error path, and a bounds-check block.
lowered_soft(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
function lowered_clipped(x, lo, hi)
    y = x
    if y < lo
        y = lo
    elseif y > hi
        y = hi
    end
    2.0 * y
end
function lowered_early(x, s)
    s == 0 && return x
    z = x / s
    z * z
end
lowered_inside(x, a, b) = x > a && x < b ? x - a : b - x
lowered_checked(x) = x >= 0 ? sqrt(x) : error("a negative operand")
lowered_first(v) = @inbounds v[1] * 2.0
# A literal power, a static parameter, a named tuple and a keyword call.
lowered_square(x) = x^2 + 1.0
lowered_scaled(::Val{n}, x) where {n} = n * x
lowered_pair(x, y) = (total = x + y, gap = x - y)
@traceable lowered_traced(x; scale = 1.0) = x * scale
lowered_keyword(x) = lowered_traced(x; scale = 2.0)

@kernel lowered_branches(x::Vector{Float64}, a::Float64, b::Float64) = begin
    total = begin
        p = lowered_pair(a, b)
        lowered_soft(a) + lowered_clipped(a, -1.0, b) + lowered_early(a, b) +
            lowered_inside(a, -1.0, b) + lowered_checked(b) + lowered_first(x) +
            lowered_square(a) + lowered_scaled(Val(3), b) + p.total * p.gap + lowered_keyword(a)
    end
end

# A callee named through its module (`Inner.scale(x)`, which lowers to
# `getproperty(Inner, :scale)`), as a package's one-line forward to another
# module's function reads; the same through an interpolated module; and a
# Vararg method that reads one trailing argument at a literal position, which
# builds no tuple, so it holds an array in both runtimes.
module LoweredInner
inner_scaled(x, a) = a * x
end
lowered_qualified(x, a) = LoweredInner.inner_scaled(x, a)
@eval lowered_interpolated(x) = $(LoweredInner).inner_scaled(x, 3.0)
lowered_first_part(parts::Vararg{Any,N}) where {N} = sum(parts[1]) * parts[2]

@kernel lowered_forwards(x::Vector{Float64}, a::Float64) = begin
    total = lowered_qualified(a, 2.0) + lowered_interpolated(a) + lowered_first_part(x, a)
end

# StanBlocks' `@deffun @juliacompat` writes a one-line forward, such as Bruno's
# `pk_generator(::typeof(oral_2cmt), CL, Vc, Q, Vp, ka) = oral_2cmt_generator(...)`,
# as `$stan.jcall($Val{:name}(), $stan._JuliaCallScope{$def_mod,false}(), args...)`
# with both modules interpolated as values, so its lowered code reads
# `getproperty(<module>, :jcall)`, which 0.2.94 refused (co-report 349ede75 from
# Bruno:simulator:wasm). `jcall` selects its callee by `getglobal` of its
# scope's static parameters and hands its arguments, a vector among them, to a
# function that returns the result alone, as StanBlocks' `_julia_result` does.
module LoweredStan
struct CallScope{M,Rows} end
callee(::CallScope{M}, ::Val{name}) where {M,name} = getglobal(M, name)
result(::CallScope, ::F, args::Tuple, value) where {F} = value
function jcall(tag::Val, scope::CallScope, args::Vararg{Any,N}) where {N}
    f = callee(scope, tag)
    result(scope, f, args, f(args...))
end
end
module LoweredPMX
import ..LoweredStan
one_cmt(x) = x
rates(x, CL, V) = (sum(x) * CL / V, -CL / V)
@eval generator(::typeof(one_cmt), x, CL, V) =
    $(LoweredStan).jcall($Val{:rates}(), $(LoweredStan).CallScope{$(@__MODULE__),false}(), x, CL, V)
end

@kernel lowered_jcall_forward(x::Vector{Float64}, a::Float64) = begin
    k = LoweredPMX.generator(LoweredPMX.one_cmt, x, a, 2.0)
    total = k[1] + 3 * k[2]
end

# Trailing arguments read as one tuple that holds an array. Effects and
# ownership are semantic correctness (CONTRIBUTING.md, "Acceptance evidence"):
# the exception runtime's tuples copy their arrays, where Julia's tuples share
# them, so a write through the tuple would miss the caller's array. That
# runtime refuses to build one, as it refuses the literal `(x, a)`; the
# portable runtime's arrays are shared handles, so it holds them.
lowered_parts_count(parts::Vararg{Any,N}) where {N} = length(parts) * sum(parts[1])
@kernel lowered_whole_parts(x::Vector{Float64}) = total = lowered_parts_count(x, 1.0)

# Lowered code with a loop is refused, as `jax_source` refuses it: the reader
# rebuilds no structured loop from the code's jumps, and a loop whose trip
# count is data stays a runtime loop, never unrolled (CONTRIBUTING.md,
# "Data-dependent iteration"). A helper that calls itself with the same
# argument types iterates so too, and inlining each call would never finish.
function lowered_loop(v)
    s = 0.0
    for x in v
        s += x
    end
    s
end
@kernel lowered_looping(x::Vector{Float64}) = total = lowered_loop(x)
lowered_recursive(x) = x > 0 ? lowered_recursive(x - 1.0) : x
@kernel lowered_recursing(a::Float64) = total = lowered_recursive(a)

@testset "a plain helper's lowered code reads as its source" begin
    entries = ReactiveKernels._lowered_source(lowered_entries, Any[Val{2}, Matrix{Float64}])
    @test entries[1] == (:arg, :M)
    @test entries[2] == :((M[1, 1], M[2, 1], M[1, 2], M[2, 2]))
    @test entries[3] === @__MODULE__
    # A Vararg method's trailing arguments each have a name.
    ratio = ReactiveKernels._lowered_source(lowered_ratio,
                                            Any[typeof(sin), NTuple{2,Float64}, Float64, Float64, Float64])
    @test length(ratio[1]) == 5
    # Lowered code calls the functions themselves, so the body holds them.
    @test ratio[2] == Expr(:tuple, Expr(:call, /, :(s[1]), :scale))
    # Arms that join are an `if` statement; arms that return are the value.
    clipped = ReactiveKernels._lowered_source(lowered_clipped, Any[Float64, Float64, Float64])
    @test Meta.isexpr(clipped[2].args[2], :if) && clipped[2].args[end] == Expr(:call, *, 2.0, :y)
    @test ReactiveKernels._lowered_source(lowered_loop, Any[Vector{Float64}]) isa String
end

@testset "cpp_source translates plain helpers from their lowered code" begin
    @test_throws "has loops or exception handlers, so its lowered code is not translated" cpp_source(
        lowered_looping; want = :total)
    @test_throws "calls itself" cpp_source(lowered_recursing; want = :total)
    @test_throws "the trailing arguments of a Vararg method, read as one tuple, hold an array" cpp_source(
        lowered_whole_parts; want = :total)
    @test cpp_source(lowered_whole_parts; want = :total, runtime = :portable) isa String
    kernels = [(:lowered_tuples, lowered_tuples, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Int64, Cdouble),
                [([1.0, -2.0, 0.5, 3.0], 0.7, 1.9, 1, 0.25), ([0.2, 0.1, -1.0, 2.0], -1.5, 2.5, 2, 3.0)]),
               (:lowered_tuples3, lowered_tuples3, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Cdouble, Int64),
                [(collect(1.0:9.0) ./ 7, 0.3, -0.4, 1.1, 3), (collect(9.0:-1.0:1.0), 2.0, 1.0, -1.0, 2)]),
               (:lowered_branches, lowered_branches, (Ptr{Cdouble}, Int64, Cdouble, Cdouble),
                [([1.5, 2.0], 0.5, 2.0), ([-1.0], -3.0, 0.0), ([4.0], 3.0, 2.5)]),
               (:lowered_forwards, lowered_forwards, (Ptr{Cdouble}, Int64, Cdouble),
                [([1.5, 2.0], 0.5), ([-1.0, 0.25, 3.0], -3.0)]),
               (:lowered_jcall_forward, lowered_jcall_forward, (Ptr{Cdouble}, Int64, Cdouble),
                [([1.5, 2.0], 0.5), ([-1.0, 0.25, 3.0], -3.0)])]
    compiler = Sys.which("c++")
    mktempdir() do dir
        for (name, k, types, cases) in kernels
            exceptions = cpp_source(k; want = :total, name)
            portable = cpp_source(k; want = :total, name, runtime = :portable)
            if compiler === nothing
                @test_skip "a C++17 compiler is needed for lowered-helper checks"
                continue
            end
            native = prepare(k; want = :total)
            libraries = map((("exceptions", exceptions, String[]),
                             ("portable", portable, ["-fno-exceptions"]))) do (stem, src, flags)
                file = joinpath(dir, "$(name)_$stem.cpp")
                library = joinpath(dir, "$(name)_$stem." * Libdl.dlext)
                write(file, src)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -Wall -Werror $flags $file -o $library`)
                library
            end
            handles = Libdl.dlopen.(libraries)
            try
                thrown, status = Libdl.dlsym.(handles, name)
                output = Ref(-99.0)
                for case in cases
                    x, rest = case[1], case[2:end]
                    expected = native(case...)
                    args = (x, length(x), rest...)
                    @test @eval(ccall($thrown, Cdouble, ($(types...),), $(args...))) ≈ expected
                    @test @eval(ccall($status, Cint, ($(types...), Ref{Cdouble}), $(args...),
                                      $output)) == 0
                    @test output[] ≈ expected
                end
            finally
                foreach(Libdl.dlclose, handles)
            end
        end
        # The error path: a negative operand sets the status an `error` call sets.
        if compiler !== nothing
            portable = cpp_source(lowered_branches; want = :total, name = :lowered_errors,
                                  runtime = :portable)
            file, library = joinpath(dir, "errors.cpp"), joinpath(dir, "errors." * Libdl.dlext)
            write(file, portable)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                output = Ref(-99.0)
                x = [1.0]
                @test ccall(Libdl.dlsym(handle, :lowered_errors), Cint,
                            (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ref{Cdouble}),
                            x, 1, 0.5, -2.0, output) != 0
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
