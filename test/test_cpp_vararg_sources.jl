module CppVarargSourcesTests

# `@traceable` helpers with a trailing Vararg formal (`args...`,
# `args::Vararg{T,N} where N`), which `cpp_source` refused until 0.2.123, and
# what such a body reads its trailing arguments with: `sum` and `prod` over a
# tuple, with or without `init`, and the `issorted` and `sizehint!` of a
# helper that merges sorted vectors (Bruno's `_vs_combine_times`, snag
# `cpp-source-a-tra-1fe3283c`). Each emitted kernel is compiled and compared
# with the native `prepare` of the same kernel, its errors with Julia's.

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, cpp_entry, CppEmissionError

# Every kernel takes a vector `x`, a number `n` and integers `k`, and gives a
# vector of numbers.
const BOTH = Pair{Symbol,Any}[]
const PORTABLE = Pair{Symbol,Any}[]  # the exception runtime refuses a tuple holding an array
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

# The trailing arguments are one tuple, as the method receives them: its
# length is the call's, its elements keep their own types.
@traceable vadd(args...) = sum(args)
@traceable vtyped(args::Float64...) = prod(args)
@traceable vcount(args...) = length(args)
@traceable vsecond(args...) = args[2]
@traceable vscaled(c, args::Vararg{Float64,N}) where {N} = c * prod(args; init = 1.0)
@traceable vsquares(args::Vararg{Float64,N}) where {N} = sum(abs2, args; init = 0.0)
@traceable vlength(args::Vararg{Any,N}) where {N} = N
@traceable vmixed(args::Vararg{Any,N}) where {N} = sum(args)
# An optional positional before the Vararg records no source (only keyword
# methods record their forwarding wrappers), so its lowered code translates:
# Julia's wrapper fills `b`, then calls the Vararg method.
@traceable vdefault(a, b = 2.0, rest::Float64...) = a + b + length(rest)
@form BOTH defaults [vdefault(1.0 * n), vdefault(1.0, 3.0), vdefault(1.0, 3.0, 4.0, 1.0 * n)]
@form BOTH scalars [vadd(1.0 * n, 2.5, -1.0), vtyped(2.0, 1.0 * n), vsecond(1.0, 2.0 * n, 3.0)]
@form BOTH leading_formal [vscaled(2.0), vscaled(2.0, 1.0 * n), vscaled(0.5, 1.0 * n, 3.0, -2.0)]
@form BOTH counts [1.0 * vcount(), 1.0 * vcount(n), 1.0 * vlength(n, 2.0, k[1]), vsquares(), vsquares(1.0 * n, -2.0)]
# Julia's fold of a tuple: from the left, small integers and `Bool` widened to
# `Int`, each step promoted to the type `Base.add_sum` gives.
@form BOTH promotions [1.0 * vmixed(n, k[1], true), vmixed(Int32(n), 0.5), 1.0 * vmixed(true, true),
                       1.0 * prod((true, n)), 1.0 * sum((Int32(n),)), sum((x[1], 1e16, -1e16))]
@form BOTH reductions [sum(abs2, (1.0 * n, 2.0)), prod(abs, (-1.0 * n, 2.0)), sum((); init = 1.0 * n),
                       prod((); init = 3.0), sum(abs2, (x[1],); init = 1.0), sum(v -> 2.0 * v, (1.0 * n, 3.0))]

# A tuple of arrays: the portable runtime holds its elements as handles.
@traceable vlengths(args::Vararg{Any,N}) where {N} = sum(length, args; init = 0)
@traceable function vtotal(args::Vararg{Any,N}) where {N}
    s = 0.0
    for a in args
        for v in a
            s += v
        end
    end
    s
end
@form PORTABLE array_lengths [1.0 * vlengths(x, k, x), 1.0 * vlengths()]
@form PORTABLE array_loop [vtotal(x, k), vtotal(x), vtotal()]

# Bruno's `_vs_combine_times` without its zero fix-up: the arguments merged
# in sorted order between two buffers, then their adjacent duplicates dropped.
@traceable function unique_adjacent(x::AbstractVector)
    rv = sizehint!(eltype(x)[], length(x))
    for v in x
        (isempty(rv) || v != last(rv)) && push!(rv, v)
    end
    rv
end
@traceable function merge_sorted!(rv, a, b)
    i, j = 1, 1
    for k in 1:(length(a) + length(b))
        if j > length(b) || (i <= length(a) && !isless(b[j], a[i]))
            rv[k] = a[i]
            i += 1
        else
            rv[k] = b[j]
            j += 1
        end
    end
    rv
end
@traceable function combine_sorted(args::Vararg{Any,N}) where {N}
    total = sum(length, args; init = 0)
    sorted, scratch = Vector{Float64}(undef, total), Vector{Float64}(undef, total)
    n = 0
    for a in args
        b = issorted(a) ? a : sort(a)
        merge_sorted!(scratch, view(sorted, 1:n), b)
        n += length(b)
        sorted, scratch = scratch, sorted
    end
    unique_adjacent(view(sorted, 1:n))
end
@form PORTABLE combined combine_sorted(x, 1.0 .* k, [2.0, -1.0, 2.0])
@form PORTABLE combined_one combine_sorted(x)

# `issorted` in Julia's order (NaN last, -0.0 before 0.0), of a vector or a
# view; `sizehint!` returns its vector, and a new one stays new to `push!`.
@traceable function positive_entries(x)
    rv = sizehint!(Float64[], 2 * length(x))
    for v in x
        v > 0 && push!(rv, v)
    end
    rv
end
@form BOTH sorted [issorted(x) ? 1.0 : 0.0, issorted(k) ? 1.0 : 0.0,
                   issorted(view(x, 1:min(2, length(x)))) ? 1.0 : 0.0]
@form BOTH hinted positive_entries(x)
@form BOTH hinted_copy (y = sizehint!(copy(x), 2 * length(x)); push!(y, 1.0 * n); y)

# `sum` of an empty tuple without `init` always throws in Julia.
@form REFUSED empty_sum [vadd()]

# One loss reading `x` through Vararg helpers, for the ordinary reverse.
@kernel vararg_loss(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = begin
        vsquares(x[1], 2.0 * x[2]) + vscaled(x[3], x[1], 1.0 * n) + sum(abs2, combine_sorted(x)) +
            vtotal(x, x)
    end
end
# Two vectors merged: registered Enzyme.jl's ordinary reverse of this shape is
# silently zero, its dogfood line right (Enzyme snag `enzyme-jl-revers-8d9f08c6`,
# Enzyme's `test/overwritten_branch_cache.jl`), so central differences at inputs
# without ties are its independent reference.
@kernel merge_loss(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = sum(abs2, combine_sorted(x, [0.5], 1.0 .* k))
end

# The reported shape: a helper of four vectors, its value the entry's result.
@kernel combine_entry(a::Vector{Float64}, b::Vector{Float64}, c::Vector{Float64}, d::Vector{Float64}) = begin
    y::Vector{Float64} = combine_sorted(a, b, c, d)
    return y
end

const CASES = [([NaN, -0.0, 0.0, 1.5, -Inf, Inf, 2.0, -1.0], 2, [0, 2, -1]), ([1.0, 2.0, 3.0], 1, [3]),
               ([2.0, 1.0], 3, [1]), ([-0.0, 0.0], 0, [0]), ([0.0, -0.0], -1, [0]), ([1.0], 2, [1]),
               (Float64[], 0, [0]), ([NaN, NaN], 4, [5]), ([1.0, 1.0, 2.0], 5, [2, 2, 1])]

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(::InexactError) = 7
status_of(::ErrorException) = 10
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::domain_error&) { return 7; }
  catch (const std::runtime_error&) { return 10; }
  catch (...) { return 99; }
}
"""
checked(name) = """
extern "C" int checked_$name(const double* x, int64_t nx, int64_t n, const int64_t* k, int64_t nk,
                             double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name(x, nx, n, k, nk, out, capacity); });
}
"""

function compiled(f, sources; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

function entry(fn, x, n, k)
    out, len = fill(-99.0, 128), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 128, len)
    status, status == 0 ? out[1:len[]] : nothing
end

@testset "C++ Vararg sources" begin
    @testset "refused: $name ($runtime)" for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end
    @testset "a tuple of arrays in the exception runtime" begin
        err = try cpp_source(array_lengths; want = :result, name = :array_lengths, runtime = :exceptions) catch e; e end
        @test err isa CppEmissionError && occursin("tuples containing arrays", sprint(showerror, err))
    end

    # The trailing arguments are a structural tuple, the length of the call;
    # loops over the data stay runtime loops of a size the data sets.
    @testset "loops stay loops" begin
        source = cpp_source(combined; want = :result, name = :combined, runtime = :portable)
        @test occursin("rk_cpp::is_sorted(", source)
        @test count("for (", source) >= 3
        @test !occursin("vararg source", source)
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; PORTABLE]), (:exceptions, BOTH))
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : String[]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name x n k expected status value
                    @test same
                end
            end
        end
    end

    # The reporter's call: `cpp_entry` of a helper of four vectors.
    @testset "cpp_entry of four vectors" begin
        types = ntuple(_ -> Vector{Float64}, 4)
        e = cpp_entry(combine_entry; types, name = :combine_entry)
        @test e isa ReactiveKernels.CppEntry
        native = prepare(combine_entry; want = :y)
        compiled([e.source]; flags = ["-fno-exceptions", "-Wall", "-Werror"]) do symbol
            fn = symbol(:combine_entry)
            for inputs in (([0.0, 1.0, 2.0], [0.5, 1.0], [3.0, -1.0], Float64[]),
                           ([1.0], [1.0], [1.0], [1.0]),
                           (Float64[], Float64[], Float64[], Float64[]),
                           ([NaN, 2.0], [-0.0, 0.0], [2.0, 2.0, 1.0], [5.0, 4.0, 3.0]))
                expected = native(map(copy, inputs)...)
                out, len = fill(-99.0, 64), Ref(Int64(-1))
                a, b, c, d = inputs
                status = ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64,
                                          Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                               a, length(a), b, length(b), c, length(c), d, length(d), out, 64, len)
                same = status == 0 && isequal(out[1:len[]], expected)
                same || @info "cpp_entry and native differ" inputs expected status out[1:max(len[], 0)]
                @test same
            end
        end
    end

    @testset "static Enzyme gradients" begin
        plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        if !isfile(plugin) || clang === nothing || opt === nothing
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        else
            mktempdir() do dir
                unit, primal, reverse, library =
                    (joinpath(dir, f) for f in ("unit.cpp", "unit.ll", "unit.bc", "unit." * Libdl.dlext))
                write(unit, join((cpp_source(loss; want = :result, name, runtime = :portable, gradient = :x)
                                  for (loss, name) in ((vararg_loss, :vararg_loss), (merge_loss, :merge_loss))), "\n"))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                function gradient(name, x, n, k)
                    value, slopes = Ref(NaN), fill(NaN, length(x))
                    status = ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                                   (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ref{Float64}, Ptr{Float64}),
                                   x, length(x), n, k, length(k), value, slopes)
                    status, value[], slopes
                end
                try
                    native = prepare(vararg_loss; want = :result)
                    for (x, n, k) in (([0.5, 1.5, -0.25], 1, [1]), ([2.0, -1.0, 3.0, 2.0], 2, Int64[]),
                                      ([-0.0, 0.0, 3.0], 0, [2]))
                        expected = zero(x)
                        Enzyme.autodiff(Reverse, Const(native), Active, Duplicated(copy(x), expected), Const(n), Const(k))
                        status, value, slopes = gradient(:vararg_loss, x, n, k)
                        @test status == 0 && value ≈ native(x, n, k)
                        @test slopes ≈ expected
                    end
                    merged = prepare(merge_loss; want = :result)
                    for (x, k) in (([0.25, 1.5, -0.75], [1]), ([2.0, -1.0, 3.0, 0.75], Int64[]), ([3.0], [2, -4]))
                        central = map(eachindex(x)) do i
                            step = 1e-6 .* (eachindex(x) .== i)
                            (merged(x .+ step, 0, k) - merged(x .- step, 0, k)) / 2e-6
                        end
                        status, value, slopes = gradient(:merge_loss, x, 0, k)
                        @test status == 0 && value ≈ merged(x, 0, k)
                        @test isapprox(slopes, central; rtol = 1e-6)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
