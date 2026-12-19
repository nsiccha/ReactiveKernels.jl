module CppFindfirstLoopsTests

# `findfirst(f, v)` and the position or `nothing` it gives, and `break` and
# `continue` in a loop over a tuple, which `cpp_source` refused until 0.2.127
# (snag `cpp-source-a-tra-1fe3283c`), and the positions `findall` gives, which
# it refused until 0.2.147 (snag `cpp-source-finda-f6233727`). Each kernel is
# compiled and compared
# with the native `prepare` of the same kernel, its errors with Julia's; a
# tuple holding vectors needs the portable runtime. Static Enzyme gradients
# run when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin (with
# clang++-21 and opt-21).

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, CppEmissionError

const BOTH = Pair{Symbol,Any}[]
const PORTABLE = Pair{Symbol,Any}[]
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

# A position or `nothing`, read as a number only where it is one.
@form BOTH first_zero begin
    z = findfirst(iszero, x)
    [z === nothing ? -1.0 : 1.0 * z]
end
@form BOTH nothing_tests begin
    z = findfirst(>(0.5), x)
    [isnothing(z) ? 1.0 : 0.0, z !== nothing ? 1.0 : 0.0, z == nothing ? 1.0 : 0.0,
     nothing != z ? 1.0 : 0.0, z isa Int ? 1.0 : 0.0, z isa Nothing ? 1.0 : 0.0]
end
# The entry at a position, which Julia's `ArgumentError` refuses for `nothing`.
@form BOTH entry_at [x[findfirst(<(-1.0), x)]]
@form BOTH entry_of_call [getindex(x, findfirst(isnan, x))]
# A write at a position, after the value it stores is computed.
@form BOTH write_at begin
    w = copy(x)
    w[findfirst(iszero, w)] = x[1] + 10.0
    w
end
@form BOTH integer_positions begin
    a = findfirst(==(2), k)
    b = findfirst(isodd, k)
    c = findfirst(i -> i > n, k)
    d = findfirst(i -> i * i > n, 1:n)
    [1.0 * something_or(a), 1.0 * something_or(b), 1.0 * something_or(c), 1.0 * something_or(d)]
end
# `==` of a position and a number is false for `nothing`, as Julia's is.
@form BOTH compared begin
    z = findfirst(iszero, x)
    [1.0 * (z == 2), 1.0 * (z != 2), 1.0 * (2.0 == z), 1.0 * isequal(z, 1), 1.0 * (z === 3), 1.0 * (z !== 3)]
end
# Arithmetic on a position, which Julia's MethodError refuses for `nothing`.
@form BOTH arithmetic begin
    z = findfirst(>(0.0), x)
    [1.0 * (z + 1), Float64(z), 1.0 * (z < n), 1.0 * max(z, 2)]
end
# A loop over data whose iterations skip by `continue` where nothing is found.
@form BOTH negated_above begin
    w = copy(x)
    for j in 1:n
        z = findfirst(v -> v > j - 1, w)
        z === nothing && continue
        w[z] = -w[z]
    end
    w
end
@traceable something_or(z) = z === nothing ? -1 : z
# An `if` whose arm runs only for a position reads it as the `Int64` it is.
@form BOTH narrowed_arms begin
    z = findfirst(>(1.0), x)
    found = 0
    if z !== nothing
        found = z
    end
    after = 0
    if isnothing(z)
        after = -1
    elseif z > 1
        after = z - 1
    else
        after = 10 * z
    end
    [1.0 * found, 1.0 * after]
end

# Every matching position, in order: of a predicate's entries, a computed
# mask, an integer vector and a range; none where nothing matches.
@form BOTH all_missing 1.0 .* findall(isnan, x)
@form BOTH all_of_mask 1.0 .* findall(x .> 0.0)
@form BOTH all_not_in_mask 1.0 .* findall(!, x .> 0.0)
@form BOTH all_of_integers 1.0 .* findall(i -> i > n, k)
@form BOTH all_of_range 1.0 .* findall(isodd, 1:n)
@form BOTH all_of_computed 1.0 .* findall(>(1.0), x .+ 0.5)
@form BOTH entries_found x[findall(>(0.5), x)]
# Positions read as any other vector of integers, also one a loop computes anew.
@form BOTH positions_read begin
    rows = findall(<(1.0), x)
    [1.0 * length(rows), isempty(rows) ? -1.0 : 1.0 * rows[end], 1.0 * sum(rows)]
end
@form BOTH found_in_loop begin
    w = copy(x)
    for j in 1:n
        for i in findall(>(j - 1), w)
            w[i] = w[i] - 2j
        end
    end
    w
end
# The predicate's error at an entry, also one after a match, is the call's.
@form BOTH predicate_error 1.0 .* findall(v -> isnan(v) ? throw(ArgumentError("no entry")) : v > 0.5, x)

# Loops over tuples of numbers.
@traceable function positive_total(parts::Tuple)
    total = 0.0
    for part in parts
        part < 0 && continue
        total += part
    end
    total
end
@form BOTH tuple_continue [positive_total((x[1], n, 0.5f0, -2))]
@traceable function counted_until_large(parts::Tuple)
    count = 0
    for part in parts
        count += 1
        part > 1 && break
    end
    count
end
@form BOTH tuple_break [1.0 * counted_until_large((x[1], n, 3.5f0))]
@form BOTH tuple_break_alone [1.0 * counted_until_large((x[1],))]
# A `break` of a loop inside leaves that loop only.
@traceable function inner_breaks(parts::Tuple)
    total = 0.0
    for part in parts
        for i in 1:3
            i > part && break
            total += i
        end
        total > 4 && break
        total += 0.5
    end
    total
end
@form BOTH tuple_inner_break [inner_breaks((n, x[1], 2))]
# A loop over a tuple inside a loop over data: each `continue` skips one
# element of one iteration, and the data loop stays a loop.
@form BOTH tuple_in_data_loop begin
    total = 0.0
    for j in 1:n
        for part in (x[j], 1.0 * j)
            part < 0 && continue
            total += part
            part > 1.5 && break
        end
    end
    [total]
end

# A loop over a tuple of vectors that skips a vector without a match by
# `continue`, writes the first match at the first free position of its
# result, then leaves by `break`.
@traceable function first_match_into(out, parts::Tuple)
    for part in parts
        z = findfirst(<(0.0), part)
        z === nothing && continue
        out[findfirst(isnan, out)] = part[z]
        break
    end
    out
end
@form PORTABLE tuple_first_match first_match_into([NaN, 1.0, NaN], (x[1:n], 2.0 .* x, k .- 2.0))
# Without a free position, a match is Julia's `ArgumentError`.
@form PORTABLE tuple_no_free_position first_match_into([1.0, 2.0], (x[1:n], k .- 2.0))
@traceable function zeros_filled(parts::Tuple)
    filled = 0
    for part in parts
        z = findfirst(iszero, part)
        z === nothing && continue
        filled += z
    end
    filled
end
@form PORTABLE tuple_of_vectors [1.0 * zeros_filled((x, k, x[1:n], Float64[]))]

# A matrix's position is a CartesianIndex; other readings of a position refuse.
@form REFUSED matrix_position [1.0 * findfirst(iszero, reshape(x, n, 2))]
@form REFUSED runtime_callable begin
    f = n > 1 ? iszero : isnan
    [1.0 * something_or(findfirst(f, x))]
end
@form REFUSED every_matrix_position [1.0 * length(findall(iszero, reshape(x, n, 2)))]
@form REFUSED every_runtime_callable begin
    f = n > 1 ? iszero : isnan
    1.0 .* findall(f, x)
end
# Julia's `TypeError`: neither the entries nor the function's values are Booleans.
@form REFUSED every_number 1.0 .* findall(x)
@form REFUSED every_numerical_test 1.0 .* findall(v -> 2v, x)
@form REFUSED something_of [1.0 * something(findfirst(iszero, x), 0)]
@form REFUSED matrix_index [reshape(x, n, 2)[findfirst(iszero, x), 1]]
@form REFUSED position_or_integer [1.0 * (n > 1 ? findfirst(iszero, x) : 0)]
# After `z === nothing && continue` Julia's inference reads `z` as an `Int64`;
# the translation narrows only a conditional's arms, so storing `z` in an
# integer local there changes the local's type, which a C++ local cannot.
@form REFUSED position_into_integer begin
    c = 0
    for j in 1:n
        z = findfirst(>(j), x)
        z === nothing && continue
        c = z
    end
    [1.0 * c]
end

const CASES = [([-1.25, 0.0, 0.75, 2.0, -0.0, -0.5], 3, [3, 2, 1]),
               ([0.25, -0.0, NaN, 1.0], 2, [2, 4]),
               ([NaN, -2.0, 0.75, 0.0], 2, [1, 5]),
               ([0.75, 1.0, 2.0, 3.0], 4, [4, 2]),
               ([-1.5, -2.0, -0.5, -3.0], 4, [0, -1]),
               ([1.0], 1, Int64[]),
               (Float64[], 0, Int64[])]

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(::Union{ErrorException,MethodError}) = 10
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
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
    out, len = fill(-99.0, 64), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 64, len)
    status, status == 0 ? out[1:len[]] : nothing
end

@kernel plain(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = x
end

# The kernels of snag `cpp-source-finda-f6233727`: the rows of a column's
# observed and missing entries, whose number is the data's.
@kernel observed_rows(present::Vector{Bool}) = rows = findall(present)
@kernel missing_rows(present::Vector{Bool}) = rows = findall(!, present)
@kernel nan_rows(x::Vector{Float64}) = rows = findall(isnan, x)
const ROWS = [:observed_rows => observed_rows, :missing_rows => missing_rows]

# One loss reading `x` at found positions and through a tuple loop that
# leaves by `continue` and `break`.
@kernel found_loss(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = begin
        z = findfirst(>(0.5), x)
        picked = z === nothing ? 0.0 : x[z]^2
        total = 0.0
        for part in (x, 2.0 .* x)
            j = findfirst(<(0.0), part)
            j === nothing && continue
            total += part[j]^2
            break
        end
        picked + total + sum(abs2, x) + sum(x[findall(<(0.0), x)] .^ 3)
    end
end

@testset "C++ findfirst and loops over tuples that leave" begin
    for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end
    # The search is one loop over the data, whatever its length; the tuple's
    # two elements are one block each, inside the data loop, and only the
    # first sets the flag of a `break`. Counted beyond the runtime's own text.
    for runtime in (:portable, :exceptions)
        base = cpp_source(plain; want = :result, name = :plain, runtime)
        searched = cpp_source(first_zero; want = :result, name = :first_zero, runtime)
        @test count("while (", searched) - count("while (", base) == 1
        nested = cpp_source(tuple_in_data_loop; want = :result, name = :tuple_in_data_loop, runtime)
        @test count("for (", nested) - count("for (", base) == 1
        @test count("do {", nested) - count("do {", base) == 2
        @test count(r"rk_tuple_break\w* = true;", nested) == 1
        # One loop tests each entry; two count and store the positions.
        found = cpp_source(nan_rows; want = :rows, name = :nan_rows, runtime)
        @test count("for (", found) - count("for (", base) == 3
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; PORTABLE]), (:exceptions, BOTH))
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : ["-Wall"]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) :
                        status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name x n k expected status value
                    @test same
                end
            end
        end
    end

    @testset "rows of a column ($runtime)" for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :rows, name, runtime) for (name, spec) in ROWS]
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : ["-Wall"]) do symbol
            for (name, spec) in ROWS, present in (Bool[1, 0, 0, 1], Bool[0, 0], Bool[1, 1, 1], Bool[0], Bool[])
                out, len = fill(-99, 8), Ref(Int64(-1))
                if portable
                    status = ccall(symbol(name), Cint, (Ptr{Bool}, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                                   present, length(present), out, length(out), len)
                    @test status == 0
                else
                    len[] = ccall(symbol(name), Int64, (Ptr{Bool}, Int64, Ptr{Int64}, Int64),
                                  present, length(present), out, length(out))
                end
                @test out[1:len[]] == prepare(spec; want = :rows)(present)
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
                write(unit, cpp_source(found_loss; want = :result, name = :found_loss, runtime = :portable, gradient = :x))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                try
                    native = prepare(found_loss; want = :result)
                    for (x, n, k) in CASES[1:5]
                        expected = zero(x)
                        Enzyme.autodiff(Reverse, Const(native), Active, Duplicated(copy(x), expected), Const(n), Const(k))
                        value, slopes = Ref(NaN), fill(NaN, length(x))
                        status = ccall(Libdl.dlsym(handle, :found_loss_gradient), Cint,
                                       (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ref{Float64}, Ptr{Float64}),
                                       x, length(x), n, k, length(k), value, slopes)
                        @test status == 0 && isapprox(value[], native(x, n, k); nans = true)
                        @test isapprox(slopes, expected; nans = true)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
