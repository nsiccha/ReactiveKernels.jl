module CppChainedVectorTests

# A chain of vector operations in generated C++ allocates only the arrays its
# authored code needs apart: `vcat` computes its last dotted operand straight
# into its result, and `cumsum` sums in place an array nothing else holds
# (docs/src/cpp-arrays.md). Values, errors and inputs stay as in native Julia.

using ReactiveKernels, Test, Libdl, Enzyme, LogExpFunctions
using ReactiveKernels: cpp_source

# An increasing vector and a point on the simplex on the log scale, each
# written as a Julia author writes it.
@kernel chained_ordered(u::Vector{Float64}) = begin
    result = begin
        n = length(u)
        cumsum(vcat(view(u, 1:min(1, n)), exp.(view(u, 2:n))))
    end
end
@kernel chained_simplex(u::Vector{Float64}) = begin
    result = begin
        j = eachindex(u)
        w = u ./ sqrt.(j .* (j .+ one(eltype(u))))
        z = vcat(zero(eltype(w)), .-(cumsum(w) .+ j .* w))
        z .- logsumexp(z)
    end
end

# `cumsum` takes an array over at its last read, and only there.
@kernel chained_named(u::Vector{Float64}) = begin
    result = begin
        x = exp.(u)
        cumsum(x)
    end
end
@kernel chained_comprehension(u::Vector{Float64}) = begin
    result = cumsum([2x for x in u])
end
@kernel chained_keyword(u::Vector{Float64}) = begin
    result = cumsum(exp.(u); dims=1)
end
@kernel chained_nested(u::Vector{Float64}) = begin
    result = cumsum(cumsum(exp.(u)))
end
@kernel chained_recipes(u::Vector{Float64}) = begin
    x = exp.(u)
    result = cumsum(x)
end
@kernel chained_reread(u::Vector{Float64}) = begin
    result = begin
        x = exp.(u)
        c = cumsum(x)
        c .- x
    end
end
@kernel chained_recipes_reread(u::Vector{Float64}) = begin
    x = exp.(u)
    c = cumsum(x)
    result = c .- x
end
@kernel chained_looped(u::Vector{Float64}) = begin
    result = begin
        x = exp.(u)
        s = zeros(length(u))
        for k in 1:3
            s = s .+ k .* cumsum(x)
        end
        s
    end
end
@kernel chained_alias(u::Vector{Float64}) = begin
    result = begin
        x = exp.(u)
        y = x
        c = cumsum(x)
        c .- y
    end
end
@kernel chained_input(u::Vector{Float64}) = begin
    result = begin
        c = cumsum(u)
        c .+ u
    end
end
@kernel chained_widened(u::Vector{Float64}) = begin
    result = cumsum(u .> 0) .+ 0.5
end

# `vcat`'s dotted operand at each position, of each length and element type.
@kernel chained_first(u::Vector{Float64}) = begin
    result = vcat(exp.(u), u, 1.5)
end
@kernel chained_middle(u::Vector{Float64}) = begin
    result = vcat(0.5, u, 2 .* u .+ 1, u, 3)
end
@kernel chained_two(u::Vector{Float64}) = begin
    result = vcat(exp.(u), u .* u)
end
@kernel chained_range(u::Vector{Float64}) = begin
    result = vcat(1:length(u), exp.(u))
end
@kernel chained_converted(u::Vector{Float64}) = begin
    result = vcat(u, 2 .* eachindex(u))
end
@kernel chained_number(u::Vector{Float64}) = begin
    result = vcat(exp.(0.5), u)
end
@kernel chained_single(u::Vector{Float64}) = begin
    result = vcat(u, [2.0] .* u, exp.([0.5]))
end
@kernel chained_literal(u::Vector{Float64}) = begin
    result = [0.0; exp.(u)]
end
# A matrix among the operands makes the result one, which keeps its operand's array.
@kernel chained_matrix(u::Vector{Float64}) = begin
    result = vec(vcat(permutedims(u), exp.(permutedims(u))))
end
const VECTORS = (; chained_ordered, chained_simplex, chained_named, chained_comprehension,
    chained_keyword, chained_nested, chained_recipes, chained_reread, chained_recipes_reread,
    chained_looped, chained_alias, chained_input, chained_widened, chained_first,
    chained_middle, chained_two, chained_range, chained_converted, chained_number,
    chained_single, chained_literal, chained_matrix)

# The arrays each chain allocates, in its emitted source. Where `cumsum` may
# not write its operand, or a second dotted operand needs storage, one more.
const ARRAYS = (chained_ordered = 1, chained_simplex = 3, chained_named = 1,
    chained_comprehension = 1, chained_keyword = 1, chained_nested = 1, chained_recipes = 1,
    chained_reread = 3, chained_recipes_reread = 3, chained_alias = 3, chained_input = 2,
    chained_first = 1, chained_middle = 1, chained_two = 2, chained_range = 1,
    chained_converted = 2, chained_number = 1, chained_literal = 1)
# The exception runtime tracks an argument just computed, not a local's last
# read, and gives a `cumsum` that a `vcat` operand reads an array of its own.
const EXCEPTIONS_ARRAYS = merge(ARRAYS, (chained_named = 2, chained_recipes = 2, chained_simplex = 4))
# It also refuses a second name for an owned array, as `chained_alias` has.
vectors(runtime) = runtime === :portable ? VECTORS :
    Base.structdiff(VECTORS, NamedTuple{(:chained_alias,)})

# Errors, by the statuses of docs/src/cpp-arrays.md: an operand's own error
# comes before a later one's, as Julia evaluates them.
@kernel chained_mismatch(u::Vector{Float64}, v::Vector{Float64}) = begin
    result = vcat(u, u .+ v)
end
@kernel chained_domain(u::Vector{Float64}, v::Vector{Float64}) = begin
    result = vcat(u, sqrt.(v))
end
@kernel chained_domain_first(u::Vector{Float64}, v::Vector{Float64}) = begin
    result = vcat(sqrt.(v), u .+ v)
end
@kernel chained_mismatch_first(u::Vector{Float64}, v::Vector{Float64}) = begin
    result = vcat(u .+ v, sqrt.(v))
end
const ERRORS = (; chained_mismatch, chained_domain, chained_domain_first, chained_mismatch_first)

const RUNTIMES = (:portable, :exceptions)
const DOUBLES = "const double*, int64_t"

# An entry of the exception runtime behind the portable one's C signature.
function checked_entry(name, inputs)
    params = join(("const double* p$i, int64_t n$i" for i in 1:inputs), ", ")
    passed = join(("p$i, n$i" for i in 1:inputs), ", ")
    """
    extern "C" int checked_$name($params, double* out, int64_t capacity, int64_t* count) {
      try { *count = $name($passed, out, capacity); return 0; }
      catch (const std::invalid_argument&) { return 1; }
      catch (const std::domain_error&) { return 4; }
    }
    """
end

function with_library(f, sources, runtime)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    flags = runtime === :portable ? ["-fno-exceptions"] : String[]
    mktempdir() do dir
        file, library = joinpath(dir, "chained.cpp"), joinpath(dir, "chained." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end

point(n) = [sin(1.7i) + (i == 3 ? 0.0 : 0.1) for i in 1:n]
# An array the source allocates: filled with a value, or for a loop that
# writes each of its entries.
const ALLOCATION = r"rk_cpp::(?:filled|uninitialized)<"

# A portable entry also runs through one workspace, kept across a kernel's
# inputs: each call takes back blocks an earlier call wrote (`rk_cpp::
# uninitialized` leaves their entries as they were), so an entry it read
# before writing would differ from its call without a workspace. `f` gets
# `nothing` for the exception runtime.
function with_workspace(f, handle, name, runtime)
    runtime === :portable || return f(nothing)
    workspace = ccall(Libdl.dlsym(handle, Symbol(name, :_workspace_new)), Ptr{Cvoid}, ())
    entry = Libdl.dlsym(handle, Symbol(name, :_ws))
    try
        f((u, out, written) -> ccall(entry, Cint, (Ptr{Cvoid}, Ptr{Float64}, Int64, Ptr{Cvoid}, Int64, Ref{Int64}),
                                     workspace, u, length(u), out, length(out), written))
    finally
        ccall(Libdl.dlsym(handle, Symbol(name, :_workspace_free)), Cvoid, (Ptr{Cvoid},), workspace)
    end
end
# Whether the workspace call of `u` writes `out`, the call's result without one.
function reused(call, u, out)
    again, written = similar(out), Ref(Int64(-1))
    call(u, again, written) == 0 && written[] == length(out) && isequal(again, out)
end

function check_values(runtime)
    kernels = vectors(runtime)
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(kernels)]
    arrays = runtime === :portable ? ARRAYS : EXCEPTIONS_ARRAYS
    for (name, source) in zip(keys(kernels), sources)
        haskey(arrays, name) || continue
        @test (name, count(ALLOCATION, source)) == (name, arrays[name])
    end
    runtime === :exceptions && append!(sources, (checked_entry(name, 1) for name in keys(kernels)))
    prefix = runtime === :exceptions ? "checked_" : ""
    with_library(sources, runtime) do handle
        for (name, spec) in pairs(kernels)
            native, fn = prepare(spec; want=:result), Libdl.dlsym(handle, Symbol(prefix, name))
            inputs = [point.([0, 1, 2, 3, 5, 127, 128, 129, 130, 300]); [[NaN, 1.0, -Inf], [-0.0], [0.0, -0.0]]]
            with_workspace(handle, name, runtime) do reuse
                for u in inputs
                    before, expected = copy(u), native(u)
                    out, n = fill(NaN, length(expected)), Ref(Int64(-1))
                    @test ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                        u, length(u), out, length(out), n) == 0
                    @test n[] == length(expected)
                    @test isapprox(out, expected; nans=true, rtol=1e-13) ||
                        any(!isfinite, expected) && isequal(isfinite.(out), isfinite.(expected))
                    @test isequal(u, before)
                    reuse === nothing || @test (name, length(u), reused(reuse, u, out)) == (name, length(u), true)
                end
            end
        end
    end
end

@testset "C++ chains of vector operations: $runtime" for runtime in RUNTIMES
    check_values(runtime)
end

const ERROR_CASES = (
    ([1.0, 2.0], [1.0, 4.0]), ([1.0, 2.0], [1.0, 2.0, 3.0]), ([1.0, 2.0], [1.0, -4.0]),
    ([1.0, 2.0], [1.0, 2.0, -3.0]), (Float64[], Float64[]), ([1.0, 2.0], [-1.0]))
# The exception runtime throws `std::domain_error` for an InexactError too.
function check_errors(runtime, kernels = ERRORS; cases = ERROR_CASES)
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(kernels)]
    runtime === :exceptions && append!(sources, (checked_entry(name, 2) for name in keys(kernels)))
    prefix = runtime === :exceptions ? "checked_" : ""
    with_library(sources, runtime) do handle
        function status(name, u, v)
            out, n = fill(NaN, 256), Ref(Int64(-1))
            ccall(Libdl.dlsym(handle, Symbol(prefix, name)), Cint,
                (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                u, length(u), v, length(v), out, length(out), n)
        end
        native(name, u, v) = try
            prepare(getfield(kernels, name); want=:result)(u, v)
            0
        catch err
            err isa DimensionMismatch ? 1 : err isa DomainError ? 4 :
                err isa InexactError ? (runtime === :portable ? 7 : 4) : rethrow()
        end
        for name in keys(kernels), (u, v) in cases
            @test (name, u, v, status(name, u, v)) == (name, u, v, native(name, u, v))
        end
    end
end

@testset "C++ chains keep Julia's error order: $runtime" for runtime in RUNTIMES
    check_errors(runtime)
end

# `cumsum` of a concatenation sums over the concatenation's own storage, and
# the loops RK writes over an array's extent read and write in range
# (docs/src/cpp-arrays.md). These use only correctly rounded operations, so
# the sums equal Julia's bit for bit, a zero's sign and integer wraparound
# included, on both sides of the 128 entries that make one block of Julia's
# pairwise sum.
@kernel summed_tail(u::Vector{Float64}) = begin
    result = cumsum(vcat(u, u ./ 3.0))
end
@kernel summed_head(u::Vector{Float64}) = begin
    result = cumsum(vcat(sqrt.(abs.(u)), u, 0.25))
end
@kernel summed_number(u::Vector{Float64}) = begin
    result = cumsum(vcat(1.5, u))
end
@kernel summed_range(u::Vector{Float64}) = begin
    result = cumsum(vcat(1:length(u), u .* u))
end
@kernel summed_names(u::Vector{Float64}) = begin
    result = cumsum(vcat(u, u, -0.0))
end
@kernel summed_integers(u::Vector{Float64}) = begin
    result = cumsum(vcat(eachindex(u), 3 .* eachindex(u)))
end
@kernel summed_wrapped(u::Vector{Float64}) = begin
    result = cumsum(vcat(9223372036854775000, eachindex(u)))
end
const SUMMED = (; summed_tail, summed_head, summed_number, summed_range, summed_names,
    summed_integers, summed_wrapped)
@kernel unsummed_head(u::Vector{Float64}) = begin
    result = vcat(sqrt.(abs.(u)), u, 0.25)
end

# Whether the kernel's own code tests an operand for an extent of 1, or calls
# the runtime's read that does. The runtime defines that read in one template,
# and names it without `rk_cpp::`.
selects_repeat(source) = any(eachsplit(source, '\n')) do line
    occursin("rk_cpp::broadcast_get(", line) ||
        (occursin("== 1 ? 1 :", line) && !startswith(line, "template<"))
end

function check_summed(runtime)
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(SUMMED)]
    for (name, source) in zip(keys(SUMMED), sources)
        @test (name, count(ALLOCATION, source)) == (name, 1)
        # A dotted operand that reads one array, which spans its axis alone,
        # selects no repeat of an extent of 1. (`u .* u` reads `u` under two
        # names, so each of them may repeat.)
        name in (:summed_tail, :summed_head, :summed_integers) &&
            @test (name, selects_repeat(source)) == (name, false)
        # In range, the portable stores compare no bound.
        runtime === :portable &&
            @test (name, occursin("rk_cpp::store(rk_context", source), occursin("rk_cpp::in_range_store(", source)) ==
                (name, false, true)
    end
    # The dotted operand's body is emitted once, as for the concatenation alone.
    plain = cpp_source(unsummed_head; want=:result, name=:unsummed_head, runtime)
    @test count("sqrt(", sources[2]) == count("sqrt(", plain)
    check_vector_results(SUMMED, sources, runtime, [0:3; 62:66; 125:131; 255:258; 300; 4097])
end

# Compile `sources`, the kernels of `kernels` with one vector argument and a
# vector result, and check each against Julia at the lengths `lengths`, bit for
# bit and with the sign of each zero; or, not `exact`, to a relative 1e-13, as
# C++'s `logsumexp` agrees with Julia's.
function check_vector_results(kernels, sources, runtime, lengths; exact = true)
    sources = copy(sources)
    if runtime === :exceptions
        for (name, spec) in pairs(kernels)
            type = eltype(prepare(spec; want=:result)([0.5])) === Int64 ? "int64_t" : "double"
            push!(sources, """
                extern "C" int checked_$name(const double* p, int64_t n, $type* out, int64_t capacity, int64_t* count) {
                  try { *count = $name(p, n, out, capacity); return 0; }
                  catch (...) { return 1; }
                }
                """)
        end
    end
    prefix = runtime === :exceptions ? "checked_" : ""
    with_library(sources, runtime) do handle
        for (name, spec) in pairs(kernels)
            native, fn = prepare(spec; want=:result), Libdl.dlsym(handle, Symbol(prefix, name))
            with_workspace(handle, name, runtime) do reuse
                for n in lengths, u in (point(n) .* 3, [isodd(i) ? -0.0 : 0.0 for i in 1:n],
                                        [i == 2 ? NaN : (-1.0)^i * 1e10 / i for i in 1:n])
                    expected = native(u)
                    out, written = similar(expected), Ref(Int64(-1))
                    @test ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Cvoid}, Int64, Ref{Int64}),
                        u, n, out, length(out), written) == 0
                    @test written[] == length(expected)
                    if exact
                        @test (name, n, all(map(isequal, out, expected)), signbit.(out) == signbit.(expected)) ==
                            (name, n, true, true)
                    else
                        @test (name, n, isapprox(out, expected; nans = true, rtol = 1e-13)) == (name, n, true)
                    end
                    reuse === nothing || @test (name, n, reused(reuse, u, out)) == (name, n, true)
                end
            end
        end
    end
end

@testset "C++ cumsum of a concatenation sums as Julia does: $runtime" for runtime in RUNTIMES
    check_summed(runtime)
end

# A plate's cells read their operands as a broadcast does: in range at the
# loop's index where one array spans the axis alone, and repeating an extent of
# 1 where several do.
@kernel plated_sole(u::Vector{Float64}) = begin
    result = plate(u) do ui
        ui * ui + 1.0
    end
end
@kernel plated_pair(u::Vector{Float64}) = begin
    w = u[1:min(1, length(u))]
    result = plate(u, w) do ui, wi
        ui - 2.0 * wi
    end
end
const PLATED = (; plated_sole, plated_pair)

@testset "C++ plate cells read their operands in range: $runtime" for runtime in RUNTIMES
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(PLATED)]
    # The second kernel's operand of one entry does repeat.
    @test selects_repeat.(sources) == [false, true]
    if runtime === :portable
        @test occursin("rk_cpp::in_range_get(rk_u, rk_plate_index)", sources[1])
        @test occursin("rk_cpp::broadcast_get(", sources[2])
        @test all(s -> occursin("rk_cpp::in_range_store(rk_plate_output", s), sources)
    end
    check_vector_results(PLATED, sources, runtime, [0:3; 64])
end

# A dotted expression writes its result over a local array that only that
# local holds and that the expression reads for the last time: at the index
# of its loop, and in calls with a number for result that run before the loop.
@traceable chained_normalized(z) = z .- logsumexp(z)
@kernel reused_local(u::Vector{Float64}) = begin
    result = begin
        z = u .* 2.0
        z .- logsumexp(z)
    end
end
@kernel reused_parameter(u::Vector{Float64}) = begin
    result = chained_normalized(exp.(u))
end
@kernel reused_nested(u::Vector{Float64}) = begin
    result = begin
        z = u .+ 1.0
        exp.(z .* z .- sum(z))
    end
end
# A singleton operand of a longer broadcast keeps its storage at run time.
@kernel reused_singleton(u::Vector{Float64}) = begin
    result = begin
        z = u[1:min(1, length(u))] .* 2.0
        z .+ u
    end
end
const REUSED = (; reused_local, reused_parameter, reused_nested, reused_singleton)
# Its storage stays its own where it is read again later, read in a loop, read
# whole by each cell or into another array first, or where it is the caller's
# input.
@kernel kept_reread(u::Vector{Float64}) = begin
    result = begin
        z = u .* 2.0
        y = z .- logsumexp(z)
        vcat(y, z)
    end
end
@kernel kept_looped(u::Vector{Float64}) = begin
    result = begin
        z = u .* 2.0
        s = zeros(length(u))
        for k in 1:2
            s = s .+ (z .- k)
        end
        s
    end
end
@traceable chained_first_times(a, v) = a * v[1]
@kernel kept_whole(u::Vector{Float64}) = begin
    result = begin
        z = u .* 2.0 .+ 1.0
        chained_first_times.(z, Ref(z))
    end
end
@kernel kept_summed(u::Vector{Float64}) = begin
    result = begin
        z = u .* 2.0
        z .- cumsum(z)
    end
end
@kernel kept_input(u::Vector{Float64}) = begin
    result = u .- logsumexp(u)
end
const KEPT = (; kept_reread, kept_looped, kept_whole, kept_summed, kept_input)
const REUSE = r"rk_broadcast_output\w* = rk_\w+\.n == rk_broadcast_length\w* \? rk_\w+ :"

@testset "C++ dotted expressions write over a local they read last: $runtime" for runtime in RUNTIMES
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(merge(REUSED, KEPT))]
    reused = [occursin(REUSE, s) for s in sources]
    @test reused == [runtime === :portable && name in keys(REUSED) for name in keys(merge(REUSED, KEPT))]
    check_vector_results(merge(REUSED, KEPT), sources, runtime, [0:3; 5; 64; 129]; exact = false)
end

# A `cumsum` that a lazy `vcat` operand reads directly sums into that operand's
# part of the `vcat` block, which the loop then reads at each index before it
# stores there: the snag's simplex transform, an operand at an offset, and the
# first of two sums (the second has an array of its own).
@kernel into_simplex(u::Vector{Float64}) = begin
    result = begin
        j = eachindex(u)
        w = u ./ sqrt.(j .* (j .+ 1.0))
        vcat(0.0, .-(cumsum(w) .+ j .* w))
    end
end
@kernel into_offset(u::Vector{Float64}) = begin
    result = vcat(u, cumsum(u) .* 0.5, 2.0)
end
@kernel into_two(u::Vector{Float64}) = begin
    result = begin
        v = u .* 2.0
        vcat(0.0, cumsum(u) .- cumsum(v) .+ v)
    end
end
# A sum of extent 1 under a longer loop, which repeats its entry, is the last
# entry of the operand's part, which the loop stores only after its last read.
@kernel into_singleton(u::Vector{Float64}) = begin
    result = begin
        w = u[1:min(1, length(u))]
        vcat(0.5, cumsum(w) .+ u .+ w)
    end
end
const INTO = (; into_simplex, into_offset, into_two, into_singleton)
# An integer sum under a floating-point `vcat` takes the broadcast of its own
# array, and so an array of its own; so does a sum of another element type than
# a block it is read into (`Float32` or integer sums under a `Float64` `vcat`);
# a sum over storage only its input holds writes over that storage instead.
@kernel apart_promoted(u::Vector{Float64}) = begin
    result = begin
        k = eachindex(u) .* 2
        vcat(0.5, cumsum(k) .+ k)
    end
end
@kernel apart_alone(u::Vector{Float64}) = begin
    result = begin
        w = u .* 2.0
        vcat(0.0, cumsum(w) .+ 1.0)
    end
end
@kernel apart_single(u::Vector{Float64}) = begin
    result = begin
        w = Float32.(u)
        vcat(0.0, Float64.(cumsum(w) .+ w))
    end
end
@kernel apart_integer(u::Vector{Float64}) = begin
    result = begin
        k = eachindex(u) .* 2
        vcat(0.5, cumsum(k) .* 0.5 .+ k)
    end
end
const APART = (; apart_promoted, apart_alone, apart_single, apart_integer)
const INTO_BLOCK = r"rk_cumsum_output\w* = rk_cpp::array<double>\{rk_vcat\w*\.data \+ rk_vcat_before\w* \+ \(rk_broadcast_length\w* - rk_cumsum_output\w*\.n\), "
const DEFERRED = r"rk_cpp::array<\w+> rk_cumsum_output\w*\{nullptr, "

@testset "C++ cumsum sums into a vcat block: $runtime" for runtime in RUNTIMES
    kernels = merge(INTO, APART)
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(kernels)]
    portable = runtime === :portable
    counts = [(name, count(INTO_BLOCK, s), count(DEFERRED, s)) for (name, s) in zip(keys(kernels), sources)]
    @test counts == [(:into_simplex, 1, 1), (:into_offset, 1, 1), (:into_two, 1, 2), (:into_singleton, 1, 1),
                     (:apart_promoted, 0, 1), (:apart_alone, 0, 0), (:apart_single, 0, 1),
                     (:apart_integer, 0, 1)] .|> (c -> portable ? c : (c[1], 0, 0))
    check_vector_results(kernels, sources, runtime, [0:3; 5; 64; 127:130; 300])
end

# A step vector that only the next recipe reads, a `vcat` whose last dotted
# operand reads it, is computed in that operand's loop wherever every array
# the loop reads has the vector's length. Only a running `cumsum` limits the
# length to 128 (docs/src/cpp-vector-chains.md). These are
# recipes, as the snag's transform is: the transform itself, with and without
# its normalization, a vector read three times, one with no `cumsum`, and a
# `Float32` vector whose sums are `Float32`.
@kernel steps_simplex(u::Vector{Float64}) = begin
    j = eachindex(u)
    w = u ./ sqrt.(j .* (j .+ one(eltype(u))))
    result = vcat(zero(eltype(w)), .-(cumsum(w) .+ j .* w))
end
@kernel steps_transform(u::Vector{Float64}) = begin
    j = eachindex(u)
    w = u ./ sqrt.(j .* (j .+ one(eltype(u))))
    z = vcat(zero(eltype(w)), .-(cumsum(w) .+ j .* w))
    result = z .- logsumexp(z)
end
@kernel steps_thrice(u::Vector{Float64}) = begin
    w = u .* u .+ 1.0
    result = vcat(1.0, cumsum(w) .* w .+ w)
end
@kernel steps_plain(u::Vector{Float64}) = begin
    w = u .* 2.0
    result = vcat(0.0, w .+ 1.0, 2.0)
end
@kernel steps_with_sum(u::Vector{Float64}) = begin
    w = u .* 2.0
    result = vcat(0.0, cumsum(w) .+ 1.0, 2.0)
end
@kernel steps_single(u::Vector{Float64}) = begin
    w = Float32.(u)
    result = vcat(0.0, Float64.(cumsum(w) .+ w))
end
const STEPS = (; steps_simplex, steps_transform, steps_thrice, steps_plain, steps_with_sum, steps_single)
# Computed first, into an array of their own: a vector a second recipe reads,
# one whose reader's loop can set an error itself (`sqrt`), and one whose
# reader computes another operand first (`Float64(length(u))`).
@kernel steps_shared(u::Vector{Float64}) = begin
    w = u .* 3.0
    z = vcat(0.0, cumsum(w))
    result = vcat(z, w)
end
@kernel steps_rooted(u::Vector{Float64}) = begin
    w = u .* u
    result = vcat(0.0, sqrt.(cumsum(w) .+ 1.0))
end
@kernel steps_counted(u::Vector{Float64}) = begin
    w = u .* 2.0
    result = vcat(Float64(length(u)), cumsum(w) .+ w)
end
const UNSTEPPED = (; steps_shared, steps_rooted, steps_counted)
const FUSED = r"if \(rk_step_length\w* >= 0[ )]"
const BLOCK_LIMIT = r"rk_step_length\w* <= 128\b"
const RUNNING = r"rk_step_partial\w* \+= rk_step_entry"
# Julia computes the vector before its reader: its errors come before the
# reader's axis check, and an entry's error before a later one's.
@kernel steps_domain(u::Vector{Float64}, v::Vector{Float64}) = begin
    w = sqrt.(v)
    result = vcat(0.0, cumsum(w) .+ u)
end
@kernel steps_plain_domain(offsets::Vector{Float64}, values::Vector{Float64}) = begin
    steps = sqrt.(values)
    result = vcat(0.0, steps .+ offsets)
end
@kernel steps_mismatch(u::Vector{Float64}, v::Vector{Float64}) = begin
    w = u .+ v
    result = vcat(0.0, cumsum(w) .* sqrt.(w))
end
const STEP_ERRORS = (; steps_domain, steps_plain_domain, steps_mismatch)
# An entry's `sqrt` fails with a DomainError and its `Int64` with an
# InexactError, the `sqrt` first. The status is Julia's first error, a later
# entry's other error included, in the fused loop and past 128 entries.
@kernel steps_first_error(u::Vector{Float64}, v::Vector{Float64}) = begin
    w = sqrt.(v) .+ Int64.(u)
    result = vcat(0.0, cumsum(w) .+ u)
end
@kernel steps_plain_first_error(offsets::Vector{Float64}, values::Vector{Float64}) = begin
    steps = sqrt.(values) .+ Int64.(offsets)
    result = vcat(0.0, steps .+ offsets)
end
const FIRST_ERROR_CASES = (
    ([1.0, 2.5], [-1.0, 4.0]), ([1.5, 2.0], [1.0, -4.0]), ([1.0, 2.0], [-1.0, -4.0]),
    ([1.5, 2.5], [4.0, 4.0]), ([1.5], [-1.0]), ([1.0, 2.0], [1.0, 4.0]),
    ([1.0; fill(1.5, 129)], [1.0; fill(-1.0, 129)]), ([1.5; fill(1.0, 129)], [1.0; fill(-1.0, 129)]))

@testset "C++ computes a step vector in its reader's loop: $runtime" for runtime in RUNTIMES
    kernels = merge(STEPS, UNSTEPPED)
    sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec) in pairs(kernels)]
    fused = [(name, count(FUSED, s), count(RUNNING, s)) for (name, s) in zip(keys(kernels), sources)]
    portable = runtime === :portable
    @test fused == [(:steps_simplex, 1, 1), (:steps_transform, 1, 1), (:steps_thrice, 1, 1),
                    (:steps_plain, 1, 0), (:steps_with_sum, 1, 1), (:steps_single, 1, 1), (:steps_shared, 0, 0),
                    (:steps_rooted, 0, 0), (:steps_counted, 0, 0)] .|> (c -> portable ? c : (c[1], 0, 0))
    @test count.(Ref(BLOCK_LIMIT), sources) == count.(Ref(RUNNING), sources)
    exact = [name !== :steps_transform for name in keys(kernels)]
    lengths = [0:3; 5; 64; 127:130; 300]
    check_vector_results(NamedTuple{keys(kernels)[exact]}(kernels), sources[exact], runtime, lengths)
    check_vector_results(NamedTuple{keys(kernels)[.!exact]}(kernels), sources[.!exact], runtime, lengths;
                         exact = false)
    check_errors(runtime, STEP_ERRORS;
                 cases = (ERROR_CASES..., (ones(129), ones(130)), (ones(129), [ones(129); -1.0])))
    first_errors = (; steps_first_error, steps_plain_first_error)
    for (name, spec) in pairs(first_errors)
        source = cpp_source(spec; want=:result, name, runtime)
        @test count(FUSED, source) == (portable ? 1 : 0)
        @test count(BLOCK_LIMIT, source) == (portable && name === :steps_first_error ? 1 : 0)
    end
    check_errors(runtime, first_errors; cases = FIRST_ERROR_CASES)
end

# Static Enzyme through the reused storage, against native Enzyme.
@kernel chained_ordered_loss(u::Vector{Float64}) = begin
    result = begin
        n = length(u)
        y = cumsum(vcat(view(u, 1:min(1, n)), exp.(view(u, 2:n))))
        sum(y .* y)
    end
end
@kernel chained_simplex_loss(u::Vector{Float64}) = begin
    result = begin
        j = eachindex(u)
        w = u ./ sqrt.(j .* (j .+ one(eltype(u))))
        z = vcat(zero(eltype(w)), .-(cumsum(w) .+ j .* w))
        p = exp.(z .- logsumexp(z))
        sum(p .* p)
    end
end
@kernel chained_nested_loss(u::Vector{Float64}) = begin
    result = begin
        x = exp.(u)
        y = cumsum(cumsum(x .* x))
        sum(sin.(y))
    end
end
@kernel chained_normalized_loss(u::Vector{Float64}) = begin
    result = begin
        p = chained_normalized(exp.(u))
        sum(p .* p)
    end
end
const LOSSES = (; chained_ordered_loss, chained_simplex_loss, chained_nested_loss, chained_normalized_loss)
# The snag's transform as recipes, its step vector computed in its reader's loop.
@kernel steps_simplex_loss(u::Vector{Float64}) = begin
    j = eachindex(u)
    w = u ./ sqrt.(j .* (j .+ one(eltype(u))))
    z = vcat(zero(eltype(w)), .-(cumsum(w) .+ j .* w))
    p = exp.(z .- logsumexp(z))
    result = sum(p .* p)
end
@kernel steps_plain_loss(u::Vector{Float64}) = begin
    steps = u .* 2.0
    joined = vcat(0.0, steps .+ 1.0, 2.0)
    result = sum(joined .* joined)
end
const STEP_LOSSES = (; steps_simplex_loss, steps_plain_loss)

@testset "Static Enzyme through C++ chains of vector operations" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        sources = [cpp_source(spec; want=:result, name, runtime=:portable, gradient=:u) for (name, spec) in pairs(LOSSES)]
        # Each loss differentiates a dotted result written over its operand.
        @test all(s -> occursin(REUSE, s), sources)
        stepped = [cpp_source(spec; want=:result, name, runtime=:portable, gradient=:u)
                   for (name, spec) in pairs(STEP_LOSSES)]
        @test all(occursin.(Ref(FUSED), stepped))
        @test occursin.(Ref(RUNNING), stepped) == [true, false]
        @test occursin.(Ref(BLOCK_LIMIT), stepped) == [true, false]
        append!(sources, stepped)
        mktempdir() do dir
            file, ll, ell, bc, library = (joinpath(dir, "chained" * ext) for ext in
                (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
            write(file, join(sources, "\n"))
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            run(`$clang -O2 -shared -fPIC $bc -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (name, spec) in pairs(merge(LOSSES, STEP_LOSSES)), n in (0, 1, 2, 5, 20, 127, 128, 129, 130, 300)
                    native = prepare(spec; want=:result)
                    u = point(n) ./ 10
                    before, expected = copy(u), zero(u)
                    Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active, Enzyme.Duplicated(u, expected))
                    value, du = Ref(NaN), fill(NaN, n)
                    @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                        (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}), u, n, value, du) == 0
                    @test value[] ≈ native(u) rtol=1e-12
                    @test du ≈ expected rtol=1e-10
                    @test u == before
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end # module
