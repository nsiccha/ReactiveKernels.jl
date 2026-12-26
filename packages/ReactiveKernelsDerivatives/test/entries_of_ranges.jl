# What a cell of a plate, or a function called with a dot, computes with an entry of its
# operand has the value that Julia gives for that entry. Julia answers `r ./ c` for a range
# `r` with a new range, whose entries are others: `NaN` for `c == 0`, where `r[k] / c` is
# `Inf`. Each value here is compared with a plain Julia function of single entries.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
import ReactiveKernelsJS
isdefined(@__MODULE__, :difference) || include("differences.jl")

module RangeEntries
using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _student_log1p
slower(i, c) = i / c
eased(i, c) = i > 2 ? i / c : c - i
kept(i, c) = i
# The condition is the same for all entries, and one arm gives the entry as it is.
shifted(i, down, c) = (down ? i - one(i) : i) / c
const OPERANDS = (; unit = 1:10, one_to = Base.OneTo(10), steps = 0.1:0.1:1.0, linear = LinRange(-1.0, 2.0, 6), wraps = 0xfa:0xff,
    small = UInt8[250, 3, 255], flags = BitVector([1, 0, 1]), part = view([0.5, -1.0, 3.0, 2.0], 2:4))
# A name, the kernel's sum over `r`, and the same for one entry `i`. `a` and `c` are parameters.
const PLACES = (
    (:plus, :(sum(plate(r) do i; q[1] * (i + q[2]); end)), :(a * (i + c))),
    (:minus, :(sum(plate(r) do i; q[1] * (i - q[2]); end)), :(a * (i - c))),
    (:from, :(sum(plate(r) do i; q[1] * (q[2] - i); end)), :(a * (c - i))),
    (:times, :(sum(plate(r) do i; q[1] * (i * q[2]); end)), :(a * (i * c))),
    (:over, :(sum(plate(r) do i; q[1] * exp(-(i / q[2])); end)), :(a * exp(-(i / c)))),
    # The number beside the entry has no gradient.
    (:compared, :(sum(plate(r) do i; q[1] * (i / s >= 7 / s); end)), :(a * (i / 0.3 >= 7 / 0.3))),
    (:in_eight_bits, :(sum(plate(r) do i; q[1] * (i + 0x03) + q[2]; end)), :(a * (i + 0x03) + c)),
    (:chosen, :(sum(plate(r) do i; q[1] * ifelse(i > 2, i / q[2], q[2] - i); end)), :(a * ifelse(i > 2, i / c, c - i))),
    (:decided, :(sum(plate(r) do i; i > 2 ? q[1] * (i / q[2]) : q[2] - i; end)), :(i > 2 ? a * (i / c) : c - i)),
    (:called, :(sum(q[1] .* exp.(-slower.(r, q[2])))), :(a * exp(-slower(i, c)))),
    (:called_choice, :(sum(q[1] .* eased.(r, q[2]))), :(a * eased(i, c))),
    # The entries as they are, handed on by an arm that all cells share or by a function.
    (:handed_on, :(sum(plate(r) do i; j = s > 1 ? i / s : i; q[1] * exp(-(j / q[2])); end)), :(a * exp(-(i / c)))),
    (:left_alone, :(sum(plate(r) do i; j = s < 1 ? i / s : i; q[1] * exp(-(j / q[2])); end)), :(a * exp(-((i / 0.3) / c)))),
    (:called_kept, :(sum(q[1] .* exp.(-(kept.(r, q[2]) ./ q[2])))), :(a * exp(-(i / c)))),
    (:called_shared, :(sum(q[1] .* shifted.(r, s > 1, q[2]))), :(a * (i / c))),
    # The core's form of a power of `exp` multiplies by the entry.
    (:power, :(sum(plate(r) do i; q[1] * exp(i)^-q[2]; end)), :(a * exp(float(i))^-c)),
    (:filled, :(begin
        y = zeros(length(r))
        for k in eachindex(r)
            y[k] = r[k] / q[2]
        end
        q[1] * sum(y)
    end), :(a * (i / c))))
const EVERYWHERE = (:over, :compared, :in_eight_bits, :called)
# Both arms have to give one type.
const OF_FLOATS = (:handed_on, :left_alone)
for (operand, r) in pairs(OPERANDS), (place, body, entry) in PLACES
    operand in (place in OF_FLOATS ? (:steps, :linear) : (:unit, :steps, :wraps)) || place in EVERYWHERE || continue
    @eval @kernel $(Symbol(place, :_, operand))(q::Vector{Float64}, r::$(typeof(r)), s::Float64) = begin
        lp::Float64 = $body
    end
end
for (place, _, entry) in PLACES
    @eval $(Symbol(:entry_, place))(i, a, c) = $entry
end
@kernel over_a_count(q::Vector{Float64}, n::Int) = begin
    lp::Float64 = sum(plate(1:n) do i; q[1] * exp(-(i / q[2])); end)
end
# Both the array and the positions are ranges.
@kernel range_in_range(q::Vector{Float64}, x::typeof(0.1:0.1:1.0), r::UnitRange{Int}) = begin
    lp::Float64 = sum(plate(r) do i; (x[i] == 0.1 * i) * q[1] + x[i]; end)
end
# A dot of the author's over a range means what Julia means by it.
@kernel dotted_range(q::Vector{Float64}, r::UnitRange{Int}) = begin
    lp::Float64 = sum(exp.(-(r ./ q[1])))
end
# The slope in `q[1]` is a sum over `-i / q[1]^2`, infinite at 0.
@kernel slopes_of_range(q::Vector{Float64}, r::UnitRange{Int}) = begin
    lp::Float64 = sum(plate(r) do i; i / q[1]; end)
end
# Julia calls a function that a sum takes for each entry, where a dot would give a range.
less(i) = -i
const REDUCED = (summed = :(sum(-, r)), summed_own = :(sum(less, r)), kept = :(sum(+, r)), largest = :(maximum(-, r)),
    smallest = :(minimum(-, r)), dotted = :(sum(.-r)))
const REDUCED_OVER = (; eight = Int8(-128):Int8(-125), unsigned = 0x00:0x05, steps = 0.1:0.1:1.0)
for (over, r) in pairs(REDUCED_OVER), (name, body) in pairs(REDUCED)
    @eval @kernel $(Symbol(name, :_, over))(q::Vector{Float64}, r::$(typeof(r))) = begin
        lp::Float64 = q[1] * $body
    end
    @eval $(Symbol(:by_julia_, name))(r) = $body
end
# The core's form of this function takes the entry minus `log(abs(q[1]))`.
@kernel law_of_range(q::Vector{Float64}, r::typeof(1.0:3.0)) = begin
    lp::Float64 = sum(plate(r) do i; _student_log1p(3.0, exp(i) / q[1]); end)
end
# A range that has no name in the kernel: a constant of the module, one put into the source, and one quoted there.
const FIXED = Int8(-128):Int8(-125)
lowered(i, c) = (i - Int8(3)) * c
const UNNAMED = (constant = :FIXED, spliced = FIXED, quoted = QuoteNode(FIXED))
const OF_UNNAMED = (summed = r -> :(q[1] * sum(-, $r)), cells = r -> :(sum(plate($r) do i; q[1] * -i; end)), below = r -> :(sum(lowered.($r, q[1]))),
    cells_below = r -> :(sum(plate($r) do i; (i - $(Int8(3))) * q[1]; end)))
for (kind, r) in pairs(UNNAMED), (name, body) in pairs(OF_UNNAMED)
    @eval @kernel $(Symbol(name, :_, kind))(q::Vector{Float64}) = begin
        lp::Float64 = $(body(r))
    end
end
# A number with an `identity` of its own, which Julia calls for no entry here.
struct Tag <: Real
    v::Float64
end
Tag(x::Tag) = x
Base.identity(x::Tag) = Tag(7 * x.v)
Base.:+(x::Tag, y::Tag) = Tag(x.v + y.v)
Base.:*(n::Integer, x::Tag) = Tag(n * x.v)
Base.:*(x::Tag, c::Float64) = x.v * c
const TAGGED = StepRangeLen{Tag,Tag,Tag,Int}(Tag(1), Tag(1), 3, 1)
doubled(i, c) = (i * 2.0) * c
@kernel tagged_cells(q::Vector{Float64}, r::typeof(TAGGED)) = begin
    lp::Float64 = sum(plate(r) do i; (i * 2.0) * q[1]; end)
end
@kernel tagged_dot(q::Vector{Float64}, r::typeof(TAGGED)) = begin
    lp::Float64 = sum(doubled.(r, q[1]))
end
@kernel sixteen_bits_filled(q::Vector{Float16}, n::Int) = begin
    lp::Float16 = begin
        y = zeros(Float16, n)
        for k in 1:n
            y[k] = q[1]
        end
        sum(y)
    end
end
end

same_number(a, b; rtol = 1e-12) = isequal(a, b) || isapprox(a, b; rtol, atol = 1e-13)
@testset "entries of ranges" begin
    @testset "$place" for (place, _, _) in RangeEntries.PLACES
        entry = getglobal(RangeEntries, Symbol(:entry_, place))
        @testset "$operand" for (operand, r) in pairs(RangeEntries.OPERANDS)
            isdefined(RangeEntries, Symbol(place, :_, operand)) || continue
            kernel = getglobal(RangeEntries, Symbol(place, :_, operand))
            g = gradient_kernel(kernel; active = :q)
            given = prepare(g)
            for r in (r, r[1:1], r[1:0]), c in (2.0, 0.0, 1e-320, 1e308, Inf)
                typeof(r) === typeof(RangeEntries.OPERANDS[operand]) || continue
                # The kernel of a filled array adds up before it multiplies.
                expected = place === :filled ? 1.5 * sum(Float64[i / c for i in r]) : sum(Float64[entry(i, 1.5, c) for i in r])
                @test same_number(first(given([1.5, c], r, 0.3)), expected)
            end
            slopes = last(given([1.5, 2.0], r, 0.3))
            # Of the plain function too: the core's own sum of `q[1] * (i + 0x03)` loses that
            # eight bits wrap (todo `2026-12-26T00-37-01-372-1jb8x9e`).
            @test close_to(slopes, difference(q -> sum(Float64[entry(i, q...) for i in r]), ([1.5, 2.0],), 1); tolerance = 1e-8)
            fixed = prepare_nonallocating(g, [1.5, 2.0], r, 0.3)
            @test last(fixed([1.5, 2.0], r, 0.3)) ≈ slopes
            allocated(fixed, ([1.5, 2.0], r, 0.3))
            @test allocated(fixed, ([1.5, 2.0], r, 0.3)) == 0
        end
    end
end
@testset "entries of ranges: a read, a slope, a dot and 16 bits" begin
    x, r = 0.1:0.1:1.0, 3:8
    @test first(prepare(gradient_kernel(RangeEntries.range_in_range; active = :q))([2.0], x, r)) ≈ sum((x[i] == 0.1 * i) * 2.0 + x[i] for i in r)
    dotted = prepare(gradient_kernel(RangeEntries.dotted_range; active = :q))
    @test isequal(first(dotted([0.0], 1:3)), prepare(RangeEntries.dotted_range; want = :lp)([0.0], 1:3))
    @test first(dotted([2.0], 1:3)) ≈ sum(exp(-i / 2) for i in 1:3)
    @test prepare(gradient_kernel(RangeEntries.slopes_of_range; active = :q))([0.0], 1:3) == (Inf, [-Inf])
    law = prepare(gradient_kernel(RangeEntries.law_of_range; active = :q))
    for c in (0.0, 2.0)
        @test same_number(first(law([c], 1.0:3.0)), sum(RangeEntries._student_log1p(3.0, exp(i) / c) for i in 1.0:3.0))
    end
    @test first(prepare(gradient_kernel(RangeEntries.sixteen_bits_filled; active = :q))(Float16[1], 4096)) === Float16(4096)
end
@testset "entries of ranges: what a sum, a maximum or a minimum takes of each" begin
    @testset "$name over $over" for (over, r) in pairs(RangeEntries.REDUCED_OVER), name in keys(RangeEntries.REDUCED)
        kernel = getglobal(RangeEntries, Symbol(name, :_, over))
        g = gradient_kernel(kernel; active = :q)
        by_julia = Float64(getglobal(RangeEntries, Symbol(:by_julia_, name))(r))
        value, slopes = prepare(g)([1.5], r)
        @test value ≈ 1.5 * by_julia
        @test slopes ≈ [by_julia]
        @test value ≈ prepare(kernel; want = :lp, simplify = false)([1.5], r)
        fixed = prepare_nonallocating(g, [1.5], r)
        @test last(fixed([1.5], r)) ≈ [by_julia]
    end
    # Each entry is negated in eight bits, where a new range is empty.
    @test prepare(gradient_kernel(RangeEntries.summed_eight; active = :q))([1.5], Int8(-128):Int8(-125)) == (375.0, [250.0])
    @test prepare(gradient_kernel(RangeEntries.dotted_eight; active = :q))([1.5], Int8(-128):Int8(-125)) == (0.0, [0.0])
end
@testset "entries of ranges: $name of a range without a name, $kind" for name in keys(RangeEntries.OF_UNNAMED), kind in keys(RangeEntries.UNNAMED)
    by_julia = Float64(name in (:summed, :cells) ? sum(-, RangeEntries.FIXED) : sum(i -> i - Int8(3), RangeEntries.FIXED))
    @test by_julia == 250
    kernel = getglobal(RangeEntries, Symbol(name, :_, kind))
    @test prepare(gradient_kernel(kernel; active = :q))([1.5]) == (1.5 * by_julia, [by_julia])
end
@testset "entries of ranges: numbers with an `identity` of their own" begin
    @test sum(i -> RangeEntries.doubled(i, 1.5), RangeEntries.TAGGED) == 18.0
    for kernel in (RangeEntries.tagged_cells, RangeEntries.tagged_dot)
        @test_throws GradientError gradient_kernel(kernel; active = :q)
    end
end
if ReactiveKernelsJS.default_node() !== nothing
    @testset "entries of ranges in JavaScript" begin
        source = ReactiveKernels.js_source(gradient_kernel(RangeEntries.over_a_count; active = :q); name = :f)
        for c in (2.0, 0.0, Inf), n in (3, 0)
            value, slopes = only(ReactiveKernels.js_run(source, :f, [([1.5, c], n)])).value
            @test same_number(value, sum(Float64[1.5 * exp(-(i / c)) for i in 1:n]))
            c == 2 && @test same_number(slopes[1], sum(Float64[exp(-(i / c)) for i in 1:n]))
        end
    end
end
