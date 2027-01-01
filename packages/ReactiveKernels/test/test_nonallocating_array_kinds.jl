module ArrayKindTests
# A function of the author's can tell the types of arrays apart: a method for `Diagonal`, one for
# `SubArray`. `prepare`, `prepare_nonallocating`, bound data and `prepare_ad` may keep, reuse or copy
# an array, but the function has to get the type that plain Julia gives it. In every kernel here
# `kind(E)` is a factor of the result, so another type is another value and another slope.
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, LinearAlgebra, SparseArrays, StaticArrays, Test
import Enzyme
const REV = AutoEnzyme(; mode = Enzyme.Reverse)
const V = Vector{Float64}

kind(E) = 1000.0
kind(::Vector) = 2.0
kind(::Matrix) = 3.0
kind(::SubArray) = 5.0
kind(::Base.ReshapedArray) = 7.0
kind(::Adjoint) = 11.0
kind(::AbstractRange) = 13.0
kind(::BitVector) = 17.0
kind(::Diagonal) = 19.0
kind(::UpperTriangular) = 23.0
kind(::Symmetric) = 29.0
kind(::SparseMatrixCSC) = 31.0
kind(::StaticArray) = 37.0
# The kind, and two entries of `E` read with those of `u`.
read_two(E::AbstractVector, u) = kind(E) * (E[1] * u[1] + E[2] * u[2])
read_two(E::AbstractMatrix, u) = kind(E) * (E[1, 1] * u[1] + E[end, end] * u[2])

# As an input. With bound data the kernel holds the array itself.
@kernel as_input(u::V, E) = begin; total::Float64 = read_two(E, u); end
const x0 = [1.0, 2.0, -0.5, 0.75]
square(x) = x[1:2] * x[1:2]'
const INPUTS = (
    ("Vector", copy(x0)), ("view", view(copy(x0), 2:3)), ("reshape", reshape(view(copy(x0), 1:4), 2, 2)),
    ("Adjoint", copy(x0)'), ("range", 2:5), ("BitVector", x0 .> 0), ("Diagonal", Diagonal(x0[1:2])),
    ("triangular", UpperTriangular(square(x0))), ("Symmetric", Symmetric(square(x0))), ("sparse", sparse(Diagonal(x0[1:2]))))

# As a result on the way, made from data and from the input that the gradient is taken for.
@kernel vector_of_data(u::V, x::V) = begin; E = 2.0 .* x; total::Float64 = read_two(E, u); end
@kernel view_of_data(u::V, x::V) = begin; E = view(x, 2:3); total::Float64 = read_two(E, u); end
@kernel reshape_of_data(u::V, x::V) = begin; E = reshape(view(x, 1:4), 2, 2); total::Float64 = read_two(E, u); end
@kernel adjoint_of_data(u::V, x::V) = begin; E = x'; total::Float64 = read_two(E, u); end
@kernel range_of_data(u::V, x::V) = begin; E = 2:length(x); total::Float64 = read_two(E, u); end
@kernel mask_of_data(u::V, x::V) = begin; E = x .> 0; total::Float64 = read_two(E, u); end
@kernel diagonal_of_data(u::V, x::V) = begin; E = 2.0 .* Diagonal(x); total::Float64 = read_two(E, u); end
@kernel triangle_of_data(u::V, x::V) = begin; E = abs2.(UpperTriangular(x * x')); total::Float64 = read_two(E, u); end
@kernel symmetric_of_data(u::V, x::V) = begin; E = Symmetric(x * x'); total::Float64 = read_two(E, u); end
@kernel sparse_of_data(u::V, x::V) = begin; E = abs2.(sparse(Diagonal(x))); total::Float64 = read_two(E, u); end
@kernel an_active_vector(u::V, x::V) = begin; E = u .* x; total::Float64 = read_two(E, x); end
@kernel an_active_view(u::V, x::V) = begin; E = view(u, 2:3); total::Float64 = read_two(E, x); end
@kernel an_active_reshape(u::V, x::V) = begin; E = reshape(view(u, 1:4), 2, 2); total::Float64 = read_two(E, x); end
@kernel an_active_adjoint(u::V, x::V) = begin; E = u'; total::Float64 = read_two(E, x); end
@kernel an_active_range(u::V, x::V) = begin; E = u[1] .* (1:4); total::Float64 = read_two(E, x); end
@kernel an_active_mask(u::V, x::V) = begin; E = u .> 0; total::Float64 = read_two(E, x) * u[1]; end
@kernel an_active_diagonal(u::V, x::V) = begin; E = 2.0 .* Diagonal(u); total::Float64 = read_two(E, x); end
@kernel a_product_of_diagonals(u::V, x::V) = begin; E = Diagonal(u) * Diagonal(x); total::Float64 = read_two(E, x); end
@kernel an_active_triangle(u::V, x::V) = begin; E = abs2.(UpperTriangular(u * x')); total::Float64 = read_two(E, x); end
@kernel an_active_symmetric(u::V, x::V) = begin; E = Symmetric(u * u'); total::Float64 = read_two(E, x); end
@kernel an_active_sparse_one(u::V, x::V) = begin; E = abs2.(sparse(Diagonal(u))); total::Float64 = read_two(E, x); end
@kernel an_active_static_vector(u::V, x::V) = begin; E = SVector(1.0, 2.0, 3.0, 4.0) .* u; total::Float64 = read_two(E, x); end
@kernel diagonals_in_cells(u::V, x::V) = begin
    cells = plate(x) do c
        E = c .* Diagonal(u)
        read_two(E, u)
    end
    total::Float64 = sum(cells)
end
const MADE = (
    ("Vector of data", vector_of_data, (u, x) -> read_two(2.0 .* x, u)),
    ("view of data", view_of_data, (u, x) -> read_two(view(x, 2:3), u)),
    ("reshape of data", reshape_of_data, (u, x) -> read_two(reshape(view(x, 1:4), 2, 2), u)),
    ("Adjoint of data", adjoint_of_data, (u, x) -> read_two(x', u)),
    ("range of data", range_of_data, (u, x) -> read_two(2:length(x), u)),
    ("BitVector of data", mask_of_data, (u, x) -> read_two(x .> 0, u)),
    ("Diagonal of data", diagonal_of_data, (u, x) -> read_two(2.0 .* Diagonal(x), u)),
    ("triangular of data", triangle_of_data, (u, x) -> read_two(abs2.(UpperTriangular(x * x')), u)),
    ("Symmetric of data", symmetric_of_data, (u, x) -> read_two(Symmetric(x * x'), u)),
    ("sparse of data", sparse_of_data, (u, x) -> read_two(abs2.(sparse(Diagonal(x))), u)),
    ("active Vector", an_active_vector, (u, x) -> read_two(u .* x, x)),
    ("active view", an_active_view, (u, x) -> read_two(view(u, 2:3), x)),
    ("active reshape", an_active_reshape, (u, x) -> read_two(reshape(view(u, 1:4), 2, 2), x)),
    ("active Adjoint", an_active_adjoint, (u, x) -> read_two(u', x)),
    ("active range", an_active_range, (u, x) -> read_two(u[1] .* (1:4), x)),
    ("active BitVector", an_active_mask, (u, x) -> read_two(u .> 0, x) * u[1]),
    ("active Diagonal", an_active_diagonal, (u, x) -> read_two(2.0 .* Diagonal(u), x)),
    ("product of Diagonals", a_product_of_diagonals, (u, x) -> read_two(Diagonal(u) * Diagonal(x), x)),
    ("active triangular", an_active_triangle, (u, x) -> read_two(abs2.(UpperTriangular(u * x')), x)),
    ("active Symmetric", an_active_symmetric, (u, x) -> read_two(Symmetric(u * u'), x)),
    ("active sparse", an_active_sparse_one, (u, x) -> read_two(abs2.(sparse(Diagonal(u))), x)),
    ("active static vector", an_active_static_vector, (u, x) -> read_two(SVector(1.0, 2.0, 3.0, 4.0) .* u, x)),
    ("Diagonal in cells", diagonals_in_cells, (u, x) -> sum(c -> read_two(c .* Diagonal(u), u), x)))

# What is not right yet, by the row that repairs it. An entry that turns right fails as an
# unexpected pass, so it goes with its repair.
const VIEWS = "0i0wfhz: bound data reach the gradient without their view"
const PRODUCTS = "0segnqe: a product stops with an error where it cannot fill the matrix of the last call"
const KNOWN = Dict{Tuple{String,String},String}([
    [(name, "gradient, $way") => VIEWS for name in ("view", "view of data") for way in ("bound", "reused and bound")];
    [("Symmetric * number", "value, prepared at $from, called at $to") => PRODUCTS for from in "UL" for to in "UL"];
    [("Bidiagonal * number", "value, prepared at $from, called at $to") => PRODUCTS for (from, to) in ("UL", "LU")]])

# Registered Enzyme (0.13.244) does not give the gradients listed here, on Julia 1.12.7 and on 1.10. It stops
# with this error, or its slope of `u[1] .* (1:4)` is 0. Only that at the listed place counts as a broken check.
# Enzyme's repair line `dogfood` with its own native library gives every gradient but those of `REPAIRED` below.
const ENZYME_REPAIRED = isdefined(Enzyme, :dogfood_libenzyme) && Enzyme.dogfood_libenzyme().matches
const WAYS = ("plain", "bound", "reused", "reused and bound")
stops_with(T) = found -> found isa T
no_slope(found) = found isa Tuple && iszero(last(found))
const TYPES, ACTIVITY = Enzyme.Compiler.IllegalTypeAnalysisException, Enzyme.Compiler.EnzymeRuntimeActivityError
const REGISTERED = Dict{Tuple{String,String},Function}([
    [("active range", "gradient, $way") => no_slope for way in WAYS];
    [("Diagonal in cells", "gradient, $way") => stops_with(TYPES) for way in WAYS];
    [(name, "gradient, $way") => stops_with(T) for way in WAYS[3:4] for (name, T) in (
        ("active Diagonal", TYPES), ("active triangular", ACTIVITY),
        ("active static vector", Enzyme.Compiler.EnzymeRuntimeException))];
    [(name, "gradient, called at c = $c") => stops_with(TYPES) for name in ("sum", "sum, then product", "sum, then a dotted call") for c in (0.0, 1.0)];
    [(name, "gradient") => stops_with(ConcurrencyViolationError) for name in ("type", "type, then a product", "side")];
    # Only on Julia 1.10. It stopped at each of these before the types were kept as well.
    VERSION >= v"1.11" ? [] : [
        [("active triangular", "gradient, $way") => stops_with(ACTIVITY) for way in WAYS[1:2]];
        [(name, "gradient, prepared at $from, called at $to") => stops_with(T) for from in "UL" for to in "UL" for (name, T) in (
            ("dotted Bidiagonal", TYPES), ("Symmetric * number", ACTIVITY), ("copy of a Symmetric", ACTIVITY))]]])

# On Julia 1.12 the repair line stops at these places, each with this error. Before the types were kept, the
# slope was wrong for the first two and for `c = 0.0`, and the cells of a plate stopped as well.
# A right gradient at one of them is an unexpected pass, and then its entry goes.
const REPAIRED = Dict{Tuple{String,String},Type}(!(v"1.12" <= VERSION < v"1.13") ? [] : [
    [("active Diagonal", "gradient, $way") => Enzyme.Compiler.EnzymeNoDerivativeError for way in WAYS[3:4]];
    [(name, "gradient, called at c = 0.0") => Enzyme.Compiler.EnzymeNoDerivativeError for name in ("sum", "sum, then a dotted call")];
    [("Diagonal in cells", "gradient, $way") => Enzyme.Compiler.EnzymeNoDerivativeError for way in WAYS];
    [("type, then a product", "gradient") => TYPES]])

# The slope of plain Julia, by central differences. The kernels are polynomials of low degree.
slope(f, u) = [(f(u .+ 1e-5 .* (eachindex(u) .== i)) - f(u .- 1e-5 .* (eachindex(u) .== i))) / 2e-5 for i in eachindex(u)]
function gradient_of(k, u, args)
    ad, g = prepare_ad(k, REV, u, args...; active = :u), zero(u)
    ad_value_and_gradient!(ad, g, u, args...)
    # A second call, as the first fills what the later ones reuse.
    first(ad_value_and_gradient!(ad, g, u, args...)), g
end
# One prepared gradient at `u` for other arguments. An error of the preparation comes at every call.
function prepared(k, u, exemplars...)
    ad, g = try prepare_ad(k, REV, u, exemplars...; active = :u) catch e; e end, zero(u)
    (args...) -> ad isa Exception ? throw(ad) : (first(ad_value_and_gradient!(ad, g, u, args...)), g)
end
right(value, want) = isapprox(value, want; rtol = 1e-7, atol = 1e-9)
right(got::Tuple, want::Tuple) = right(got[1], want[1]) && isapprox(got[2], want[2]; rtol = 1e-6, atol = 1e-7)
function check(name, what, got, want)
    stop = ENZYME_REPAIRED ? get(REPAIRED, (name, what), nothing) : nothing
    if stop !== nothing
        found = try got() catch e; e end
        println("our Enzyme | ", name, " | ", what, " | ", found isa Exception ? nameof(typeof(found)) : found)
        found isa stop && return @test_broken false
        return found isa Exception || !right(found, want) ? (@test false) : @test_broken true
    end
    known = ENZYME_REPAIRED ? nothing : get(REGISTERED, (name, what), nothing)
    if known !== nothing
        found = try got() catch e; e end
        known(found) || return @test right(found isa Exception ? throw(found) : found, want)
        println("registered Enzyme | ", name, " | ", what)
        return @test_broken false
    end
    row = get(KNOWN, (name, what), nothing)
    row === nothing && return @test right(got(), want)
    println("known, ", row, " | ", name, " | ", what)
    @test_broken right(got(), want)
end
function check_ways(name, kernel, data::NamedTuple, f)
    u = [0.4, -0.3, 0.7, 1.1]
    x = only(data)
    want = f(u, x)
    by = slope(v -> f(v, x), u)
    free, bound = prepare(kernel; want = :total), prepare(kernel; want = :total, bound = data)
    ways = ((free, (x,)), (bound, ()), (prepare_nonallocating(free, u, x), (x,)),
            (prepare_nonallocating(bound, u), ()))
    for (way, (k, args)) in zip(WAYS, ways)
        check(name, "value, $way", () -> (k(u, args...); k(u, args...)), want)
        check(name, "gradient, $way", () -> gradient_of(k, u, args), (want, by))
    end
end
@testset "an input: $name" for (name, E) in INPUTS
    check_ways(name, as_input, (; E), (u, E) -> read_two(E, u))
end
@testset "on the way: $name" for (name, kernel, f) in MADE
    check_ways(name, kernel, (; x = copy(x0)), f)
end

# The value of `c` decides about the type, whatever it was in the call that prepared the kernel.
@kernel shifted(u::V, x::V, c::Float64) = begin; E = Diagonal(u) .+ c; total::Float64 = read_two(E, x); end
@kernel shifted_and_scaled(u::V, x::V, c::Float64) = begin
    E = Diagonal(u) .+ c
    F = E * Diagonal(x)
    total::Float64 = read_two(F, x)
end
# `F` has no buffer when the kernel is prepared at `c = 0.0`, and is a plain broadcast at `c = 1.0`.
@kernel shifted_then_dotted(u::V, x::V, c::Float64) = begin
    E = Diagonal(u) .+ c
    F = 2.0 .* E
    total::Float64 = read_two(F, x) + E[1, 1]
end
@testset "a value decides about the type: $name, prepared at c = $(first(order))" for (name, kernel, f) in (
            ("sum", shifted, (u, x, c) -> read_two(Diagonal(u) .+ c, x)),
            ("sum, then product", shifted_and_scaled, (u, x, c) -> read_two((Diagonal(u) .+ c) * Diagonal(x), x)),
            ("sum, then a dotted call", shifted_then_dotted,
             (u, x, c) -> read_two(2.0 .* (Diagonal(u) .+ c), x) + u[1] + c)),
        order in ((1.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    u, x = [0.4, -0.3, 0.7, 1.1], copy(x0)
    k = prepare_nonallocating(prepare(kernel; want = :total), u, x, first(order))
    gradient = prepared(k, u, x, first(order))
    for c in order
        want = f(u, x, c)
        @test right(k(u, x, c), want)
        check(name, "gradient, called at c = $c", () -> gradient(x, c), (want, slope(v -> f(v, x, c), u)))
    end
end

# The cells of a plate share their buffers where the sizes are the same. These differ in the type.
@kernel kinds_by_cell(u::V, x::V) = begin
    rows = plate(x) do t
        E = Diagonal(u) .+ t
        kind(E) .* u
    end
    total::Float64 = sum(sum, rows)
end
@kernel products_by_cell(u::V, x::V) = begin
    rows = plate(x) do t
        E = Diagonal(u) .+ t
        F = 2.0 .* E
        kind(F) .* (F * u)
    end
    total::Float64 = sum(sum, rows)
end
@kernel sides_by_cell(u::V, x::V) = begin
    rows = plate(x) do t
        B = Bidiagonal(u, u[1:2], t > 0.0 ? :U : :L)
        E = abs2.(B)
        (E[1, 2] + 10.0 * E[2, 1]) .* u
    end
    total::Float64 = sum(sum, rows)
end
@testset "a value decides in each cell: $name, prepared at $(first(order))" for (name, kernel, cell) in (
            ("type", kinds_by_cell, (u, t) -> kind(Diagonal(u) .+ t) .* u),
            ("type, then a product", products_by_cell, (u, t) -> (F = 2.0 .* (Diagonal(u) .+ t); kind(F) .* (F * u))),
            ("side", sides_by_cell, (u, t) -> (t > 0.0 ? 1.0 : 10.0) * abs2(u[1]) .* u)),
        order in (([1.0, 0.0, 2.0], [0.0, 1.0, 0.0]), ([0.0, 1.0, 0.0], [1.0, 0.0, 2.0]))
    u = [0.4, -0.3, 0.7]
    f(u, x) = sum(sum(cell(u, t)) for t in x)
    k = prepare_nonallocating(prepare(kernel; want = :total), u, first(order))
    gradient = prepared(k, u, first(order))
    for x in (order..., first(order))
        want = f(u, x)
        @test right(k(u, x), want)
        check(name, "gradient", () -> gradient(x), (want, slope(v -> f(v, x), u)))
    end
end

# A `Bidiagonal` and a `Symmetric` have their side as a value, so the type does not tell it. The
# weights differ, and the side counts for a `Symmetric`, whose entries are the same on both.
both_sides(E, x) = E[1, 2] * x[1] + 10.0 * E[2, 1] * x[2] + E[2, 2] * x[3]
both_sides(E::Symmetric, x) = (E.uplo == 'U' ? 100.0 : 1.0) * (E[1, 2] * x[1] + E[2, 2] * x[3])
band(u, x, side) = Bidiagonal(u, u[1:3] .* x[1:3], Symbol(side))
half(u, x, side) = Symmetric(u * x', Symbol(side))
@kernel dotted_band(u::V, x::V, side::Char) = begin; B = band(u, x, side); E = abs2.(B); total::Float64 = both_sides(E, x); end
@kernel scaled_band(u::V, x::V, side::Char) = begin; B = band(u, x, side); E = B * 2.0; total::Float64 = both_sides(E, x); end
@kernel copied_band(u::V, x::V, side::Char) = begin; B = band(u, x, side); E = copy(B); total::Float64 = both_sides(E, x); end
@kernel scaled_half(u::V, x::V, side::Char) = begin; S = half(u, x, side); E = S * 2.0; total::Float64 = both_sides(E, x); end
@kernel copied_half(u::V, x::V, side::Char) = begin; S = half(u, x, side); E = copy(S); total::Float64 = both_sides(E, x); end
@testset "the side is a value: $name, prepared at $from" for (name, kernel, f) in (
            ("dotted Bidiagonal", dotted_band, (u, x, side) -> both_sides(abs2.(band(u, x, side)), x)),
            ("Bidiagonal * number", scaled_band, (u, x, side) -> both_sides(band(u, x, side) * 2.0, x)),
            ("copy of a Bidiagonal", copied_band, (u, x, side) -> both_sides(copy(band(u, x, side)), x)),
            ("Symmetric * number", scaled_half, (u, x, side) -> both_sides(half(u, x, side) * 2.0, x)),
            ("copy of a Symmetric", copied_half, (u, x, side) -> both_sides(copy(half(u, x, side)), x))),
        from in "UL"
    u, x = [0.4, -0.3, 0.7, 1.1], copy(x0)
    k = prepare_nonallocating(prepare(kernel; want = :total), u, x, from)
    gradient = prepared(k, u, x, from)
    for to in (from, from == 'U' ? 'L' : 'U', from)
        want = f(u, x, to)
        check(name, "value, prepared at $from, called at $to", () -> k(u, x, to), want)
        check(name, "gradient, prepared at $from, called at $to", () -> gradient(x, to), (want, slope(v -> f(v, x, to), u)))
    end
end
end
