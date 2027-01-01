module FlatPPLRecordTests

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
import LinearAlgebra
import LogExpFunctions
import SpecialFunctions
using ReactiveKernels: @kernel, @traceable, plate, scan, prepare, TraceableSource

include("flatppl_target.jl")

struct Table
    x::Vector{Float64}
    index::Vector{Int}
    m::Int
    w::Vector{Float64}
    A::Matrix{Float64}
    inner::NamedTuple{(:w,),Tuple{Vector{Float64}}}
    labels::Dict{Symbol,Int}
end
const table = Table([0.5, 1.5, 2.5, 3.5], [3, 1, 3], 2, [1.0, -2.0], [1.0 2.0; 3.0 4.0], (; w=[1.0, 2.0]), Dict(:a => 1))
const larger = Table(collect(0.5:8.5), [2, 9, 4, 4], 3, [1.0, -2.0, 0.5], [1.0 2 3; 4 5 6; 7 8 9], (; w=[3.0]), Dict{Symbol,Int}())
record(t; fields=(:x, :index, :m, :w, :A, :inner)) = NamedTuple{fields}(map(f -> getfield(t, f), fields))

struct Neighbours
    lists::Dict{Int,Vector{Int}}
    weight::Float64
end
struct Support
    geometry::Neighbours
    name::String
end
struct Fit
    tables::NamedTuple{(:distances, :cross, :z, :pattern, :parents, :m),
        Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64},Vector{Int},Vector{Vector{Int}},Int}}
end
struct RowScaled <: AbstractMatrix{Float64}
    scale::Float64
    values::Matrix{Float64}
end

emit(k, d; want=:y, kw...) = RK.flatppl_source(k, d; have=keys(d), want, kw...)
native(k, d; want=:y) = Base.invokelatest(prepare(k; have=keys(d), want), d...)
# The data of an input as its caller writes them. A tuple or a vector of
# structs is a record of the fields v1, v2 and so on.
data(x) = exported(ReactiveKernelsFlatPPL.translate_input(x))
exported(x) = x
exported(x::NamedTuple) = map(data, x)
exported(x::Tuple) = NamedTuple(Symbol("v$j") => data(y) for (j, y) in enumerate(x))
exported(x::Vector) = eltype(x) <: Union{Real,AbstractArray} ? x : exported(Tuple(x))
exported(x::Vector{Vector{Int}}) = RK.flatppl_segments(x)
exported(x::Union{Table,Support,Fit,RowScaled}) =
    NamedTuple(f => data(getfield(x, f)) for f in fieldnames(typeof(x)) if f !== :labels && f !== :name)
function check(k, d; kw...)
    src = emit(k, d; kw...)
    @test evaluate(src, map(data, d)) ≈ native(k, d)
    src
end

@kernel weighted(table, b) = begin
    x = table.x
    y = sum(plate(table.index) do i
        b * x[i]
    end)
end
@kernel by_field(table, b) = begin
    y = sum(plate(table.index) do i
        b * table.x[i]
    end)
end
@kernel nested(table, b) = y = b * sum(table.inner.w) + b * table.A[2, 1] + sum(table.A * table.w)
@kernel reshaped(table, b) = y = sum(reshape(b .* table.x, table.m, table.m) * table.w) * 1.5
@kernel no_size(table, b) = y = b * sum(table.x) * 1.5

@testset "A named tuple and a struct are records of their fields" begin
    for t in (table, record(table)), k in (weighted, by_field, nested, reshaped)
        src = check(k, (table=t, b=2.0))
        @test src.inputs == [:table, :b]
    end
    @test native(weighted, (table=table, b=2.0)) == 11.0
    @test emit(by_field, (table=table, b=2.0)).text == "kernel(port1, port2) = sum((port2 .* port1.x[port1.index]))"
    # One text serves data of every size.
    for k in (weighted, reshaped)
        @test emit(k, (table=larger, b=2.0)).text == check(k, (table=table, b=2.0)).text
        check(k, (table=larger, b=-0.5))
    end
    # An integer in the record can be a size, so the text holds the constants.
    @test isempty(emit(reshaped, (table=table, b=2.0)).constants)
    @test length(check(no_size, (table=record(table; fields=(:x,)), b=2.0)).constants) == 1
end

# The type of the original value selects the method.
total(t::Table, b) = b * sum(t.x) + t.m
total(t::NamedTuple, b) = b * sum(t.w)
at(t::Table, i, b) = b > 0 ? t.x[t.index[i]] : -b
logs(t, i, b) = t.x[i] > b ? log(t.x[i] - b) : length(t.w) * b
scaled(t::Table, v) = v * t.x[t.index[1]]
@kernel whole(table, b) = y = total(table, b)
@kernel declared(table::Table, b::Float64) = y = b * table.x[2]
@kernel in_arm(table, i, b) = begin
    y = sum(plate(i) do j
        at(table, j, b)
    end)
end
first_two(t, b) = (; low=t.x[1] * b, rest=(; high=t.x[2] - b))
part(t) = t.inner
through(t, b) = first_two(t, b).rest.high * first_two(t, b).low
in_branch(t, b) = b > 0 ? log(b) * sum(part(t).w) : -b
@kernel computed(table, b) = y = through(table, b)
@kernel computed_arm(table, b) = y = in_branch(table, b)
@kernel guarded(table, b) = begin
    y = sum(plate(eachindex(table.x)) do j
        logs(table, j, b)
    end)
end
@kernel branched(table, b) = y = b > 0.0 ? log(b * table.x[table.index[2]]) : table.inner.w[1]
@kernel dotted(table, xs, b) = y = sum(scaled.(Ref(table), b .* xs))

@testset "Helpers, arms and broadcasts take a whole record" begin
    check(whole, (table=table, b=2.0))
    check(whole, (table=record(table), b=2.0))
    check(declared, (table=table, b=2.0))
    @test_throws MethodError emit(declared, (table=record(table), b=2.0))
    for b in (2.0, -2.0)
        check(in_arm, (; table, i=[1, 3, 2], b))
        check(guarded, (; table, b))
        check(computed, (; table, b))
        # The logarithm of the arm that is not selected stays protected.
        check(computed_arm, (; table, b))
        check(branched, (; table, b))
        check(dotted, (; table, xs=[1.0, 2.0], b))
    end
end

@kernel cells(table, xs, b) = begin
    parts = plate(xs) do x
        R = reshape(x .* table.x, table.m, table.m)
        b * sum(R * table.w)
    end
    y = sum(parts)
end
@kernel steps(table, xs, b) = begin
    path = scan(xs, Ref(table), Ref(b); init=0.0) do c, x, t, b
        s = c * t.w[1] + x * t.x[2] * b
        (s, s)
    end
    y = sum(path)
end
@kernel cell_steps(table, xs, b) = begin
    parts = plate(xs) do x
        path = scan(eachindex(table.x), Ref(table), Ref(x); init=0.0) do c, i, t, x
            s = 0.5 * c + x * t.x[i]
            (s, s)
        end
        b * sum(path)
    end
    y = sum(parts)
end
@kernel history(table, xs, past, b) = begin
    path = scan(xs, eachindex(xs), Ref(table); init=0.0, history=past) do c, x, t, r, earlier
        s = c + x * r.x[2] + earlier[length(past) + t - 1]
        (s, s)
    end
    y = b * sum(path)
end
@kernel summed(table, b) = y = sum(b * table.x[i] * table.inner.w[1] for i in 1:length(table.x); init=0.0)

@kernel weighted_history(table, xs, past, b) = begin
    H, G = length(past), length(table.inner.w)
    path = scan(xs, eachindex(xs), Ref(table); init=0.0, history=past) do c, x, t, r, earlier
        s = x + b * sum(r.inner.w[s] * earlier[H + t - s] for s in 1:min(G, H + t - 1); init=0.0)
        (c + s, s)
    end
    y = sum(path)
end
@kernel repeated(table, b) = begin
    a = sum(b .* table.x)
    c = a * a + a
    d = c * c + c
    e = d * d + d
    f = e * e + e
    y = f * f + f * table.w[2]
end

@testset "A generated function takes the fields that it reads" begin
    src = check(cells, (; table, xs=[1.0, -2.0, 3.0], b=2.0))
    @test occursin("[port1.x], [port1.w]", src.text)
    @test !occursin("port1.inner", src.text) && !occursin("port1.A", src.text)
    src = check(steps, (; table, xs=[1.0, 2.0, 0.5], b=2.0))
    @test occursin("= port1.w", src.text) && !occursin("port1.index", src.text)
    check(cell_steps, (; table, xs=[1.0, 2.0, 0.5], b=2.0))
    check(history, (; table, xs=[1.0, 2.0, 0.5], past=[0.3], b=2.0))
    check(summed, (; table, b=2.0))
    check(weighted_history, (; table, xs=[1.0, 2.0, 0.5], past=[0.3, 0.2], b=0.5))
    @test occursin("kernel_shared", check(repeated, (; table, b=0.01)).text)
    # As many cells as entries still means one record for all cells.
    check(cells, (; table, xs=[1.0, 2.0, 3.0, 4.0], b=2.0))
end

# One factorization per cell, whose size is a field, and index vectors per cell.
@kernel local_fits(t, b) = begin
    m = t.m
    systems = exp.(t.distances ./ (-b))
    crosses = exp.(t.cross ./ (-b))
    parts = plate(axes(t.distances, 1)) do p
        (R, factored) = RK.rk_try_cholesky_lower(reshape(systems[p, :], m, m))
        (half, solved) = RK.rk_try_triangular_solve(R, crosses[p, :])
        vcat(half, solved ? 1.0 - sum(abs2.(half)) : -1.0)
    end
    terms = plate(t.z, t.pattern, t.parents) do own, p, parents
        part = parts[p]
        scale = part[m + 1]
        r = own - sum(part[1:m] .* t.z[parents])
        r^2 / (scale > 0.0 ? scale : 1.0)
    end
    y = sum(terms)
end
const local_fits_kernel = prepare(local_fits; want=:y)
fits_density(t, b) = error("an exported program runs the graph instead")
@kernel held_fits(fits, b) = y = fits_density(fits[1].tables, b)

# A package's fitted lists, and the plain arrays that its programs read.
ReactiveKernelsFlatPPL.translate_input(g::Neighbours) =
    (; own=sort!(collect(keys(g.lists))), first=[first(g.lists[k]) for k in sort!(collect(keys(g.lists)))], g.weight)
function density(g::Neighbours, x, b)
    s = 0.0
    for (own, list) in g.lists
        s -= g.weight * (x[own] - b * x[first(list)])^2
    end
    s
end
@kernel density_graph(g, x, b) = begin
    y = -sum(plate(g.own, g.first) do i, j
        g.weight * (x[i] - b * x[j])^2
    end)
end
const density_kernel = prepare(density_graph; want=:y)
RK.register_source_provider!() do f, types
    f === fits_density && return TraceableSource((:t, :b), :(local_fits_kernel(t, b)), @__MODULE__)
    f === density || return nothing
    TraceableSource((:g, :x, :b), :(density_kernel(g, x, b)), @__MODULE__)
end
@kernel fitted(footprint, x, b) = y = density(footprint[1].geometry, x, b) + b * footprint[1].geometry.weight
@kernel lists_only(g, b) = y = b * g.lists
struct Celsius
    value::Float64
end
ReactiveKernelsFlatPPL.translate_input(t::Celsius) = t.value
warm(t::Celsius, b) = b * 2.0
warm(t::Float64, b) = b * 3.0
@kernel converted(t, b) = y = warm(t, b)
@kernel added(t, b) = y = t + b
Base.:+(t::Celsius, b::Float64) = t.value + 2b
struct Rows <: AbstractVector{Float64}
    parts::Vector{Vector{Float64}}
end
Base.size(r::Rows) = (sum(length, r.parts),)
Base.getindex(r::Rows, i::Int) = reduce(vcat, r.parts)[i]
ReactiveKernelsFlatPPL.translate_input(r::Rows) = reduce(vcat, r.parts)
weigh(r::Rows, b) = b * sum(r) + r[2]
weigh(r::Vector{Float64}, b) = 0.0
@kernel joined(r, b) = y = weigh(r, b) + sum(b .* r)

@kernel converted_step(t, xs, b) = begin
    path = scan(xs, Ref(t); init=0.0) do c, x, t
        s = 0.5 * c + warm(t, x)
        (s, s)
    end
    y = b * sum(path)
end
@kernel converted_cell(t, xs, b) = begin
    y = sum(plate(xs, Ref(t)) do x, t
        b * warm(t, x)
    end)
end
struct Shifted <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(s::Shifted) = size(s.values)
Base.getindex(s::Shifted, i::Int) = s.values[i] + 1
ReactiveKernelsFlatPPL.translate_input(s::Shifted) = [s.values; 0.0]

@testset "A package gives the form that a program reads" begin
    footprint = [Support(Neighbours(Dict(1 => [2, 3], 3 => [1], 4 => [3]), 0.7), "a")]
    d = (; footprint, x=[1.0, 2.0, 4.0, -1.0], b=0.5)
    src = check(fitted, d)
    @test occursin("port1.v1.geometry.own", src.text)
    t = (; distances=[0.0 1.0 1.0 0.0; 0.0 2.0 2.0 0.0], cross=[1.0 2.0; 0.5 1.5], z=[0.5, 1.5, -0.5],
        pattern=[1, 2, 1], parents=[[2, 3], [1, 3], [1, 2]], m=2)
    check(local_fits, (; t, b=2.0))
    held = (; fits=[Fit(t)], b=2.0)
    @test evaluate(emit(held_fits, held), map(data, held)) ≈ native(local_fits, (; t, b=2.0))
    # Only the exported fields exist in the target.
    @test_throws "no field lists in the FlatPPL form" emit(lists_only, (g=only(footprint).geometry, b=1.0))
    # The type of the original selects the method of a converted number or array.
    check(converted, (t=Celsius(3.0), b=2.0))
    check(joined, (r=Rows([[1.0, 2.0], [4.0]]), b=0.5))
    check(converted_step, (t=Celsius(3.0), xs=[1.0, 2.0], b=0.5))
    check(converted_cell, (t=Celsius(3.0), xs=[1.0, 2.0], b=0.5))
    @test_throws "with other entries" emit(joined, (r=Shifted([1.0, 2.0]), b=0.5))
    # Its own addition is not that of the converted number.
    @test native(added, (t=Celsius(3.0), b=2.0)) == 7.0
    @test_throws "field value of a" emit(added, (t=Celsius(3.0), b=2.0))
end

Base.size(A::RowScaled) = size(A.values)
Base.getindex(A::RowScaled, i::Int, j::Int) = A.scale * A.values[i, j]
Base.:*(A::RowScaled, b::Vector{Float64}) = A.values * (A.scale .* b)
@kernel product(A, v, b) = y = b * sum(A * v) + A[2, 1]
@kernel entries(A, b) = y = b * sum(A)

@kernel first_entry(p, b) = y = b * p[1][2] + p[2]
@kernel at_index(rows, i, b) = begin
    y = sum(plate(i) do j
        b * rows[j].x[1]
    end)
end
@kernel each_row(rows, b) = begin
    y = sum(plate(rows) do r
        b * r.x[1]
    end)
end
@kernel count_rows(rows, b) = y = b * rows[2].x[1] * length(rows) + last(rows).w[1] + first(rows).w[2]
@kernel labelled(table, b) = y = b * table.labels
@kernel greek(t, b) = y = b * t.λ
@kernel missing_field(t, b) = y = b * t.nothing_here
struct Renamed
    a::Float64
end
Base.getproperty(r::Renamed, name::Symbol) = 2 * getfield(r, :a)
@kernel property(t, b) = y = b * t.a
mutable struct Changing
    a::Float64
end
positive(v) = v > 0 ? v : throw(DomainError(v))
@kernel checked(table, b) = begin
    y = b * sum(plate(table.x) do v
        positive(v)
    end)
end

@testset "Methods, tuples, vectors of structs and what has no FlatPPL form" begin
    A = RowScaled(2.0, [1.0 2.0; 3.0 4.0])
    check(product, (; A, v=[1.0, -2.0], b=2.0))
    @test_throws "sum of a" emit(entries, (; A, b=2.0))

    check(first_entry, (p=([1.0, 2.0], 3.0), b=2.0))
    rows = [table, larger]
    check(count_rows, (; rows, b=2.0))
    @test_throws "tuple index must be a literal" emit(at_index, (; rows, i=[1, 2], b=2.0))
    @test_throws "a plate over structs" emit(each_row, (; rows, b=2.0))

    # A field is refused where the kernel reads it, by name.
    @test_throws "field labels of a" emit(labelled, (; table, b=2.0))
    @test_throws "field x of a" emit(whole, (table=Table(Float64[], [1], 1, [1.0], ones(1, 1), (; w=[1.0]), Dict()), b=2.0))
    @test_throws "cannot spell this name" emit(greek, (t=(; λ=1.0, x=2.0), b=2.0))
    @test_throws "no field nothing_here" emit(missing_field, (; t=(; a=1.0), b=2.0))
    # A property that the type computes is not the stored field.
    @test native(property, (t=Renamed(3.0), b=1.0)) == 6.0
    @test_throws "defines getproperty" emit(property, (t=Renamed(3.0), b=1.0))
    @test_throws "unsupported" emit(property, (t=Changing(3.0), b=1.0))

    # `fixed` states that the real numbers of a record are data too.
    @test_throws "FlatPPL has no exceptions" emit(checked, (; table, b=2.0))
    check(checked, (; table, b=2.0); fixed=(:table,))
end

# A branch that preparation rewrote for a bound count still has its source, with the local that the
# kernel read when it was defined. Here a constant of this module has that name too.
const offset = (; a = [100.0, 200.0], least = 50)
# An arm that calls this kernel with a value from preparation has the check of its arguments in its source.
@kernel counted_part(s::Float64, k::Int) = begin
    t = 2.0 * s
    z::Float64 = t > 0 ? t - log(k + 1.0) : t
end
@kernel in_called(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? counted_part(x, n + 1) : -x end
function capturing_counts()
    offset = (; a = [0.5, 1.5], least = 0)
    @kernel in_arm(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? x * offset.a[1] - log(n + 1.0) : -x end
    @kernel in_condition(x::Float64, n::Int) = begin y::Float64 = n >= offset.least ? x - log(n + 1.0) : -x end
    @kernel in_nested(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? (x > offset.a[1] ? x * offset.a[2] - log(n + 1.0) : x) : -x end
    (; in_arm, in_condition, in_nested)
end
@testset "a bound count, a captured local or a called kernel: $name" for (name, kernel) in pairs((; capturing_counts()..., in_called))
    for n in (3, -1)
        bound = prepare(kernel; want=:y, bound=(; n))
        @test evaluate(RK.flatppl_source(bound.plan, (; x=1.3)), (; x=1.3)) ≈ bound(1.3) rtol=1e-14
    end
end

end
