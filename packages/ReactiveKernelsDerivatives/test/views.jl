# Loops over a part of an array, `view(q, 3:length(q))`: against Enzyme and against a
# central difference. A plate whose cell has a branch is such a loop too.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module ViewKernels
using ReactiveKernels
const V, M = Vector{Float64}, Matrix{Float64}

@kernel centered(q::V, y::V) = begin
    theta = view(q, 3:length(q))
    lp::Float64 = begin
        s = -q[2]^2 / 2
        for t in theta
            s -= ((t - q[1]) / exp(q[2]))^2 / 2 + q[2]
        end
        for j in eachindex(y)
            s -= (y[j] - theta[j])^2 / 2
        end
        s
    end
end
@kernel zipped(q::V, y::V) = begin
    lp::Float64 = begin
        s = q[1]
        for (t, yj) in zip(view(q, 3:length(q)), y)
            s -= (yj - t)^2 / 2
        end
        s
    end
end
@kernel counted(q::V, y::V) = begin
    theta = view(q, 3:length(q))
    lp::Float64 = begin
        s = 0.0
        for (j, t) in enumerate(theta)
            s += t^2 * j + q[1]
        end
        s
    end
end
@kernel up_to_its_length(q::V, y::V) = begin
    theta = view(q, 3:length(q))
    lp::Float64 = begin
        s = 0.0
        for j in 1:length(theta)
            s += sin(theta[j]) * y[j]
        end
        s
    end
end
# An entry that comes twice gets both slopes.
@kernel entries_twice(q::V, y::V) = begin
    some = view(q, [2, 1, 2])
    lp::Float64 = begin
        s = 0.0
        for t in some
            s += exp(t)
        end
        s + sum(some)
    end
end
@kernel part_of_a_part(q::V, y::V) = begin
    a = view(q, 2:length(q))
    lp::Float64 = begin
        s = 0.0
        for t in view(a, 2:length(a))
            s += t^3
        end
        s
    end
end
@kernel branch_in_cell(q::V, y::V) = begin
    theta = view(q, 3:length(q))
    cells = plate(theta) do t
        if t > 0
            -t^2 / 2
        else
            t
        end
    end
    lp::Float64 = sum(cells)
end
@kernel scale_in_cell(q::V, y::V) = begin
    theta::AbstractVector{Float64} = view(q, 3:length(q))
    mu::Float64 = q[1]
    sigma::Float64 = exp(q[2])
    cells = plate(theta, mu, sigma) do t, m, s
        s > 0 ? -((t - m) / s)^2 / 2 - log(s) : -Inf
    end
    lp::Float64 = sum(cells)
end
@kernel over_a_column(q::M, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in view(q, :, 2)
            s += t^2
        end
        s
    end
end
@kernel over_a_row(q::M, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in view(q, 2, :)
            s += t^2
        end
        s
    end
end
@kernel over_a_block(q::M, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in view(q, 2:3, 1)
            s += t^2 * q[1, 3]
        end
        s
    end
end
@kernel scanned(q::V, y::V) = begin
    x = scan(view(q, 3:length(q)), y; init = q[1]) do level, t, yt
        new = q[2] * level + t * yt
        (new, sin(new) - level)
    end
    lp::Float64 = sum(x .^ 2)
end
@kernel single(q::Vector{Float32}, y::Vector{Float32}) = begin
    lp::Float32 = begin
        s = 0.0f0
        for t in view(q, 2:length(q))
            s += t^2 * q[1]
        end
        s
    end
end

# The effect of a group in every row, `q[group]`, as the models of RKPPL and BRM read it, and beside each the same with `view`.
for (reads, read) in ((:gathered, :(ReactiveKernels._readonly_gather)), (:viewed, :view))
    named(name) = Symbol(name, :_, reads)
    @eval begin
        @kernel $(named(:added))(q::V, group::Vector{Int}, y::V) = begin
            effect = $read(q, group)
            lp::Float64 = sum(effect)
        end
        @kernel $(named(:in_a_plate))(q::V, group::Vector{Int}, y::V) = begin
            effect = $read(q, group)
            cells = plate(effect, y) do e, yi
                -(yi - e)^2 / 2
            end
            lp::Float64 = sum(cells)
        end
        @kernel $(named(:branch_in_a_plate))(q::V, group::Vector{Int}, y::V) = begin
            effect = $read(q, group)
            cells = plate(effect, y) do e, yi
                d::Float64 = if yi > 0
                    -(yi - e)^2 / 2
                else
                    -exp(e)
                end
                d
            end
            lp::Float64 = sum(cells)
        end
        # Standard normal effects, times their scale, in a matrix with one column.
        @kernel $(named(:scaled))(q::V, group::Vector{Int}, y::V) = begin
            scale = exp.(view(q, 2:2))
            z = reshape(view(q, 3:5), 3, 1)
            effects = z .* scale[1]
            column = view(effects, :, 1)
            effect = $read(column, group)
            mu = plate(q[1], effect) do a, e
                a + e
            end
            cells = plate(y, mu) do yi, m
                d::Float64 = if yi > 0
                    -(yi - m)^2 / 2
                else
                    -exp(m)
                end
                d
            end
            lp::Float64 = sum(cells) - sum(abs2, z) / 2
        end
        @kernel $(named(:of_a_part))(q::V, group::Vector{Int}, y::V) = begin
            effects = view(q, 3:5)
            effect = $read(effects, group)
            lp::Float64 = sum(effect .* y) + sum($read(effects, 2:3)) * q[1]
        end
        # Without a list of places in `q` made at every call, as `view(view(q, 3:5), group)` makes one.
        @kernel $(named(:part_in_a_plate))(q::V, group::Vector{Int}, y::V) = begin
            effects = view(q, 3:5)
            effect = $read(effects, group)
            cells = plate(effect, y) do e, yi
                d::Float64 = if yi > 0
                    -(yi - e)^2 / 2
                else
                    -exp(e)
                end
                d
            end
            lp::Float64 = sum(cells) - sum(abs2, effects) / 2
        end
        @kernel $(named(:of_data))(q::V, group::Vector{Int}, y::V) = begin
            known = $read([0.3, -0.7, 1.1], group)
            lp::Float64 = sum(known .* y .* q[1]) + q[2]
        end
        @kernel $(named(:inside_a_cell))(q::V, group::Vector{Int}, y::V) = begin
            cells = plate(y, Ref(q), Ref(group)) do yi, all, rows
                yi * sum($read(all, rows))
            end
            lp::Float64 = sum(cells)
        end
    end
end
# A column, a row and a block of a part of `q` that is seen as a matrix.
@kernel of_a_reshaped_part(q::V, group::Vector{Int}, y::V) = begin
    z = reshape(view(q, 2:5), 2, 2)
    lp::Float64 = sum(sin, view(z, :, 1)) + 2.0 * sum(abs2, view(z, 2, :)) + sum(z[:, 2]) * q[1] + sum(exp, view(z, 1:2, [2, 2]))
end
@kernel column_of_a_part(q::V, group::Vector{Int}, y::V) = begin
    effect = ReactiveKernels._readonly_gather(view(reshape(view(q, 3:5), 3, 1), :, 1), group)
    lp::Float64 = sum(effect .* y)
end
@kernel column_of_a_part_in_a_plate(q::V, group::Vector{Int}, y::V) = begin
    column = view(reshape(view(q, 2:5), 2, 2), :, 1)
    cells = plate(column) do e
        d::Float64 = if e > 0
            -e^2 / 2
        else
            -exp(e)
        end
        d
    end
    lp::Float64 = sum(cells) * q[1]
end
# The rows of `z` keep the numbers 2 and 3.
@kernel of_numbered_rows(q::V) = begin
    z = view(reshape(view(q, 1:6), 3, 2), Base.IdentityUnitRange(2:3), :)
    lp::Float64 = sum(view(z, 3, :))
end
@kernel at_one_place(q::V) = begin
    lp::Float64 = ReactiveKernels._readonly_gather(q, 2)^2 * q[1]
end
@kernel gathered_by_mask(q::V, those::Vector{Bool}) = begin
    lp::Float64 = sum(ReactiveKernels._readonly_gather(q, those))
end
@kernel gathered_by_small_numbers(q::V, group::Vector{Int32}) = begin
    lp::Float64 = sum(abs2, ReactiveKernels._readonly_gather(q, group))
end

# Sizes that follow from the values of `q`.
@kernel by_mask(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in view(q, q .> 0)
            s += t^2
        end
        s
    end
end
@kernel by_mask_copied(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in q[q .> 0]
            s += t^2
        end
        s
    end
end
@kernel up_to_an_entry(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in view(q, 1:round(Int, q[1]))
            s += t^2
        end
        s
    end
end
@kernel all_of_it(q::V) = begin
    w = zeros(round(Int, q[1]))
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(w[:])
            s += q[2] * i
        end
        s
    end
end
end
const VW = ViewKernels

const VIEWS = [
    ((kernel, active, n -> ([0.4; -0.2; [0.3 - 0.2j for j in 1:n]], [sin(0.7j) for j in 1:n])) for (kernel, active) in (
        (VW.centered, :q), (VW.centered, :y), (VW.zipped, :q), (VW.zipped, :y), (VW.counted, :q), (VW.up_to_its_length, :q),
        (VW.up_to_its_length, :y), (VW.entries_twice, :q), (VW.part_of_a_part, :q), (VW.branch_in_cell, :q),
        (VW.scale_in_cell, :q), (VW.scanned, :q), (VW.scanned, :y)))...,
    ((kernel, :q, n -> ([0.2i - 0.3j for i in 1:max(n, 3), j in 1:3], Float64[])) for kernel in
        (VW.over_a_column, VW.over_a_row, VW.over_a_block))...,
    ((kernel, :q, n -> ([0.4, -0.2, 0.3, -0.6, 0.8], [mod(2j, 3) + 1 for j in 1:n], [sin(0.7j) + 0.1 for j in 1:n])) for kernel in
        (VW.added_gathered, VW.in_a_plate_gathered, VW.branch_in_a_plate_gathered, VW.scaled_gathered, VW.of_a_part_gathered, VW.part_in_a_plate_gathered,
        VW.of_data_gathered, VW.inside_a_cell_gathered, VW.of_a_reshaped_part, VW.column_of_a_part, VW.column_of_a_part_in_a_plate))...,
]
views_moved(x, i, h) = (x = copy(x); x[i] += h; x)
views_central(f, args, k; h = 1e-5) = map(LinearIndices(args[k])) do i
    at(h) = f((j == k ? views_moved(a, i, h) : a for (j, a) in enumerate(args))...)
    (at(h) - at(-h)) / 2h
end
views_near(a, b, tolerance) = all(abs.(a .- b) .<= tolerance .* (1 .+ abs.(b)))
views_bytes(f, args) = kept_bytes(f, args...)

@testset "views: kernel $k, in $active" for (k, (kernel, active, inputs)) in enumerate(VIEWS)
    g = gradient_kernel(kernel; active, want = :lp)
    ours, density = prepare(g), prepare(extract(kernel; want = :lp))
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)
    at = findfirst(==(active), kernel.have_names)
    for n in (0, 1, 2, 9)
        args = inputs(n)
        value, slope = ours(args...)
        theirs = ask_enzyme(enzyme, args...)
        @test views_near(value, density(args...), 1e-13)
        theirs === nothing || @test views_near(value, first(theirs), 1e-13)
        true_ones = views_central(density, args, at)
        @test views_near(slope, true_ones, 1e-6)
        theirs === nothing || like_enzyme((slope,), (last(theirs),), (true_ones,); known = 1e-6)
        @test typeof(slope) == typeof(args[at])
        reused = prepare_nonallocating(g, args...)
        again, slopes = reused(args...)
        @test views_near(again, value, 1e-13) && views_near(slopes, slope, 1e-12)
        @test views_bytes(reused, args) == 0
    end
end

@testset "views: a gather gives what `view` gives, $name" for name in (:added, :in_a_plate, :branch_in_a_plate, :scaled, :of_a_part, :part_in_a_plate, :of_data, :inside_a_cell)
    gathered, viewed = (prepare(gradient_kernel(getfield(VW, Symbol(name, :_, reads)); active = :q, want = :lp)) for reads in (:gathered, :viewed))
    q, y = [0.4, -0.2, 0.3, -0.6, 0.8], [0.5, -0.3, 1.2, 0.7]
    for group in ([2, 1, 3, 2], [1, 1, 1, 1])
        @test gathered(q, group, y) == viewed(q, group, y)
        # The models bind the group and the data.
        value, slope = prepare(gradient_kernel(getfield(VW, Symbol(name, :_gathered)); active = :q, want = :lp); bound = (; group, y))(q)
        @test views_near(value, first(viewed(q, group, y)), 1e-13) && views_near(slope, last(viewed(q, group, y)), 1e-12)
    end
    name === :of_data || @test_throws BoundsError gathered(q, [2, 1, 6, 2], y)
end
@testset "views: other places of a gather" begin
    of(kernel) = prepare(gradient_kernel(kernel; active = :q, want = :lp))
    @test of(VW.at_one_place)([2.0, 3.0, 5.0]) == (18.0, [9.0, 12.0, 0.0])
    @test of(VW.gathered_by_small_numbers)([2.0, 3.0, 5.0], Int32[3, 1, 3]) == (54.0, [4.0, 0.0, 20.0])
    @test_throws GradientError gradient_kernel(VW.gathered_by_mask; active = :q, want = :lp)
    @test_throws "a read of" gradient_kernel(VW.of_numbered_rows; active = :q, want = :lp)
end

@testset "views: 32 bits, a `NaN`, and too few entries" begin
    value, slope = prepare(gradient_kernel(VW.single; active = :q, want = :lp))(Float32[0.5, 2, -1], Float32[])
    @test (value, slope) isa Tuple{Float32,Vector{Float32}}
    @test value == 2.5f0 && slope == Float32[5, 2, -1]
    f = prepare(gradient_kernel(VW.counted; active = :q, want = :lp))
    value, slope = f([0.3, 0.1, NaN, 2.0], Float64[])
    @test isnan(value) && isnan(slope[3]) && slope[[1, 2, 4]] == [2, 0, 8]
    # In Julia `3:1` is empty, and so is that part of a shorter array.
    @test f([0.3], Float64[]) == (0.0, [0.0])
    @test_throws BoundsError prepare(gradient_kernel(VW.up_to_its_length; active = :q, want = :lp))([0.3, 0.1, 2.0], Float64[])
end

@testset "views: parts of a matrix without entries" begin
    of(kernel) = prepare(gradient_kernel(kernel; active = :q, want = :lp))
    for (kernel, q) in ((VW.over_a_column, zeros(0, 3)), (VW.over_a_row, zeros(3, 0)))
        value, slope = of(kernel)(q, Float64[])
        @test value === 0.0 && slope isa Matrix{Float64} && size(slope) == size(q)
        reused = prepare_nonallocating(gradient_kernel(kernel; active = :q, want = :lp), q, Float64[])
        @test last(reused(q, Float64[])) == slope && views_bytes(reused, (q, Float64[])) == 0
    end
    # Slopes only in the part that the loop reads.
    @test last(of(VW.over_a_column)([1.0 2 3; 4 5 6], Float64[])) == [0 4 0; 0 10 0]
    @test last(of(VW.over_a_row)([1.0 2 3; 4 5 6], Float64[])) == [0 0 0; 8 10 12]
    @test last(of(VW.over_a_block)([1.0 0 2; 3 0 0; 4 0 0], Float64[])) == [0 0 25; 12 0 0; 16 0 0]
    @test_throws BoundsError of(VW.over_a_row)(zeros(0, 3), Float64[])
end

@testset "views: a number of steps that depends on `q` is refused" for kernel in
        (VW.by_mask, VW.by_mask_copied, VW.up_to_an_entry, VW.all_of_it)
    message = try
        gradient_kernel(kernel; active = :q, want = :lp)
        "nothing"
    catch e
        e isa GradientError ? sprint(showerror, e) : rethrow()
    end
    @test occursin("number of passes depends", message)
end

@testset "views: JavaScript, $name" for name in (:centered, :branch_in_cell, :scale_in_cell)
    if ReactiveKernelsJS.default_node() !== nothing
        g = gradient_kernel(getfield(VW, name); active = :q, want = :lp)
        args = ([0.4, -0.2, 0.3, -0.5], [0.6, 0.9])
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        here = prepare(g)(args...)
        @test first(there) ≈ first(here) && last(there) ≈ last(here)
    end
end
