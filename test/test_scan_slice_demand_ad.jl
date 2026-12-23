module ScanSliceDemandADTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# Demanded-step scans (`test_scan_slice_demand.jl`) under ordinary reverse AD.
# The references spell the slice `getindex(trajectory, lo:hi)` and keep the
# materialized trajectory.
@kernel free_objective(q::Vector{Float64}, xs::Vector{Float64}, lo::Int, hi::Int) = begin
    gain::Float64 = q[1]
    trajectory::Vector{Float64} = scan(xs, Ref(gain); init = q[2],
                                       include_init = true) do carry, x, gain
        next = gain * x + sin(gain * x)
        (next, next)
    end
    window = trajectory[lo:hi]
    objective::Float64 = sum(abs2, window)
    return objective
end
@kernel free_reference(q::Vector{Float64}, xs::Vector{Float64}, lo::Int, hi::Int) = begin
    gain::Float64 = q[1]
    trajectory::Vector{Float64} = scan(xs, Ref(gain); init = q[2],
                                       include_init = true) do carry, x, gain
        next = gain * x + sin(gain * x)
        (next, next)
    end
    window = getindex(trajectory, lo:hi)
    objective::Float64 = sum(abs2, window)
    return objective
end
@kernel prefix_objective(q::Vector{Float64}, xs::Vector{Float64}, lo::Int, hi::Int) = begin
    gain::Float64 = q[1]
    trajectory::Vector{Float64} = scan(xs, Ref(gain); init = q[2],
                                       include_init = true) do carry, x, gain
        next = carry + gain * x
        (next, next)
    end
    window = trajectory[lo:hi]
    objective::Float64 = sum(abs2, window)
    return objective
end
@kernel prefix_reference(q::Vector{Float64}, xs::Vector{Float64}, lo::Int, hi::Int) = begin
    gain::Float64 = q[1]
    trajectory::Vector{Float64} = scan(xs, Ref(gain); init = q[2],
                                       include_init = true) do carry, x, gain
        next = carry + gain * x
        (next, next)
    end
    window = getindex(trajectory, lo:hi)
    objective::Float64 = sum(abs2, window)
    return objective
end
@kernel cell_objective(q::Vector{Float64}, xs::Vector{Float64},
                       starts::Vector{Int}, stops::Vector{Int}) = begin
    totals = plate(q, starts, stops) do s, lo, hi
        trajectory = scan(xs; init = s, include_init = true) do carry, x
            next = s * x + carry * 0.0 + s
            (next, next)
        end
        window = trajectory[lo:hi]
        sum(abs2, window)
    end
    objective::Float64 = sum(totals)
    return objective
end
@kernel cell_reference(q::Vector{Float64}, xs::Vector{Float64},
                       starts::Vector{Int}, stops::Vector{Int}) = begin
    totals = plate(q, starts, stops) do s, lo, hi
        trajectory = scan(xs; init = s, include_init = true) do carry, x
            next = s * x + carry * 0.0 + s
            (next, next)
        end
        window = getindex(trajectory, lo:hi)
        sum(abs2, window)
    end
    objective::Float64 = sum(totals)
    return objective
end

# Element readers (`last(trajectory)`, `trajectory[k]`) keep one output.
@kernel last_objective(q::Vector{Float64}, xs::Vector{Float64}) = begin
    gain::Float64 = q[1]
    trajectory = scan(xs, Ref(gain); init = q[2]) do carry, x, gain
        next = carry / (gain + x^2) + sin(gain * x)
        (next, next)
    end
    value::Float64 = last(trajectory)
    return value
end
@kernel last_reference(q::Vector{Float64}, xs::Vector{Float64}) = begin
    gain::Float64 = q[1]
    trajectory = scan(xs, Ref(gain); init = q[2]) do carry, x, gain
        next = carry / (gain + x^2) + sin(gain * x)
        (next, next)
    end
    value::Float64 = getindex(trajectory, lastindex(trajectory))
    return value
end
@kernel element_objective(q::Vector{Float64}, xs::Vector{Float64}, k::Int) = begin
    gain::Float64 = q[1]
    trajectory = scan(xs, Ref(gain); init = q[2], include_init = true) do carry, x, gain
        next = gain * carry + x
        (next, next)
    end
    value::Float64 = trajectory[k]
    return value^2
end
@kernel element_reference(q::Vector{Float64}, xs::Vector{Float64}, k::Int) = begin
    gain::Float64 = q[1]
    trajectory = scan(xs, Ref(gain); init = q[2], include_init = true) do carry, x, gain
        next = gain * carry + x
        (next, next)
    end
    value::Float64 = getindex(trajectory, k)
    return value^2
end

# A step that calls a child kernel declares its typed locals.
@kernel decay(rate, value) = begin
    kept::Float64 = value * exp(-rate)
    state()::Float64 = kept
end
@kernel typed_step_objective(q::Vector{Float64}, xs::Vector{Float64}) = begin
    gain::Float64 = q[1]
    trajectory = scan(xs, Ref(gain); init = q[2]) do carry, x, gain
        next = decay(gain * x^2, carry).state() + sin(gain * x)
        (next, next)
    end
    value::Float64 = trajectory[end]
    return value
end
@kernel typed_step_reference(q::Vector{Float64}, xs::Vector{Float64}) = begin
    gain::Float64 = q[1]
    trajectory = scan(xs, Ref(gain); init = q[2]) do carry, x, gain
        next = decay(gain * x^2, carry).state() + sin(gain * x)
        (next, next)
    end
    value::Float64 = getindex(trajectory, lastindex(trajectory))
    return value
end

# The plate of the step below is inlined for AD in every copy of the step.
@kernel typed_cell_objective(q::Vector{Float64}, xs::Vector{Float64}) = begin
    trajectory = scan(xs; init = 0.0) do carry, x
        cells = plate(q, x, carry) do w, x, c
            cell::Float64 = sin(w * x) + 0.5c
            cell
        end
        next = sum(cells)
        (next, next)
    end
    value::Float64 = trajectory[end]
    return value
end
@kernel typed_cell_reference(q::Vector{Float64}, xs::Vector{Float64}) = begin
    trajectory = scan(xs; init = 0.0) do carry, x
        cells = plate(q, x, carry) do w, x, c
            cell::Float64 = sin(w * x) + 0.5c
            cell
        end
        next = sum(cells)
        (next, next)
    end
    value::Float64 = getindex(trajectory, lastindex(trajectory))
    return value
end

@testset "element-only scan readers under ordinary reverse AD" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    xs = collect(range(-1.0, 2.0; length = 9))
    q = [0.7, 0.3]
    for (reader, reference) in ((last_objective, last_reference),
                                (typed_step_objective, typed_step_reference),
                                (typed_cell_objective, typed_cell_reference))
        f, r = prepare(reader), prepare(reference)
        @test occursin("scan_element_step", string(code_expr(f)))
        for n in (1, 2, 9)
            f_ad = prepare_ad(f, backend, q, xs[1:n]; active = :q)
            r_ad = prepare_ad(r, backend, q, xs[1:n]; active = :q)
            fv, fg = ad_value_and_gradient(f_ad, q, xs[1:n])
            rv, rg = ad_value_and_gradient(r_ad, q, xs[1:n])
            @test fv === rv
            @test fg ≈ rg
            f_xs = prepare_ad(f, backend, q, xs[1:n]; active = :xs)
            r_xs = prepare_ad(r, backend, q, xs[1:n]; active = :xs)
            @test ad_gradient(f_xs, q, xs[1:n]) ≈ ad_gradient(r_xs, q, xs[1:n])
        end
    end
    f, r = prepare(element_objective), prepare(element_reference)
    @test occursin("scan_element_step", string(code_expr(f)))
    for k in (1, 2, 6, 10)
        f_ad = prepare_ad(f, backend, q, xs, k; active = :q)
        r_ad = prepare_ad(r, backend, q, xs, k; active = :q)
        fv, fg = ad_value_and_gradient(f_ad, q, xs, k)
        rv, rg = ad_value_and_gradient(r_ad, q, xs, k)
        @test fv === rv
        @test fg ≈ rg
    end
end

@testset "demanded-step scans under ordinary reverse AD" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    xs = collect(range(-1.0, 2.0; length = 9))
    for (fused, reference) in ((free_objective, free_reference),
                               (prefix_objective, prefix_reference))
        f, r = prepare(fused), prepare(reference)
        @test occursin("scan_slice", string(code_expr(f)))
        for (lo, hi) in ((1, 1), (1, 10), (3, 7), (10, 10), (5, 4))
            q = [0.7, 0.3]
            saved = copy(q), copy(xs)
            f_ad = prepare_ad(f, backend, q, xs, lo, hi; active = :q)
            r_ad = prepare_ad(r, backend, q, xs, lo, hi; active = :q)
            fv, fg = ad_value_and_gradient(f_ad, q, xs, lo, hi)
            rv, rg = ad_value_and_gradient(r_ad, q, xs, lo, hi)
            @test fv ≈ rv
            @test fg ≈ rg
            f_xs = prepare_ad(f, backend, q, xs, lo, hi; active = :xs)
            r_xs = prepare_ad(r, backend, q, xs, lo, hi; active = :xs)
            @test ad_gradient(f_xs, q, xs, lo, hi) ≈ ad_gradient(r_xs, q, xs, lo, hi)
            @test (q, xs) == saved
        end
    end
    f, r = prepare(cell_objective), prepare(cell_reference)
    @test occursin("scan_slice", string(code_expr(f)))
    q = [0.5, -1.0, 2.0]
    starts, stops = [1, 3, 5], [4, 2, 10]
    f_ad = prepare_ad(f, backend, q, xs, starts, stops; active = :q)
    r_ad = prepare_ad(r, backend, q, xs, starts, stops; active = :q)
    fv, fg = ad_value_and_gradient(f_ad, q, xs, starts, stops)
    rv, rg = ad_value_and_gradient(r_ad, q, xs, starts, stops)
    @test fv ≈ rv
    @test fg ≈ rg
end

end # module
