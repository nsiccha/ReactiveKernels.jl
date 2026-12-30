# Dotted stores in a loop, `x .= …` and `x .+= …`: `prepare_nonallocating` runs the
# broadcast into the array and keeps the buffers of the loop's other arrays.
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
import Enzyme

@kernel ds_filled(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = copy(q)
        for i in 1:n
            s = 0.5 .* r
            r .= tanh.(s) .+ i
            r .-= s
            r[2:3] .= s[1]
            r[1:2] .*= s[2:3] .+ 1.0
        end
        r
    end
end
function ds_filled_julia(q, n)
    r = copy(q)
    for i in 1:n
        s = 0.5 .* r
        r .= tanh.(s) .+ i
        r .-= s
        r[2:3] .= s[1]
        r[1:2] .*= s[2:3] .+ 1.0
    end
    r
end
@kernel ds_columns(q::Vector{Float64}, n::Int) = begin
    out = begin
        m = zeros(length(q), n)
        for j in 1:n
            s = j .* q
            m[:, j] .= s .+ 1.0
            m[1, :] .+= s[2]
            m[2:3, j] .= s[1:2]
        end
        m
    end
end
function ds_columns_julia(q, n)
    m = zeros(length(q), n)
    for j in 1:n
        s = j .* q
        m[:, j] .= s .+ 1.0
        m[1, :] .+= s[2]
        m[2:3, j] .= s[1:2]
    end
    m
end
# The right side reads the array it is stored into, shifted by one entry, and a second
# name of that array sees the store.
@kernel ds_shifted(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = copy(q)
        same = r
        t = 0.0
        for i in 1:n
            r[2:end] .= view(r, 1:length(r)-1) .+ i
            r .= same .* 0.5
            t += same[2]
        end
        r .+ t
    end
end
function ds_shifted_julia(q, n)
    r = copy(q)
    same = r
    t = 0.0
    for i in 1:n
        r[2:end] .= view(r, 1:length(r)-1) .+ i
        r .= same .* 0.5
        t += same[2]
    end
    r .+ t
end
# One entry fills every entry, and integers are converted.
@kernel ds_spread(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = zeros(length(q))
        for i in 1:n
            s = q[1:1] .* i
            r .+= s
            r[1:2] .= i
        end
        r
    end
end
ds_spread_julia(q, n) = (r = zeros(length(q)); for i in 1:n; s = q[1:1] .* i; r .+= s; r[1:2] .= i; end; r)
@kernel ds_misfit(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = zeros(length(q))
        for i in 1:n
            s = 2 .* q
            r .= s[1:i]
        end
        r
    end
end

ds_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
const DS_Q = [0.4, -0.3, 0.8, 0.1, -0.6]

@testset "dotted stores in a loop" begin
    for (k, julia) in ((ds_filled, ds_filled_julia), (ds_columns, ds_columns_julia),
                       (ds_shifted, ds_shifted_julia), (ds_spread, ds_spread_julia))
        plain, kept = prepare(k), prepare_nonallocating(k)
        for q in (DS_Q, 2 .* DS_Q, DS_Q), n in (5, 0, 1, 5)
            given = copy(q)
            @test kept(given, n) == julia(q, n) == plain(q, n)
            @test given == q
        end
        # The result given back as the input of the next call.
        k === ds_columns && continue
        q, want = copy(DS_Q), copy(DS_Q)
        for _ in 1:4
            q, want = kept(q, 5), julia(want, 5)
            @test q == want
        end
    end
    for k in (ds_filled, ds_columns, ds_spread)
        @test ds_bytes(prepare(k), DS_Q, 50) > 40 * sizeof(DS_Q)
        @test ds_bytes(prepare_nonallocating(k), DS_Q, 50) == 0
    end
    # Julia copies a right side that overlaps the array.
    @test ds_bytes(prepare_nonallocating(ds_shifted), DS_Q, 50) <= ds_bytes(ds_shifted_julia, DS_Q, 50)
    misfit = prepare_nonallocating(ds_misfit)
    @test misfit(DS_Q, 1) == fill(2 * DS_Q[1], 5)
    @test_throws DimensionMismatch misfit(DS_Q, 2)
    @test misfit(DS_Q, 1) == fill(2 * DS_Q[1], 5)
end

@kernel ds_energy(q::Vector{Float64}, n::Int) = begin
    energy = begin
        r = copy(q)
        t = 0.0
        for i in 1:n
            s = tanh.(r)
            r .= s .* 0.5 .+ r
            r .+= i .* s
            t += sum(s)
        end
        sum(abs2, r) + t
    end
end
function ds_energy_julia(q, n)
    r = copy(q)
    t = 0.0
    for i in 1:n
        s = tanh.(r)
        r .= s .* 0.5 .+ r
        r .+= i .* s
        t += sum(s)
    end
    sum(abs2, r) + t
end

@testset "a gradient through dotted stores" begin
    prepared = prepare_ad(prepare_nonallocating(ds_energy), AutoEnzyme(), DS_Q, 3; active = :q)
    for q in (DS_Q, 0.5 .* DS_Q), n in (3, 1, 4)
        value, gradient = ad_value_and_gradient(prepared, q, n)
        @test value ≈ ds_energy_julia(q, n) rtol = 1e-13
        differences = map(eachindex(q)) do i
            h = 1e-5
            up, down = copy(q), copy(q)
            up[i] += h
            down[i] -= h
            (ds_energy_julia(up, n) - ds_energy_julia(down, n)) / 2h
        end
        @test gradient ≈ differences rtol = 1e-6
    end
end
