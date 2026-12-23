# A loop over rows of different lengths in a `prepare_nonallocating` program: a
# gradient, a kernel or an array of every pass has another size than in the pass
# before. Once each size has come often enough, a call allocates nothing.
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
import Enzyme

@kernel ls_spring(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2
end
const ls_slope = ad_value_and_gradient_kernel(ls_spring, AutoEnzyme(); active = :a, want = :energy)
@kernel ls_centered(a::Vector{Float64}, b::Vector{Float64}) = begin
    y = a .- sum(a) / length(a)
    total = sum(abs2, cumsum(a .* b))
end
# Rows `1:lengths[k]`, by arrays the loop makes itself.
@kernel ls_arrays(x::Vector{Float64}, b::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        out = zeros(length(lengths))
        for (k, n) in enumerate(lengths)
            y = 2 .* x[1:n] .+ k .* b[1:n]
            z = zeros(n)
            for i in 1:n
                z[i] = i * y[i]
            end
            c = copy(z)
            w = [c[i] - y[i] for i in 1:n]
            out[k] = sum(abs2, w) + sum(z)
        end
        out
    end
end
# A product with the first rows of a matrix.
@kernel ls_products(A::Matrix{Float64}, x::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        out = zeros(length(lengths))
        for (k, n) in enumerate(lengths)
            y = view(A, 1:n, :) * x
            out[k] = sum(abs2, y) + y[n]
        end
        out
    end
end
@kernel ls_slopes(x::Vector{Float64}, b::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        out = zeros(length(lengths))
        for (k, n) in enumerate(lengths)
            value, slope = ls_slope(x[1:n], b[1:n], 2.0)
            out[k] = value + sum(abs2, slope)
        end
        out
    end
end
@kernel ls_kernels(x::Vector{Float64}, b::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        out = zeros(length(lengths))
        for (k, n) in enumerate(lengths)
            r = ls_centered(x[1:n], b[1:n])
            out[k] = r.total + r.y[1]
        end
        out
    end
end
# The longest row is still read after shorter ones, and so is the last one.
@kernel ls_longest(x::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        best = zeros(1)
        for n in lengths
            y = n .* x[1:n]
            length(y) >= length(best) && (best = y)
        end
        best
    end
end
# The step reads its own buffer, of another length, while it makes the next one.
@kernel ls_grown(x::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        total = 0.0
        y = [2.0]
        for n in lengths
            y = y[1] .+ x[1:n]
            total += sum(y)
            y = y .* y[end]
            y = y[1:1]
        end
        total + y[1]
    end
end
# A matrix over the vector's own memory, which then cannot change its length.
@kernel ls_reshaped(x::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        total = 0.0
        for n in lengths
            y = 2 .* x[1:2n]
            m = reshape(y, 2, n)
            total += m[2, n] + sum(y)
        end
        total
    end
end

# A number, for a prepared gradient of the whole loop.
@kernel ls_total(x::Vector{Float64}, b::Vector{Float64}, lengths::Vector{Int}) = begin
    total = begin
        total = 0.0
        for (k, n) in enumerate(lengths)
            y = x[1:n] .* b[1:n]
            for trial in 1:3
                y = y .- 0.1 .* x[1:n] .* y .* k
            end
            total += sum(abs2, y)
        end
        total
    end
end

ls_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
const LS_X = [sin(3i) + i / 4 for i in 1:12]
const LS_B = cos.(1:12)
const LS_A = [cos(i * j) for i in 1:6, j in 1:12]
const LS_LENGTHS = ([4, 2, 4, 2], [1, 5, 3, 5, 1], [6, 6, 6], [2, 1, 6, 4, 3, 5], [4, 2, 4, 2])

@testset "rows of different lengths" begin
    for (k, args, nothing_allocated) in ((ls_arrays, (LS_X, LS_B), true), (ls_products, (LS_A, LS_X), true),
            (ls_slopes, (LS_X, LS_B), false),
            (ls_kernels, (LS_X, LS_B), true), (ls_total, (LS_X, LS_B), true), (ls_longest, (LS_X,), false),
            (ls_grown, (LS_X,), false), (ls_reshaped, (LS_X,), false))
        want = k === ls_total ? :total : :out
        plain, kept = prepare(k; want), prepare_nonallocating(k; want)
        for lengths in LS_LENGTHS, scale in (1.0, -0.5)
            now = (scale .* args[1], args[2:end]..., lengths)
            @test kept(now...) ≈ plain(now...) rtol = 1e-13
        end
        nothing_allocated && for lengths in LS_LENGTHS
            @test ls_bytes(kept, args..., lengths) == 0
        end
    end
    # A gradient has 256 calls of a size before it keeps storage for it.
    kept, plain = prepare_nonallocating(ls_slopes; want = :out), prepare(ls_slopes; want = :out)
    lengths = [4, 2, 4, 2, 5]
    for _ in 1:260
        kept(LS_X, LS_B, lengths)
    end
    @test kept(LS_X, LS_B, lengths) ≈ plain(LS_X, LS_B, lengths) rtol = 1e-13
    @test ls_bytes(kept, LS_X, LS_B, lengths) == 0
    @test kept(2 .* LS_X, LS_B, reverse(lengths)) ≈ plain(2 .* LS_X, LS_B, reverse(lengths)) rtol = 1e-13
    # The whole loop differentiated, prepared and not.
    plain, kept = prepare(ls_arrays; want = :out), prepare_nonallocating(ls_arrays; want = :out)
    backend = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)
    slope(k) = DifferentiationInterface.gradient(x -> sum(k(x, LS_B, lengths)), backend, LS_X)
    @test slope(kept) ≈ slope(plain)
    # The prepared gradient, at lengths other than those it was prepared for.
    plain, kept = prepare(ls_total; want = :total), prepare_nonallocating(ls_total; want = :total)
    prepared = prepare_ad(kept, AutoEnzyme(), LS_X, LS_B, [4, 2, 4, 2]; active = :x)
    for lengths in LS_LENGTHS
        length(lengths) == 4 || continue
        for now in (lengths, reverse(lengths), [1, 5, 3, 6])
            value, slope = ad_value_and_gradient(prepared, LS_X, LS_B, now)
            @test value ≈ plain(LS_X, LS_B, now)
            @test slope ≈ DifferentiationInterface.gradient(x -> plain(x, LS_B, now), backend, LS_X)
        end
    end
end

@testset "a table of sizes" begin
    RK = ReactiveKernels
    sizes = RK._KeptSizes{Tuple{Int},Base.RefValue{Int}}()
    made = Ref(0)
    new() = Ref(made[] += 1)
    entry(n, calls = 3) = RK._kept_entry!(new, sizes, (n,), calls)
    # The first sizes have an entry at once, others from their third call on.
    first_entry = entry(1)
    @test first_entry !== nothing && entry(1) === first_entry
    @test entry(2) === nothing && entry(2) === nothing
    second = entry(2)
    @test second !== nothing && entry(1) === first_entry && entry(2) === second
    # A full table keeps the sizes that come again and has no room for one more.
    for _ in 1:4, n in 1:RK._KEPT_SIZES
        entry(n)
    end
    count = made[]
    @test count == RK._KEPT_SIZES
    # A loop over more sizes than it holds makes no entry anew.
    for _ in 1:100
        foreach(entry, 1:(RK._KEPT_SIZES+40))
    end
    @test made[] == count && entry(1) === first_entry && entry(1000) === nothing
    # Sizes that no longer come make room.
    for _ in 1:(2*RK._KEPT_REFUSALS+4)
        entry(1000)
        entry(1)
    end
    @test entry(1000) !== nothing && entry(1) === first_entry && length(sizes.shapes) < 10
end
