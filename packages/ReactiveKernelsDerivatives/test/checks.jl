# What the first version promises, on five small densities with toy data. One
# process on one CPU.

using ReactiveKernels, ReactiveKernelsDerivatives, Test
import ReactiveKernelsJS, ReactiveKernelsWGSL
using DifferentiationInterface: AutoEnzyme
using LinearAlgebra: dot
import Enzyme, LogExpFunctions
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module In64
const T = Float64
include("densities.jl")
end
module In32
const T = Float32
include("densities.jl")
end
const D64, D32 = In64.DENSITIES, In32.DENSITIES

gradient_of(d) = gradient_kernel(d.kernel; active = :q)
both(d) = extract(d.kernel; want = :lp)
# As many roundings as numbers are added, each of the size of what is added.
tolerance(d) = 4 * d.terms * eps(eltype(d.q)) * d.size
function agree(d, (value, slope), (reference, slopes))
    length(slope) == length(slopes) || return false
    largest = max(abs(value - reference), maximum(abs.(slope .- slopes)))
    push!(DIFFERENCES, (d.name, eltype(d.q), Float64(largest), tolerance(d)))
    largest <= tolerance(d)
end
const DIFFERENCES = Any[]
enzyme(d) = ad_value_and_gradient_kernel(d.kernel, AutoEnzyme(); active = :q, want = :lp)
# Both sides of each branch.
points(d) = d.name === :branches ? ((d.q, d.data...), (d.q, d.data[1], false), (-d.q, d.data...)) : ((d.q, d.data...),)

# How long the first gradient takes, compilation included. The first line also
# compiles this package and Enzyme themselves.
println("first gradient, seconds (this package | Enzyme):")
const PREPARED, REFERENCE = Dict{Tuple{Symbol,DataType},Any}(), Dict{Tuple{Symbol,DataType},Any}()
for d in (D64..., D32...)
    key = (d.name, eltype(d.q))
    ours = @elapsed begin
        PREPARED[key] = prepare(gradient_of(d))
        Base.invokelatest(PREPARED[key], d.q, d.data...)
    end
    theirs = @elapsed begin
        REFERENCE[key] = enzyme(d)
        Base.invokelatest(REFERENCE[key], d.q, d.data...)
    end
    println("  ", rpad(join(key, " "), 22), round(ours; digits = 2), " | ", round(theirs; digits = 2))
end

agrees_with_enzyme(d, prepared) = all(points(d)) do args
    agree(d, Tuple(prepared(args...)), REFERENCE[(d.name, eltype(d.q))](args...))
end

@testset "1. every entry of the gradient agrees with Enzyme: $(d.name), $(eltype(d.q))" for d in (D64..., D32...)
    prepared = PREPARED[(d.name, eltype(d.q))]
    @test agrees_with_enzyme(d, prepared)
    value, slope = prepared(d.q, d.data...)
    @test (typeof(value), typeof(slope)) == (eltype(d.q), typeof(d.q))
end

foreach(d -> println("  largest difference ", d), DIFFERENCES)

if ReactiveKernelsJS.default_node() === nothing
    @warn "no Node.js: the JavaScript check did not run"
    @test_broken false
else
    @testset "2. the same kernel in JavaScript: $(d.name)" for d in D64
        g = gradient_of(d)
        source = ReactiveKernels.js_source(g; name = :f)
        for args in points(d)
            outcome = only(ReactiveKernels.js_run(source, :f, [args]))
            @test agree(d, Tuple(outcome.value), REFERENCE[(d.name, Float64)](args...))
        end
    end
end

# A shader computes with 32 bits. The helpers run it in Chrome, on a device that
# needs no graphics card.
include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
@testset "2. the same kernel in WebGPU: $(d.name)" for d in D32
    g = gradient_of(d)
    source = wgsl_source(g, d.q, d.data...)
    if rk_wgsl_available(source)
        for args in points(d)
            # One item, so a number is an array of one number.
            inputs = NamedTuple{Tuple(g.have_names)}(map(x -> x isa Number ? [x] : x, args))
            got = rk_wgsl_evaluate(source, inputs, 1)
            @test all(iszero, got["failures"])
            @test agree(d, (only(got["lp"]), got["q_bar"]), REFERENCE[(d.name, Float32)](args...))
        end
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end

# What reaches a column or a row of a matrix that moves is added to a whole matrix.
@kernel column_and_row(q::Vector{Float32}, X::Matrix{Float32}, k::Int32) = begin
    A = X .* q[1] .+ q[2]
    lp::Float32 = sum(abs2, A[:, k]) + sum(A[1, :] .* X[1, :]) + sum(X[:, 1]) * q[2]
end
@testset "parts of a matrix that moves, in WebGPU" begin
    q, X, k = Float32[1.3, -0.4], Float32[sin(i + 2j) for i in 1:5, j in 1:4], Int32(2)
    g = gradient_kernel(column_and_row; active = :q, want = :lp)
    value, slope = prepare(g)(q, X, k)
    A = X .* q[1] .+ q[2]
    @test slope ≈ [2 * sum(A[:, k] .* X[:, k]) + sum(abs2, X[1, :]), 2 * sum(A[:, k]) + sum(X[1, :]) + sum(X[:, 1])]
    source = wgsl_source(g, q, X, k)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; q, X, k = [k]), 1)
        @test all(iszero, got["failures"])
        @test isapprox(only(got["lp"]), value; rtol = 1e-4)
        @test isapprox(Float32.(vec(got["q_bar"])), slope; rtol = 1e-4)
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end

# Each call stays a call and its result is kept, so that Julia can neither leave work out nor do it once for all calls.
@noinline function seconds(f::F, args::A) where {F,A}
    (@elapsed for _ in 1:200
        Base.donotdelete(kept_call(f, args))
    end) / 200
end
# Timed in turn, as a busy machine runs slower for a while and then faster again.
# The best of many runs counts: what else the machine does only adds time.
function in_turn(fs, args)
    foreach(f -> seconds(f, args), fs)
    times = [seconds(f, args) for f in fs, _ in 1:200]
    minimum(times; dims = 2)
end
@testset "3. a gradient takes at most five times as long as the density: $(d.name)" for d in D64
    fs = (prepare(both(d)), PREPARED[(d.name, Float64)], REFERENCE[(d.name, Float64)])
    density, slope, reference = in_turn(fs, (d.q, d.data...))
    println("  ", rpad(d.name, 12), "density ", round(1e9density; digits = 1), " ns, gradient ",
        round(1e9slope; digits = 1), " ns (", round(slope / density; digits = 2), " times), Enzyme ",
        round(1e9reference; digits = 1), " ns")
    @test slope <= 5 * density
end

# The reverse moves signs and numbers out of sums and lets signs cancel.
@kernel quadratic(q::Vector{Float64}, A::Matrix{Float64}) = begin
    lp = -(q' * (A * q)) / 2 - sum(-q ./ 3) + sum(-(q .* 2.0) .* q)
end
@kernel signs(q::Vector{Float64}, A::Matrix{Float64}) = begin
    w = .-q
    lp = -sum(-w .* (-q)) - sum((w .- 1) .^ 2 ./ 2) - q[1] * sum(-(A * w) ./ q[2])
end
@testset "signs and numbers in front of sums" for kernel in (quadratic, signs)
    q, A = [0.4, -0.7, 1.2], [2.0 0.3 0.1; 0.4 1.5 -0.2; 0.7 0.0 1.1]
    value, slope = prepare(gradient_kernel(kernel; active = :q))(q, A)
    reference, slopes = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, A)
    @test abs(value - reference) <= 1e-14 && all(abs.(slope .- slopes) .<= 1e-14)
end

# The gradient in the form that runs on a GPU, called once.
function on_device(g, q::V, z::V) where {T,V<:Vector{T}}
    once = Procedure(:once; inputs = Pair{Symbol,DataType}[:q => V, :z => V], outputs = (:lp, :slope),
        body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), (:q, :z))])
    p = update_in_place(once)
    m = prepare_device(p, 1; storage = storage_needed(p, q, z))
    value, slope = zeros(T, 1), zeros(T, length(q), 1)
    @test all(iszero, launch!(m, [-1], (value, slope), (reshape(q, :, 1), reshape(z, :, 1))))
    value[1], slope[:, 1]
end
@testset "derivatives with branches: $name, $T" for T in (Float64, Float32), name in keys(In64.BRANCHING)
    kernel = (T === Float64 ? In64 : In32).BRANCHING[name]
    g = gradient_kernel(kernel; active = :q)
    ours, theirs = prepare(g), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    close(a, b) = all(@. abs(a - b) <= 32 * eps(T) * max(1, abs(b)))
    for (q, z) in ((T[0.5, 0.25, 0.75], T[0, 2, 3]), (T[0.5, 2, 0.75], T[0.5, 0, 0.25]))
        name === :with_logsubexp && (z = z .+ 1)
        value, slopes = theirs(q, z)
        # Where both arguments are equal, Enzyme 0.13 gives one of them the whole
        # derivative of `logaddexp`, and the other nothing. It is a half for each.
        name === :with_logaddexp && (slopes = @. 1 / (1 + exp(z - q)) + 2 / (1 + exp(z - 2q)))
        agrees((v, s)) = close(v, value) && close(s, slopes)
        @test agrees(ours(q, z)) && eltype(last(ours(q, z))) === T
        @test agrees(on_device(g, q, z))
        T === Float64 && ReactiveKernelsJS.default_node() !== nothing &&
            @test agrees(only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, z)])).value)
    end
end

# A loop written by the author, in each of the ways one can be written.
function total_by_loop(x)
    total = zero(eltype(x))
    for v in x
        total += v^2
    end
    total
end
@kernel calls_a_loop(q::Vector{Float64}) = begin
    lp = -total_by_loop(q)
end
@kernel sums_a_generator(q::Vector{Float64}) = begin
    lp = -sum(v^2 for v in q)
end
@kernel through_a_tuple(q::Vector{Float64}) = begin
    ends = extrema(q)
    lp = ends[2] - ends[1]
end
@kernel repeats_one_entry(q::Vector{Float64}, y::Vector{Float64}) = begin
    lp = -sum(abs2, y .- q[1:1])
end
@testset "a plain helper that adds the squares" begin
    given = prepare(gradient_kernel(calls_a_loop; active = :q))
    for q in ([0.5, -0.75], Float64[])
        @test given(q) == (-sum(abs2, q), -2 .* q)
    end
end
@testset "4. what has no reverse is refused by name" begin
    for (kernel, named) in ((sums_a_generator, "generator"), (through_a_tuple, "extrema"))
        message = try
            gradient_kernel(kernel; active = :q)
            "no error"
        catch e
            e isa GradientError ? sprint(showerror, e) : rethrow()
        end
        println("  ", message)
        @test occursin(named, message)
    end
    # The size of an array is known only when the kernel runs, and so is this,
    # also for the gradient alone.
    repeated = gradient_kernel(repeats_one_entry; active = :q)
    for want in ((:lp, :q_bar), :q_bar)
        @test_throws DimensionMismatch prepare(repeated; want)([1.0, 2.0], [1.0, 2.0, 3.0])
    end
end

# Each of these once gave a wrong gradient without an error, an array that
# somebody else holds, or an error for data that is allowed.
const OFFSETS, scale = [1.0, 2.0, 3.0], 100.0
@kernel larger_than_its_input(q::Vector{Float64}, z::Vector{Float64}) = begin
    lp = sum(q[1] .+ (z .+ OFFSETS))
end
@kernel larger_beside_q(q::Vector{Float64}, z::Vector{Float64}) = begin
    lp = sum(q .* (z .+ OFFSETS))
end
@kernel tuple_as_data(q::Vector{Float64}, z::Vector{Float64}) = begin
    lp = sum(q[1] .+ (z .+ (1, 2, 3)))
end
@kernel set_in_a_let(q::Vector{Float64}) = begin
    lp = begin
        s = q[1]
        let t = 2.0
            s = s * t
        end
        s
    end
end
@kernel local_to_a_let(q::Vector{Float64}) = begin
    lp = begin
        s = q[1]
        let t = 2.0
            local s = t
        end
        s * q[2]
    end
end
@kernel set_in_a_branch(q::Vector{Float64}, first_one::Bool) = begin
    lp = begin
        if first_one
            scale = q[1]
        else
            scale = 2 * q[1]
        end
        scale * q[2]
    end
end
@kernel two_inputs(x::Vector{Float64}, y::Vector{Float64}) = begin
    lp = sum(abs2, x .+ y)
end
const Record = @NamedTuple{y::Vector{Float64}}
@kernel from_a_field(q::Vector{Float64}, rec::Record) = begin
    lp = dot(rec.y, q)
end
pick(rec; key) = getfield(rec, key)
@kernel from_a_call(q::Vector{Float64}, rec::Record) = begin
    picked = pick(rec; key = :y)
    lp = dot(picked, q)
end
@kernel counts_as_data(q::Vector{Float64}, k::Vector{Int}) = begin
    lp = dot(k, q) + q[1]^2
end
@kernel minus_counts(q::Vector{Float64}, k) = begin
    lp = -dot(k, q)
end
@kernel squared_counts(q::Vector{Float64}, k) = begin
    lp = sum(k .* (k .* q))
end
@kernel counts_twice(q::Vector{Float64}, k) = begin
    lp = dot(k, q) + sum(k .* q)
end
@kernel minus_counts_times(a::Float64, k) = begin
    lp = -sum(a .* k)
end
@kernel squared_counts_times(a::Float64, k) = begin
    lp = sum(k .* (k .* a))
end
@kernel one_entry_times_counts(q::Vector{Float64}, k) = begin
    lp = sum((q[1] .* k) .* (1.0 .* k) .^ 2)
end
@kernel count_of_three(q::Vector{Float64}, k) = begin
    lp = sum(q) * k * k
end
@kernel angle_to_count(q::Vector{Float64}, k) = begin
    lp = atan(q[1], k)
end
@kernel large_constants(q::Vector{Float64}) = begin
    lp = 1.0e9 * (1.0e9 * (1.0e9 * sum(q)))
end
@kernel chain_of_matrices(q::Vector{Float64}, A::Matrix{Float64}, B::Matrix{Float64}) = begin
    r = A * B * q
    lp = sum(r .* r)
end
@kernel takes_any(q, k) = begin
    lp = sum(q .* k .* k)
end
@kernel takes_several(q::AbstractVector{<:Real}, k::AbstractVector{<:Real}) = begin
    lp = sum(q .* k .* k)
end
@kernel quadratic_form(q::Vector{Float64}, A::Matrix{Float64}) = begin
    lp = -0.5 * q' * A * q
end
@testset "found by review" begin
    slope(kernel, args...) = prepare(gradient_kernel(kernel; active = :q); want = :q_bar)(args...)
    @test slope(larger_than_its_input, [0.3], [0.5]) == [3.0]
    @test_throws DimensionMismatch slope(larger_beside_q, [0.3], [0.5])
    @test slope(larger_beside_q, [0.3, 0.1, 0.2], [0.5]) == [1.5, 2.5, 3.5]
    @test slope(tuple_as_data, [0.3], [0.5]) == [3.0]
    @test prepare(gradient_kernel(set_in_a_let; active = :q))([0.3]) == (0.6, [2.0])
    @test slope(local_to_a_let, [-0.4, 0.3]) ≈ [0.3, -0.4]
    @test prepare(gradient_kernel(set_in_a_branch; active = :q))([0.5, 3.0], true) == (1.5, [3.0, 0.5])
    @test prepare(gradient_kernel(set_in_a_branch; active = :q))([0.5, 3.0], false) == (3.0, [6.0, 1.0])
    _, x_bar, y_bar = prepare(gradient_kernel(two_inputs; active = (:x, :y)))([1.0, 2.0], [3.0, 4.0])
    @test x_bar == y_bar == [8.0, 12.0] && x_bar !== y_bar
    rec = (; y = [1.0, 2.0])
    for kernel in (from_a_field, from_a_call)
        given = slope(kernel, [3.0, 4.0], rec)
        @test given == rec.y && given !== rec.y
    end
    @test slope(counts_as_data, [0.5, 1.0], [1, 2]) == [2.0, 2.0]
    # Whole numbers wrap around when they get too large, and gradients must not.
    of(kernel, K, args...) = prepare(gradient_kernel(kernel; active = :q, types = (; k = K)); want = :q_bar)(args...)
    @test of(minus_counts, Vector{UInt64}, [0.5, 1.0], UInt64[3, 5]) == [-3.0, -5.0]
    @test of(squared_counts, Vector{UInt8}, [0.5, 1.0], UInt8[20, 3]) == [400.0, 9.0]
    @test of(squared_counts, Vector{Int32}, [0.5, 1.0], Int32[50_000, 3]) == [2.5e9, 9.0]
    @test of(counts_twice, Vector{Int8}, [0.5, 1.0], Int8[100, 3]) == [200.0, 6.0]
    @test of(count_of_three, Int32, [0.5, 1.0], Int32(50_000)) == [2.5e9, 2.5e9]
    for (K, summed, squared) in ((UInt8, 30.0, 458.0), (Int32, 50_010.0, 2.500000058e9), (UInt64, 30.0, 458.0))
        k = K[K === Int32 ? 50_000 : 20, 3, 7]
        of_number(kernel) = prepare(gradient_kernel(kernel; active = :a, types = (; k = Vector{K})); want = :a_bar)(0.5, k)
        @test of_number(minus_counts_times) == -summed
        @test of_number(squared_counts_times) == squared
        @test of(one_entry_times_counts, Vector{K}, [0.5, 1.0], k) == [sum(Float64.(k) .^ 3), 0.0]
    end
    @test of(angle_to_count, Int32, [1.0], Int32(50_000)) ≈ [50_000 / (1 + 50_000.0^2)]
    @test slope(large_constants, [0.5, 1.0]) ≈ [1e27, 1e27]
    # A gradient is right for the types it was written for, and takes no others.
    for (kernel, types) in ((takes_any, (; q = Vector{Float64}, k = Vector{Float64})), (takes_several, (;)))
        written = prepare(gradient_kernel(kernel; active = :q, types))
        @test written([0.5, 1.0], [2.0, 3.0]) == (11.0, [4.0, 9.0])
        @test_throws MethodError written([0.5, 1.0], Int32[50_000, 3])
        @test_throws MethodError written(Float32[0.5, 1.0], [2.0, 3.0])
    end
    counted = prepare(gradient_kernel(takes_several; active = :q, types = (; k = Vector{Int32})); want = :q_bar)
    @test counted([0.5, 1.0], Int32[2, 3]) == [4.0, 9.0]
    @test_throws "`types` gives" gradient_kernel(takes_several; active = :q, types = (; k = Vector{<:Real}))
    @test_throws "`types` gives" gradient_kernel(counts_as_data; active = :q, types = (; k = Vector{Float64}))
    # Products with a vector from the right: no product of two matrices is made.
    A, B = [sin(i + 2j) for i in 1:120, j in 1:120], [cos(i * j) for i in 1:120, j in 1:120]
    q = sin.(1.0:120)
    chain = prepare(gradient_kernel(chain_of_matrices; active = :q); want = :q_bar)
    @test chain(q, A, B) ≈ 2 .* (B' * (A' * (A * (B * q))))
    @test slope(quadratic_form, q, A) ≈ -0.5 .* (A * q .+ A' * q)
    @test kept_bytes(chain, q, A, B) < sizeof(A)
end

# `sum(f, z)` and a dot over what is no array. Julia runs over what is in a
# tuple, a `zip` or a `Ref`, so the call without its dot is another call.
@kernel sum_over_a_zip(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(last, zip(w, x)) * q[1] + sum(abs2, q)
end
@kernel sum_over_a_tuple(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(maximum, (w, x)) * q[1] + sum(abs2, q)
end
@kernel sum_over_numbered(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(last, enumerate(w)) * q[1] + sum(abs2, q)
end
# Whether Julia can tell the type of these two sums from the types of their
# arguments depends on what it has compiled before. Where `Base.promote_op`
# gives `Any`, the gradient is refused.
@kernel sum_of_no_known_type_over_a_zip(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(maximum, zip(w, x)) * q[1] + sum(abs2, q)
end
@kernel sum_of_no_known_type_over_numbered(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(prod, enumerate(w)) * q[1] + sum(abs2, q)
end
const Both = @NamedTuple{w::Vector{Float64}, x::Vector{Float64}}
@kernel sum_over_a_record(q::Vector{Float64}, both::Both) = begin
    lp = sum(first, both) * q[1] + sum(abs2, q)
end
# A pair and a string are one value under a dot, and `sum` runs over what is in them.
@kernel sum_over_a_pair(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(maximum, w => x) * q[1] + sum(abs2, q)
end
@kernel sum_over_a_string(q::Vector{Float64}) = begin
    lp = sum(isascii, "abc") * q[1] + sum(abs2, q)
end
# The gradient flows through the tuple.
@kernel sum_over_a_tuple_of_parameters(q::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(maximum, (q, x))
end
@kernel sum_over_pairs(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(max.(w, x)) * q[1] + sum(abs2, q)
end
@kernel dots_over_numbers(q::Vector{Float64}, a::Float64) = begin
    lp = sum(abs2.(a) .* q) + sum(exp, a) * q[1] + max.(a, 2) * q[2]
end
@kernel dot_over_a_tuple(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(maximum.((w, x))) * q[1]
end
@kernel dot_over_a_zip(q::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}) = begin
    lp = sum(maximum.(zip(w, x))) * q[1]
end
@kernel dot_over_a_ref(q::Vector{Float64}, w::Vector{Float64}) = begin
    lp = sum(length.(Ref(w))) * q[1]
end
@testset "a dot and `sum(f, z)` over what is no array" begin
    q, w, x = [0.3, 0.8], [0.3, 0.8], [0.5, 0.1]
    both(kernel, args...) = prepare(gradient_kernel(kernel; active = :q))(q, args...)
    # What the data give is a factor of `q[1]`: a wrong one shows in value and slope.
    right(factor) = (factor * q[1] + sum(abs2, q), [factor + 2q[1], 2q[2]])
    close((value, slope), (v, s)) = value ≈ v && slope ≈ s
    @test close(both(sum_over_a_zip, w, x), right(0.5 + 0.1))
    @test close(both(sum_over_a_tuple, w, x), right(0.8 + 0.5))
    @test close(both(sum_over_numbered, w, x), right(0.3 + 0.8))
    @test close(both(sum_over_a_record, (; w, x)), right(0.3 + 0.5))
    @test close(both(sum_over_pairs, w, x), right(0.5 + 0.8))
    @test close(both(sum_over_a_pair, w, x), right(0.8 + 0.5))
    @test close(both(sum_over_a_string), right(3))
    a = 0.7
    @test close(both(dots_over_numbers, a), (a^2 * sum(q) + exp(a) * q[1] + 2q[2], [a^2 + exp(a), a^2 + 2]))
    # They agree with the kernels themselves.
    for (kernel, data) in ((sum_over_a_zip, (w, x)), (sum_over_a_tuple, (w, x)), (sum_over_numbered, (w, x)),
            (sum_over_a_record, ((; w, x),)), (sum_over_pairs, (w, x)), (sum_over_a_pair, (w, x)),
            (sum_over_a_string, ()), (dots_over_numbers, (a,)))
        @test first(both(kernel, data...)) ≈ prepare(kernel)(q, data...)
    end
    @test close(both(sum_over_a_tuple_of_parameters, x), (0.8 + 0.5, [0.0, 1.0]))
    @test close(prepare(gradient_kernel(sum_over_a_tuple_of_parameters; active = :q))([-0.7], [2.0, 3.0]), (-0.7 + 3.0, [1.0]))
    for (kernel, factor) in ((sum_of_no_known_type_over_a_zip, 0.5 + 0.8), (sum_of_no_known_type_over_numbered, 1 * 0.3 + 2 * 0.8))
        made = try
            both(kernel, w, x)
        catch e
            e isa GradientError || rethrow()
            sprint(showerror, e)
        end
        @test made isa String ? occursin("the type of the result of `sum` does not follow from its arguments' types", made) : close(made, right(factor))
    end
    for (kernel, named) in ((dot_over_a_tuple, "`maximum.` runs over the parts of a tuple"),
            (dot_over_a_zip, "`maximum.` runs over what is in a `Zip`, which is no array"),
            (dot_over_a_ref, "`length.` runs over what is in a `RefValue`, which is no array"))
        @test_throws GradientError gradient_kernel(kernel; active = :q)
        @test_throws named gradient_kernel(kernel; active = :q)
    end
end

# As a sampler calls it: the gradient many times in a loop, for many chains.
@kernel moved(q, slope, h) = begin
    next = q .+ h .* slope
end
bytes(m, numbers, results, inputs) = kept_bytes(launch!, m, numbers, results, inputs)
@testset "5. a method for many chains calls the gradient in a loop: $(d.name), $(eltype(d.q))" for d in (D64..., D32...)
    T = eltype(d.q)
    V = Vector{T}
    data = Tuple(Symbol(:data, k) for k in 1:length(d.data))
    target = KernelCallee(gradient_of(d); want = (:lp, :q_bar))
    climb = Procedure(:climb; inputs = Pair{Symbol,DataType}[:q => V, :h => T, :steps => Int, (data .=> map(typeof, d.data))...],
        outputs = (:q, :lp, :slope),
        body = [Call((:lp, :slope), target, (:q, data...)),
            Repeat(:steps, [Call(:q, KernelCallee(moved), (:q, :slope, :h)), Call((:lp, :slope), target, (:q, data...))])])
    p, h, chains = update_in_place(climb), T(1) / 1024, 3
    storage(steps) = storage_needed(p, d.q, h, steps, d.data...)
    @test storage(2) == storage(200)
    @test T === Float64 || all(((K, _),) -> K !== Float64, storage(2))
    m = prepare_device(p, chains; storage = storage(2))
    q = T[d.q[i] * (1 + (s - 1) // 8) for i in eachindex(d.q), s in 1:chains]
    shared = map(x -> x isa AbstractArray ? Shared(x) : x, d.data)
    results = (zero(q), zeros(T, chains), zero(q))
    inputs = (q, h, [0, 3, 40], shared...)
    @test all(iszero, launch!(m, fill(-1, chains), results, inputs))
    for (s, steps) in enumerate((0, 3, 40))
        x = q[:, s]
        for _ in 1:steps
            x = x .+ h .* last(REFERENCE[(d.name, T)](x, d.data...))
        end
        # Each step adds its own rounding to the position. The gradient is
        # compared at the position the method itself reached.
        reached = results[1][:, s]
        @test all(abs.(reached .- x) .<= (1 + steps) * tolerance(d))
        @test agree(d, (results[2][s], results[3][:, s]), REFERENCE[(d.name, T)](reached, d.data...))
    end
    numbers = fill(-1, chains)
    bytes(m, numbers, results, inputs)
    @test bytes(m, numbers, results, inputs) == 0
end

# Loading must leave what ReactiveKernels compiled in place. The count is that
# of `test/test_image_invalidation.jl`, with its control. One function is known:
# `_found_sources` reads the table that `writes_first!` adds to, and calls it in a
# way that any new entry drops, also that of an author's `@traceable f(x; k)`. It
# is compiled again once in a process, in about 50 ms. This goes away with a repair of
# the core: todo `ReactiveKernels:derivative-transform:ad-speed/todos/2026-12-26T19-23-37-280-1t3yclb`.
const KNOWN_TO_DROP = ["_found_sources"]
const LOADING = raw"""
using ReactiveKernels
const RK = ReactiveKernels
guard_predicate(x::Int) = x > 0
struct GuardValue end
RK._any_of(guard_predicate, Any[1, 2])
rk_owned(mi) = mi isa Core.MethodInstance && mi.def isa Method && Base.moduleroot(mi.def.module) === RK
dropped(log) = [string(mi.def.name) for mi in unique(log[i] for i in 1:length(log)-1 if log[i+1] isa Integer && rk_owned(log[i]))]
function names_dropped(ex)
    log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    try
        Core.eval(Main, ex)
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    dropped(log)
end
print(join(names_dropped(:(using ReactiveKernelsDerivatives)), ","), " ", join(names_dropped(:(guard_predicate(::GuardValue) = false)), ","))
"""
if VERSION < v"1.11-"
    @testset "6. loading the package drops one small function ReactiveKernels compiled" begin
        loading, control = split.(split(readchomp(
            `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $LOADING`), " "), ","; keepempty = false)
        println("  dropped by loading: ", loading, ", by the control: ", control)
        @test issubset(loading, KNOWN_TO_DROP) && length(loading) <= 1
        @test !isempty(control)
    end
end

# The stored code has to stay when Enzyme is loaded, or the first gradient compiles nearly all of it again:
# `src/precompile.jl` says what drops it. Counted are the compiled functions of this package. The control is a
# method for `any`, which most functions here call. Measured: 121 on Julia 1.10 and 282 on Julia 1.12, the control
# 1,183 and 1,263. Before the repair it was more than 3,000 on both.
# This part needs the stored code: with `precompile_workload = false` the control fails.
const MOST_DROPPED = 400
const WITH_ENZYME = raw"""
using ReactiveKernels, ReactiveKernelsDerivatives
const RKD = ReactiveKernelsDerivatives
method(x::Core.MethodInstance) = x.def
method(x) = (d = x.def; d isa Core.MethodInstance ? d.def : d isa Method ? d : d.def.def)
is_code(x) = x isa Core.MethodInstance || x isa Core.CodeInstance
ours(x) = is_code(x) && (m = method(x); m isa Method && Base.moduleroot(m.module) === RKD)
function dropped(ex)
    log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    from = length(log)
    try
        Core.eval(Main, ex)
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    length(unique(x for x in log[from+1:end] if ours(x)))
end
struct NoList end
print(dropped(:(using Enzyme)), " ", dropped(:(RKD.any(f, ::NoList) = false)))
"""
@testset "7. loading Enzyme leaves most of the stored code in place" begin
    loading, control = parse.(Int, split(readchomp(
        `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $WITH_ENZYME`)))
    println("  compiled functions dropped by loading Enzyme: ", loading, ", by the control: ", control)
    @test loading <= MOST_DROPPED
    @test control > MOST_DROPPED
end
# In this package `any` is a loop of its own, which no kernel calls. A table with it in place of Julia's would miss Julia's.
@test_throws "Write `Base.any`" ReactiveKernelsDerivatives.identity_table(Any[sum, ReactiveKernelsDerivatives.any])

# Two derivatives made wrong on purpose: those of `exp` and of `log(1 + exp(x))` get
# one part in a thousand too large. The first check has to see it.
import LogExpFunctions
ReactiveKernelsDerivatives.scalar_partials(::typeof(exp), result::Symbol, args::Vector{Any}) =
    Any[Expr(:call, GlobalRef(Base, :*), 1.001, result)]
ReactiveKernelsDerivatives.scalar_partials(::typeof(LogExpFunctions.log1pexp), result::Symbol, args::Vector{Any}) =
    Any[Expr(:call, GlobalRef(Base, :*), 1.001, Expr(:call, GlobalRef(LogExpFunctions, :logistic), only(args)))]
const WRONG = [(d, prepare(gradient_of(d))) for d in D64]
for f in (exp, LogExpFunctions.log1pexp)
    Base.delete_method(which(ReactiveKernelsDerivatives.scalar_partials, (typeof(f), Symbol, Vector{Any})))
end
@testset "8. the first check sees a wrong derivative" begin
    @test !any(((d, prepared),) -> agrees_with_enzyme(d, prepared), WRONG)
end
