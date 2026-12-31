using ReactiveKernels, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

# A method that only passes its arguments on is compiled for any `Function`, and with a
# plain `args...` for any arguments. A call of it that is not inlined then found the
# program at run time: 112 to 928 bytes in each call of the kernels below on Julia 1.12.

@kernel es_number(f, a::Float64) = begin
    b::Float64 = f(a) + 1.0
end
@kernel es_default(f, a::Float64, c::Float64 = 1.0) = begin
    b::Float64 = f(a) + c
end
@kernel es_keyword(f, a::Float64; c::Float64 = 1.0) = begin
    b::Float64 = f(a) + c
end
@kernel es_two(f, a::Float64) = begin
    b::Float64 = f(a) + 1.0
    d::Float64 = 2.0 * b
end
@kernel es_numbers_only(c::Float64, a::Float64) = begin
    b::Float64 = c * a + 1.0
end
@kernel es_array(f, x::Vector{Float64}) = begin
    y::Vector{Float64} = f.(x)
end
@kernel es_loss(f, x::Vector{Float64}) = begin
    l::Float64 = f(x[1]) + x[2]
end

# Written out rather than with `args...`, which would itself be compiled for any `Function`.
# The program comes as an argument: Julia copies a large one read from a struct's field.
function es_inlined(k::K, f::F, a::A) where {K,F,A}
    before, after = Ref{Int64}(0), Ref{Int64}(0)
    # The first round can still compile.
    for _ in 1:2
        Base.gc_bytes(before)
        result = @inline k(f, a)
        Base.gc_bytes(after)
        Base.donotdelete(result)
    end
    after[] - before[]
end
function es_apart(k::K, f::F, a::A) where {K,F,A}
    before, after = Ref{Int64}(0), Ref{Int64}(0)
    # The first round can still compile.
    for _ in 1:2
        Base.gc_bytes(before)
        result = @noinline k(f, a)
        Base.gc_bytes(after)
        Base.donotdelete(result)
    end
    after[] - before[]
end
function es_inlined(k::K, d::D, f::F, a::A) where {K,D,F,A}
    before, after = Ref{Int64}(0), Ref{Int64}(0)
    # The first round can still compile.
    for _ in 1:2
        Base.gc_bytes(before)
        result = @inline k(d, f, a)
        Base.gc_bytes(after)
        Base.donotdelete(result)
    end
    after[] - before[]
end
function es_apart(k::K, d::D, f::F, a::A) where {K,D,F,A}
    before, after = Ref{Int64}(0), Ref{Int64}(0)
    # The first round can still compile.
    for _ in 1:2
        Base.gc_bytes(before)
        result = @noinline k(d, f, a)
        Base.gc_bytes(after)
        Base.donotdelete(result)
    end
    after[] - before[]
end
# The header of a returned array on Julia 1.12, which an inlined call drops if its result
# is unused.
const ES_HEADER = 32

function es_keyword_apart(k::K, f::F, a::A) where {K,F,A}
    before, after = Ref{Int64}(0), Ref{Int64}(0)
    for _ in 1:2
        Base.gc_bytes(before)
        result = @noinline k(f, a; c = 2.0)
        Base.gc_bytes(after)
        Base.donotdelete(result)
    end
    after[] - before[]
end

@testset "a call that is not inlined allocates no more than an inlined one" begin
    number = prepare(es_number; have = (:f, :a), want = :b)
    default = prepare(es_default)
    shaped = prepare(es_number; have = (:f, :a), want = (; r = :b))
    helper = compile_helper(:(es_helper(f, a; c = 1.0) = f(a) + c); mod = @__MODULE__)
    @testset "$name" for (name, kernel) in (
            "prepare" => number, "a default argument" => default,
            "results as a named tuple" => shaped, "compile_helper" => helper)
        for f in (sin, cos)
            result = kernel(f, 0.3)
            @test (result isa NamedTuple ? result.r : result) == f(0.3) + 1.0
            @test es_apart(kernel, f, 0.3) == 0
        end
    end
    @testset "a keyword, $name" for (name, kernel) in ("prepare" => prepare(es_keyword), "compile_helper" => helper)
        @test kernel(sin, 0.3; c = 2.0) == sin(0.3) + 2.0
        @test es_keyword_apart(kernel, sin, 0.3) == 0
    end
    two = prepare(es_two; have = (:f, :a), want = (:b, :d))
    @test two(sin, 0.3) == (sin(0.3) + 1.0, 2.0 * (sin(0.3) + 1.0))
    @test es_apart(two, sin, 0.3) == 0

    x = [1.0, 2.0, 3.0, 4.0]
    batches = (
        "replica" => spec -> replica(prepare(spec); batched = (:a,)),
        "prepare_batched" => spec -> prepare_batched(spec; have = inputs(spec), batched = (:a,)),
        "prepare_batched, reuse" =>
            spec -> prepare_batched(spec; have = inputs(spec), batched = (:a,), reuse = true))
    @testset "$name, $first_argument" for (name, make) in batches,
            (spec, first_argument, expected) in (
                (es_number, sin, sin.(x) .+ 1.0), (es_numbers_only, 0.7, 0.7 .* x .+ 1.0))
        kernel = make(spec)
        @test kernel(first_argument, x) == expected
        @test es_apart(kernel, first_argument, x) <= es_inlined(kernel, first_argument, x) + ES_HEADER
    end

    write = prepare_into(prepare(es_array; have = (:f, :x), want = :y))
    destination = zeros(4)
    write(destination, sin, x)
    @test destination == sin.(x)
    @test es_apart(write, destination, sin, x) <= es_inlined(write, destination, sin, x) + ES_HEADER
end

@testset "a gradient call that is not inlined allocates no more than an inlined one" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [1.0, 2.0, 3.0, 4.0]
    slope = [cos(1.0), 1.0, 0.0, 0.0]
    prepared = prepare_ad(prepare(es_loss; have = (:f, :x), want = :l), backend, sin, x; active = :x)
    @test ad_gradient(prepared, sin, x) ≈ slope
    @test last(ad_value_and_gradient(prepared, sin, x)) ≈ slope
    for entry in (ad_gradient, ad_value_and_gradient)
        @test es_apart(entry, prepared, sin, x) <= es_inlined(entry, prepared, sin, x) + ES_HEADER
    end
    kernel = ad_value_and_gradient_kernel(es_loss, backend; active = :x, want = :l)
    @test last(kernel(sin, x)) ≈ slope
    @test es_apart(kernel, sin, x) <= es_inlined(kernel, sin, x) + ES_HEADER
end

@testset "each entry point is compiled for the arguments of a call" begin
    for signature in ReactiveKernels._entry_signatures()
        method = which(signature)
        rest = last(Base.unwrap_unionall(method.sig).parameters)
        # `Vararg{Any,N}`: without `N` a call is compiled for any arguments.
        @test rest isa Core.TypeofVararg && isdefined(rest, :N)
        @test all(entry -> entry.called == 0xff, ReactiveKernels._entry_methods(signature))
    end
end
