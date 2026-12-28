using DifferentiationInterface, ReactiveKernels, Test
import Enzyme

# A prepared derivative takes its arguments as `args...`. Julia compiles a call
# it does not inline for such a method with unknown argument types, unless the
# signature counts them: every call then made its result by run-time dispatch,
# 624 bytes and a quarter of a microsecond for `ad_value_and_gradient` of a
# scalar (`@allocated` on Julia 1.12 and later makes such a call). So every
# compiled form knows its argument types, and a derivative that needs no memory
# when it is inlined needs none otherwise.
module NotInlinedCalls
using ReactiveKernels
@kernel cubic(v::Float64, x::Vector{Float64}, a::Float64, b::Float64) = begin
    s::Float64 = sum(x) * v^3 + a * v + b
end
@kernel squares(q::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    s::Float64 = a * sum(q .* q .* x) + b
end
@kernel parts(q::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    terms::Vector{Float64} = q .* q .* x
    s::Float64 = a * sum(terms) + b
end

apart(f::F, args::Vararg{Any,N}) where {F,N} = @noinline f(args...)
inlined(f::F, args::Vararg{Any,N}) where {F,N} = @inline f(args...)
@noinline repeated(call::C, f::F, n, args::Vararg{Any,N}) where {C,F,N} =
    (for _ in 1:n; call(f, args...); end)
function bytes(call::C, f::F, args::Vararg{Any,N}) where {C,F,N}
    repeated(call, f, 1, args...)
    before = Base.gc_bytes()
    repeated(call, f, 10, args...)
    return Base.gc_bytes() - before
end
counted(T) = !Base.isvarargtype(last(Base.unwrap_unionall(T).parameters))
# The forms compiled for this preparation, not those of earlier tests.
compiled(f, args) = [mi.specTypes for mi in Base.specializations(which(f, typeof(args)))
    if mi !== nothing && Base.unwrap_unionall(mi.specTypes).parameters[2] === typeof(args[1])]
end

@testset "a derivative call that is not inlined knows its argument types" begin
    calls = NotInlinedCalls
    reverse, forward = AutoEnzyme(mode = Enzyme.Reverse), AutoEnzyme(mode = Enzyme.Forward)
    scalar = (1.0, [1.0, 2.0, 3.0], 0.3, 2.0)
    vector = ([0.5, -0.2, 0.1], [1.0, 2.0, 3.0], 0.3, 2.0)
    cubic, squares = prepare(calls.cubic; want = :s), prepare(calls.squares; want = :s)
    gradient = prepare_ad(cubic, reverse, scalar...; active = :v)
    into = prepare_ad(squares, reverse, vector...; active = :q)
    pullback = prepare_ad_pullback(cubic, reverse, 1.0, scalar...; active = :v)
    pushforward = prepare_ad_pushforward(cubic, forward, (1.0,), scalar...; active = :v)
    # Prepared from the kernel by name, with retained values, for forward batches, to accumulate.
    named = prepare_ad(calls.squares, reverse, vector...; active = :q, want = :s)
    retaining = prepare_ad(calls.parts, reverse, vector...; active = :q, want = :s, retain = (:terms,))
    batch = prepare_ad(squares, AutoEnzyme(), vector...; active = :q, native_forward_batch = true)
    @test !(batch isa PreparedADKernel)
    accumulator = prepare_ad_accumulator(squares, reverse, vector...; active = :q, directional = :q, order = 0)
    @test ad_value_and_gradient(gradient, scalar...) == (8.3, 18.3)
    for prepared in (into, named, retaining, batch)
        value, slopes = ad_value_and_gradient(prepared, vector...)
        @test value ≈ 2.108 && slopes ≈ [0.3, -0.24, 0.18]
    end
    for (f, args) in (
            (ad_gradient, (gradient, scalar...)),
            (ad_value_and_gradient, (gradient, scalar...)),
            (ad_value_and_gradient!, (into, zeros(3), vector...)),
            (ad_value_and_gradient!, (named, zeros(3), vector...)),
            (ad_value_gradient_and_retained, (retaining, vector...)),
            (ad_value_gradient_and_retained!, (retaining, zeros(3), vector...)),
            (ad_gradient, (batch, vector...)),
            (ad_value_and_gradient, (batch, vector...)),
            (ad_value_and_gradient!, (batch, zeros(3), vector...)),
            (ad_accumulator_storage, (accumulator, vector...)),
            (ad_accumulate!, (accumulator, ad_accumulator_storage(accumulator, vector...), nothing, 0.5, vector...)),
            (ad_pullback, (pullback, 1.0, scalar...)),
            (ad_value_and_pullback, (pullback, 1.0, scalar...)),
            (ad_pushforward, (pushforward, (1.0,), scalar...)),
            (ad_value_and_pushforward, (pushforward, (1.0,), scalar...)))
        @testset "$f of $(nameof(typeof(first(args))))" begin
            memory = calls.bytes(calls.inlined, f, args...)
            apart = calls.bytes(calls.apart, f, args...)
            forms = calls.compiled(f, args)
            @test !isempty(forms)
            @test all(calls.counted, forms)
            memory == 0 && @test apart == 0
        end
    end
end
