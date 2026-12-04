module PlatePredicateEffectsTests
using ReactiveKernels, Test, MutatingFunctions, DifferentiationInterface, Enzyme
const TRACE = Symbol[]
const FAIL_AT = Ref(0)
const CALLS = Ref(0)
function gate(s)
    push!(TRACE, :gate)
    CALLS[] += 1
    CALLS[] == FAIL_AT[] && throw(ArgumentError("second predicate call"))
    isodd(CALLS[]) && s > 0
end
function before(x,s)
    push!(TRACE, :before)
    x < 0 && throw(ArgumentError("first cell prefix"))
    x
end
row_gate(x,s) = isfinite(x) && gate(s)
@kernel arm(x,s) = begin
    shift = log(s)
    return x * shift
end
@kernel shared(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        x = before(xi,si)
        if gate(si)
            v = arm(x,si)
            x + v
        else
            -x
        end
    end
    total::Float64 = sum(cells)
end
@kernel row_dependent(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        x = before(xi,si)
        if row_gate(x,si)
            v = arm(x,si)
            x + v
        else
            -x
        end
    end
    total::Float64 = sum(cells)
end
reference(xs,s) = map(xs) do xi
    x = before(xi,s)
    gate(s) ? x + x * log(s) : -x
end
function observed(f, fail)
    empty!(TRACE); CALLS[] = 0; FAIL_AT[] = fail
    result = try
        (:value, f())
    catch e
        (:error, typeof(e), sprint(showerror,e))
    end
    (; result, trace=copy(TRACE), calls=CALLS[])
end
@testset "shared arguments do not make a predicate invariant" begin
    for spec in (shared, row_dependent), want in (:cells,:total),
            bound_rows in (false,true), n in (0,1,3), fail in (0,2)
        xs = collect(2.0:n+1)
        k = prepare(spec; have=(:xs,:scale), want,
            bound=bound_rows ? (;xs) : (;))
        expected = observed(fail) do
            ys=reference(xs,2.0)
            want == :cells ? ys : sum(ys)
        end
        actual = observed(fail) do
            bound_rows ? k(2.0) : k(xs,2.0)
        end
        @test actual == expected
    end
end
@testset "a preceding cell exception prevents the predicate call" begin
    xs = [-1.0,3.0,4.0]
    for spec in (shared,row_dependent), want in (:cells,:total), bound_rows in (false,true)
        k = prepare(spec; have=(:xs,:scale), want,
            bound=bound_rows ? (;xs) : (;))
        expected = observed(() -> reference(xs,2.0),0)
        actual = observed(0) do
            bound_rows ? k(2.0) : k(xs,2.0)
        end
        @test actual == expected
    end
end
@kernel only_shared_arm(xs::Vector{Float64}, scale::Float64, enabled::Bool) = begin
    cells = plate(xs, scale, enabled) do xi, si, on
        r = 2xi
        y = if on
            t = log(si)
            t + 1.0
        else
            -xi
        end
        r + y
    end
    total::Float64 = sum(cells)
end
@testset "held Bool and a selected arm containing only shared work" begin
    for want in (:cells,:total), n in (0,1,3), s in (-1.0,1.0), on in (false,true)
        xs=collect(1.0:n)
        k=prepare(only_shared_arm;have=(:xs,:scale,:enabled),want)
        ref = observed(0) do
            ys=[2x + (on ? log(s)+1.0 : -x) for x in xs]
            want == :cells ? ys : sum(ys)
        end
        actual=observed(() -> k(xs,s,on),0)
        @test actual == ref
    end
end
late(s::Real) = s > 0
@kernel late_plate(xs::Vector{Float64}, scale::Number) = begin
    cells = plate(xs, scale) do xi, si
        if late(si)
            v = arm(xi,si)
            xi + v
        else
            -xi
        end
    end
    total::Float64 = sum(cells)
end
const LATE = prepare(late_plate;have=(:xs,:scale),want=:cells)
@test LATE([2.0,3.0,4.0],2.0) ≈ [2.0,3.0,4.0] .* (1+log(2.0))
late(s::Float64) = gate(s)
@testset "a more specific method added after preparation" begin
    actual=observed(() -> LATE([2.0,3.0,4.0],2.0),0)
    @test actual.result == (:value,[2.0*(1+log(2.0)),-3.0,4.0*(1+log(2.0))])
    @test actual.calls == 3
    @test observed(() -> LATE([2.0,3.0,4.0],2.0),2).result[1:2] == (:error,ArgumentError)
end

# Even an effect-free predicate may return a non-Bool. Its TypeError belongs
# after the first row's earlier statements, and an empty plate must not raise it.
integer_condition(s) = 1
@kernel invalid_condition(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        x = before(xi,si)
        if integer_condition(si)
            v = arm(x,si)
            x + v
        else
            -x
        end
    end
    return cells
end
@testset "a non-Bool condition retains the first cell's exception order" begin
    k = prepare(invalid_condition)
    @test observed(() -> k(Float64[],2.0),0).result == (:value,Float64[])
    out = observed(() -> k([2.0,3.0],2.0),0)
    @test out.result[1:2] == (:error,TypeError)
    @test out.trace == [:before]
end

# A specialization first requested in an older world must not lend its proof
# to the current world, where a dependency already has another method.
world_gate(s::Real) = s > 0
world_wrapper(s) = world_gate(s)
const BEFORE_WORLD_METHOD = Base.get_world_counter()
world_gate(s::Float64) = gate(s)
@testset "condition proofs retain inference's world range" begin
    query = ReactiveKernels._plate_condition_movable
    @test Base.invoke_in_world(BEFORE_WORLD_METHOD, query, world_wrapper, 2.0)
    @test !query(world_wrapper,2.0)
end

# Both queries take a condition's operands as varargs. Julia 1.12 and later
# infer their generated bodies by the varargs layout the body declares. A
# condition of other than one operand once failed that inference ("invalid
# `given_argtypes` for `mi`"), and the query, the cell program calling it and
# its gradient then ran uninferred in the interpreter: RKPPLBench's
# low_dim_gauss_mix gradient did not finish preparing in 84 minutes (snag
# rkppl-low-dim-ga-825076ea). Each call still returned the right answer, so
# only inference shows the defect.
two_gate(a,b) = a < b
@kernel two_operand(xs::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(xs, a, b) do x, ai, bi
        if two_gate(ai,bi)
            v = arm(x,bi)
            x + v
        else
            -x
        end
    end
    total::Float64 = sum(cells)
end
@testset "inference covers condition queries of several operands" begin
    query = ReactiveKernels._plate_condition_movable
    entry = ReactiveKernels._plate_condition_at_entry_movable
    @test only(Base.return_types(query, Tuple{typeof(two_gate),Float64,Float64})) === Bool
    @test only(Base.return_types(query, Tuple{typeof(Returns(true))})) === Bool
    @test only(Base.return_types(entry, Tuple{typeof(two_gate),Tuple{Vector{Float64}},
        Tuple{Base.OneTo{Int}},Float64,Float64})) === Bool
    @test query(two_gate, 1.0, 2.0)
    k = prepare(two_operand; have=(:xs,:a,:b), want=:total)
    xs = [2.0,3.0,4.0]
    @test k(xs,1.0,2.0) ≈ sum(x -> x + x*log(2.0), xs)
    @test k(xs,2.0,1.0) ≈ -sum(xs)
    na = prepare_nonallocating(k, xs, 1.0, 2.0)
    @test only(Base.return_types(na, Tuple{Vector{Float64},Float64,Float64})) === Float64
    @test na(xs,1.0,2.0) ≈ k(xs,1.0,2.0)
    ad = prepare_ad(na, AutoEnzyme(;mode=Enzyme.Reverse), xs, 1.0, 2.0; active=:b)
    value, slope = ad_value_and_gradient(ad, xs, 1.0, 2.0)
    @test value ≈ k(xs,1.0,2.0)
    @test slope ≈ sum(xs)/2.0
end

# Ordinary reverse must differentiate the actual selected cells. The counter
# observes primal calls without introducing a derivative of the trace buffer.
const AD_CALLS = Ref(0)
ad_gate(s) = (AD_CALLS[] += 1; isodd(AD_CALLS[]) && s > 0)
@kernel differentiated(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        if ad_gate(si)
            v = arm(xi,si)
            xi + v
        else
            -xi
        end
    end
    total::Float64 = sum(cells)
end
@testset "ordinary reverse and nonallocating calls keep each predicate call" begin
    k = prepare(differentiated; have=(:xs,:scale), want=:total)
    xs = [2.0,3.0,4.0]
    ad = prepare_ad(k, AutoEnzyme(;mode=Enzyme.Reverse), xs, 2.0; active=:scale)
    AD_CALLS[] = 0
    value, slope = ad_value_and_gradient(ad, xs, 2.0)
    @test value ≈ 7.158883083359672
    @test slope ≈ 3.0
    @test AD_CALLS[] == 3
    na = prepare_nonallocating(k, xs, 2.0)
    AD_CALLS[] = 0
    @test na(xs,2.0) ≈ value
    @test AD_CALLS[] == 3
end

# A pure condition can still throw. Its exception must follow the first
# cell's input reads and earlier recipes, exactly as in scalar Julia.
@kernel throwing_after_prefix(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        x = before(xi,si)
        if sqrt(si) > 1
            v = arm(x,si)
            x + v
        else
            -x
        end
    end
    total::Float64 = sum(cells)
end
@kernel throwing_at_entry(xs, scale::Float64) = begin
    cells = plate(xs, scale) do x, s
        if sqrt(s) > 1
            v = arm(x,s)
            x + v
        else
            -x
        end
    end
    total::Float64 = sum(cells)
end
struct ObservedRows <: AbstractVector{Float64}
    values::Vector{Float64}
    fail::Bool
end
Base.size(x::ObservedRows) = size(x.values)
Base.IndexStyle(::Type{ObservedRows}) = IndexLinear()
function Base.getindex(x::ObservedRows, i::Int)
    push!(TRACE, :read)
    x.fail && throw(ArgumentError("first input read"))
    x.values[i]
end
sqrt_condition(s) = sqrt(s) > 1
struct CheckedRows <: AbstractVector{Float64} end
Base.size(::CheckedRows) = (2,)
Base.IndexStyle(::Type{CheckedRows}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(::CheckedRows, i::Int)
    @boundscheck throw(ArgumentError("checked input read"))
    2.0
end
@testset "first-read proof follows concrete reads without executing them" begin
    query = ReactiveKernels._plate_condition_at_entry_movable
    values = [2.0,3.0]
    # Forced bounds checks retain a possibly throwing read in the inferred
    # prefix, so that process must conservatively keep the per-cell condition.
    unchecked = Base.JLOptions().check_bounds != 1
    @test query(sqrt_condition, (values,), axes(values), 4.0) == unchecked
    @test query(sqrt_condition, (Base.Broadcast.preprocess(nothing, values),),
                axes(values), 4.0) == unchecked
    checked = CheckedRows()
    @test !query(sqrt_condition, (checked,), axes(checked), 4.0) || unchecked
    empty!(TRACE)
    @test !query(sqrt_condition, (ObservedRows(values,true),), axes(values), 4.0)
    @test isempty(TRACE)
end

struct RevisedRows <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(x::RevisedRows) = size(x.values)
Base.IndexStyle(::Type{RevisedRows}) = IndexLinear()
Base.getindex(x::RevisedRows, i::Integer) = 2.0
const REVISED_ROWS = RevisedRows([2.0,3.0])
const BEFORE_READ_METHOD = Base.get_world_counter()
@test ReactiveKernels._plate_condition_at_entry_movable(
    sqrt_condition, (REVISED_ROWS,), axes(REVISED_ROWS), 4.0)
function Base.getindex(x::RevisedRows, i::Int)
    push!(TRACE, :read)
    x.values[i]
end
@testset "first-read proofs retain method dependencies and their world" begin
    query = ReactiveKernels._plate_condition_at_entry_movable
    @test !query(sqrt_condition, (REVISED_ROWS,), axes(REVISED_ROWS), 4.0)
    @test Base.invoke_in_world(BEFORE_READ_METHOD, query,
        sqrt_condition, (REVISED_ROWS,), axes(REVISED_ROWS), 4.0)
    @test !query(sqrt_condition, (REVISED_ROWS,), axes(REVISED_ROWS), 4.0)
end
@testset "a throwing pure condition preserves preceding observations" begin
    for want in (:cells,:total), values in (Float64[],[-1.0],[2.0,3.0]),
            s in (-1.0,4.0)
        k = prepare(throwing_after_prefix; have=(:xs,:scale), want)
        expected = observed(0) do
            ys = map(values) do xi
                x = before(xi,s)
                sqrt(s) > 1 ? x + x*log(s) : -x
            end
            want == :cells ? ys : sum(ys)
        end
        @test observed(() -> k(values,s),0) == expected
        k = prepare(throwing_at_entry; have=(:xs,:scale), want)
        for fail in (false,true)
            rows = ObservedRows(values,fail)
            expected = observed(0) do
                ys = map(eachindex(rows)) do i
                    x = rows[i]
                    sqrt(s) > 1 ? x + x*log(s) : -x
                end
                want == :cells ? ys : sum(ys)
            end
            @test observed(() -> k(rows,s),0) == expected
        end
    end
end
end
