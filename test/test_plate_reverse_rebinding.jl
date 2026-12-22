module PlateReverseRebindingTests
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
import Enzyme
const RK = ReactiveKernels
const backend = AutoEnzyme(; mode = Enzyme.Reverse)

@kernel split_rows(y::Vector{Float64}, x::Vector{Float64}, a::Float64) = begin
    terms = plate(y, x) do yi, xi
        term::Float64 = yi > 0 ? yi * (a + xi) - exp(a + xi) : -exp(a - xi)
        term
    end
    total::Float64 = sum(terms)
    return total
end

slots(ad) = [slot for table in RK._ad_owned_storage(ad) if table isa Tuple
             for slot in table if slot isa RK._PlateTapeSlot]

@testset "checked signatures belong to this binding" begin
    schedules = DataType[Tuple{typeof(sin),Tuple{Float64}}, Tuple{typeof(cos),Tuple{Int}}]
    @test RK._pr_schedule_matches(schedules, sin, (0.5,))
    @test RK._pr_schedule_matches(schedules, cos, (1,))
    @test !RK._pr_schedule_matches(schedules, cos, (0.5,))
    @test !RK._pr_schedule_matches(DataType[], sin, (0.5,))

    # Refusing the last checked site disables its guard but preserves the
    # program and leaves the original set of checks alone.
    mark = RK._PlateRuleMark(3)
    allowed = Dict{Int,Type}(3 => first(schedules))
    sites = RK._PRSites([mark], allowed, nothing, [schedules])
    retry = RK._pr_checking_sites(() -> RK._pr_mark_declined!(mark), sites)
    @test retry == Dict(3 => Union{})
    @test allowed[3] === first(schedules)
end

@testset "one gradient type across empty, one-sided and mixed bindings" begin
    # The keyword's scope has ended when the non-allocating kernel and its
    # gradient are built. Each binding still has its own data and tapes.
    for mode in (:vector, true)
        prepared = map((Float64[], [1.0], [0.0], [1.0, 0.0], repeat([0.0, 2.0], 80))) do y
            x = [0.2 * sin(i) for i in eachindex(y)]
            k = prepare(split_rows; bound = (; y, x), branch_arms = :all)
            n = prepare_nonallocating(k, 0.3)
            ad = with_plate_reverse(() -> prepare_ad(n, backend, 0.3; active = :a), mode)
            ordinary = with_plate_reverse(() -> prepare_ad(n, backend, 0.3; active = :a), false)
            for a in (0.3, -0.5)
                expected = sum((yi > 0 ? yi * (a + xi) - exp(a + xi) : -exp(a - xi)
                                for (yi, xi) in zip(y, x)); init = 0.0)
                value, g = ad_value_and_gradient(ad, a)
                ref, dg = ad_value_and_gradient(ordinary, a)
                @test value ≈ expected
                @test value ≈ ref
                @test g ≈ dg
            end
            ad
        end
        @test allequal(typeof.(prepared))
        # A checked sweep must still run. With forced bounds checks the
        # compiler can decline vectorization of exp on this machine.
        if mode === true || Base.JLOptions().check_bounds != 1
            @test !isempty(slots(last(prepared)))
            @test any(s -> !isempty(s.tape), slots(last(prepared)))
        end
        @test all(s -> isempty(s.tape), slots(first(prepared)))
    end
end

@kernel live_rows(x::Vector{Float64}, a::Float64) = begin
    terms = plate(x) do xi
        exp(a + xi)
    end
    total::Float64 = sum(terms)
    return total
end

@testset "a later call cannot enter a schedule the exemplar skipped" begin
    k = prepare(live_rows; have = (:x, :a), want = :total, branch_arms = :all)
    x = [0.2, -0.4, 0.6]
    at(xs) = with_plate_reverse(true) do
        n = prepare_nonallocating(k, xs, 0.3)
        prepare_ad(n, backend, xs, 0.3; active = :a)
    end
    empty, full = at(Float64[]), at(x)
    @test typeof(empty) === typeof(full)
    for ad in (empty, full)
        for xs in (x, Float64[], reverse(x))
            v, g = ad_value_and_gradient(ad, xs, 0.1)
            @test v ≈ sum(exp, 0.1 .+ xs; init = 0.0)
            @test g ≈ v
        end
    end
    @test all(s -> isempty(s.tape), slots(empty))
    @test any(s -> !isempty(s.tape), slots(full))
end
end
