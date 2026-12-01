using Distributions, ReactiveKernels, ReactiveKernelsPPL, Test

# These checks cover a fixed bound scale in an unwrapped Gaussian RHS.
# Sampled-invalid scales and opaque runtime constructor domains retain their
# existing behavior and are separate diagnostics, not established by this
# binding proof. Live empty locations below also rebind nonempty, where an
# invalid fixed scale must be refused rather than hidden by the earlier bind.

_gcd_rhs(kind) = kind === :scalar ? :(Normal(0, s)) :
    kind === :dotted_scalar ? :(Normal.(0, s)) :
    kind === :dotted_empty ? :(Normal.(m, s)) : :(Normal.(a .+ m, s))
function _gcd_program(scope, kind; selected = true)
    law = _gcd_rhs(kind)
    statement = if scope === :cell
        :(@plate for i in eachindex(t)
            y[i] .~ $law
        end)
    elseif selected
        :(y[1:0] .~ $law)
    else
        :(y .~ $law)
    end
    return Expr(:block, :(a ~ Normal(0, 1)), statement)
end
_gcd_law(kind, m, s, a) = kind === :scalar ? Normal(0, s) :
    kind === :dotted_scalar ? Normal.(0, s) :
    kind === :dotted_empty ? Normal.(m, s) : Normal.(a .+ m, s)
# Keep RHS construction separate from the observation broadcast, matching
# the census oracle's dottilde(lhs,rhs) boundary.
_gcd_score(y, law) = sum(logpdf.(law, y); init = 0.0)

@testset "bound Gaussian constructors have their own broadcast domain" begin
    u = [0.2]
    for scope in (:cell, :top), kind in (:scalar, :dotted_scalar, :dotted_empty, :live_empty),
            scale in (-1.0, 1.0)
        data = (; t = zeros(1), m = Float64[], s = scale,
            y = scope === :cell ? [Float64[]] : [0.2, 0.4])
        saved = deepcopy(data)
        plan = lower_rkppl(_gcd_program(scope, kind), keys(data); conditioned = (:y,), mod = @__MODULE__)
        if scale < 0 && kind in (:scalar, :dotted_scalar)
            @test_throws DomainError _gcd_law(kind, data.m, data.s, only(u))
            @test_throws ContractValidationError bind_data(plan, data)
        else
            law = _gcd_law(kind, data.m, data.s, only(u))
            native = _gcd_score(Float64[], law)
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            @test native == 0.0
            @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) == native
        end
        @test isequal(data, saved)
    end
end

@testset "Gaussian constructor domains rebind empty and nonempty inputs" begin
    u = [0.2]
    for scope in (:cell, :top), kind in (:dotted_empty, :live_empty)
        dataset(m, s) = (; t = zeros(1), m, s,
            y = scope === :cell ? [0.1 .+ m] : 0.1 .+ m)
        seed = dataset(Float64[], -1.0)
        plan = lower_rkppl(_gcd_program(scope, kind; selected = false), keys(seed);
            conditioned = (:y,), mod = @__MODULE__)
        first_bound = bind_data(plan, seed)
        built = build_kernel(first_bound)
        programs = Expr[]
        for data in (seed, dataset([0.1, -0.2], 1.2),
                dataset(Float64[], 1.2), dataset(collect(range(-0.4, 0.7; length = 7)), 0.8))
            saved = deepcopy(data)
            bound = bind_data(plan, data)
            law = _gcd_law(kind, data.m, data.s, only(u))
            native = _gcd_score(scope === :cell ? only(data.y) : data.y, law)
            @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈ native
            @test isequal(data, saved)
            push!(programs, Base.remove_linenums!(kernel_expr(bound, built.layout)))
        end
        @test all(==(first(programs)), programs)
        invalid = dataset([0.1, -0.2], -1.0)
        @test_throws DomainError _gcd_law(kind, invalid.m, invalid.s, only(u))
        @test_throws ContractValidationError bind_data(plan, invalid)
    end
end
