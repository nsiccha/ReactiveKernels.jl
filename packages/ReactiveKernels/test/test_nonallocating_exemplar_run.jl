using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "thread_repair_warning.jl"))
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

# `prepare_ad` evaluates a non-allocating kernel once at its exemplars and reads
# the types, sizes and folded values its steps leave in their slots
# (`_ad_exemplar_run!`). The interpreter runs the steps that fill a slot, and
# what it calls is compiled apart from the kernel's own calls. The run has to
# leave exactly what a first call leaves, and it must not compile a step's refill
# of an existing buffer, which only a later call needs.
module ExemplarRunFixture
using ReactiveKernels, LinearAlgebra
shifted(x, s) = x .+ s
const EVALUATED = Ref(0)
counted(x) = (EVALUATED[] += 1; 2 .* x)

@kernel steps(x::Vector{Float64}, A::Matrix{Float64}, idx::Vector{Int}, y::Vector{Float64}) = begin
    u = A * x
    v = shifted(u, x[1])
    w = tanh.(v) .* u
    e = w[idx]
    total::Float64 = sum(abs2.(e .- y)) + sum(v)
end
@kernel factored(x::Vector{Float64}, S::Matrix{Float64}, y::Vector{Float64}) = begin
    C = exp(x[1]) .* S
    F = cholesky(Symmetric(C))
    z = F.L \ y
    total::Float64 = sum(abs2.(z)) + logdet(F)
end
@kernel scalar_cells(x::Vector{Float64}, y::Vector{Float64}) = begin
    q = plate(y) do yi
        cell::Float64 = sin(x[1] * yi) + x[2]
        cell
    end
    r = q .* y
    total::Float64 = sum(q) + sum(r) * sum(r .+ q)
end
# A plate beside a step with a slot of its own, read twice. Only the test of a
# renewal reads `beside`, so no other call compiles its step.
beside(v, s) = v - s
@kernel cells_and_step(x::Vector{Float64}, y::Vector{Float64}) = begin
    q = plate(y) do yi
        cell::Float64 = sin(x[1] * yi) + x[2]
        cell
    end
    v = beside.(y, x[1])
    total::Float64 = sum(q) + sum(abs2.(v)) + x[2] * sum(v)
end
@kernel array_cells(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        a = x[1] .* row
        sin.(a) .+ cos.(x[2] .* a)
    end
    total::Float64 = sum(map(sum, cells))
end
@kernel branches(x::Vector{Float64}, y::Vector{Float64}, flag::Float64) = begin
    total::Float64 = flag > 0 ? sum(abs2.(counted(y) .* x[1])) : sum(shifted(y, x[2]))
end
# Distinct broadcast functions make the two sizing loops identifiable.
leftcell(v, s) = v + s
rightcell(v, s) = tanh(v - s)
@kernel choices(x::Vector{Float64}, y::Vector{Float64}, flag::Float64) = begin
    v = flag > 0 ? leftcell.(y, x[1]) : rightcell.(y, x[2])
    total::Float64 = sum(abs2.(v)) + sum(v)
end
@kernel logarithms(x::Vector{Float64}, y::Vector{Float64}) = begin
    a = x[1] .* y
    b = log.(a)
    total::Float64 = sum(b .* a)
end
# A loop whose steps fill slots, and one that only the value needs.
@kernel scanned(x::Vector{Float64}, y::Vector{Float64}) = begin
    m = x[1] .* y
    e = scan(m; init = 0.0) do last, mi
        next = 0.4 * last + tanh(mi)
        (next, next)
    end
    r = e .- m
    total::Float64 = sum(abs2.(r)) + sum(e)
end
# A loop in an expression, between steps with slots.
@kernel summed(x::Vector{Float64}, y::Vector{Float64}) = begin
    v = tanh.(x[1] .* y)
    s::Float64 = sum(v[t] * y[t] for t in 1:length(y))
    w = v .* s
    total::Float64 = sum(abs2.(w)) + x[2] * s
end
# The last step's result has no slot, and no step with one reads it.
@kernel valued(x::Vector{Float64}, y::Vector{Float64}) = begin
    v = x[1] .* y
    s::Float64 = sum(v)
    total::Float64 = valued_cost(s) + s
end
const VALUED = Ref(0)
valued_cost(s) = (VALUED[] += 1; s < 0 ? throw(DomainError(s)) : sqrt(s))
# Read by the last testset alone, so no other call compiles its step.
only_here(x, s) = x + s
@kernel once(x::Vector{Float64}, y::Vector{Float64}) = begin
    v = only_here.(y, x[1])
    total::Float64 = sum(abs2.(v)) + x[2] * sum(v)
end
end

const ER = ExemplarRunFixture
const ER_RK = ReactiveKernels
const ER_EXT = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
const ER_X = [0.7, -0.3]
const ER_Y = collect(range(-1.0; step = 0.3, length = 9))
const ER_ROWS = [collect(range(0.1 * i; step = 0.2, length = n)) for (i, n) in enumerate((3, 5, 3, 0))]
const ER_CASES = (
    (ER.steps, (:x, :A, :idx, :y), (ER_X, [cos(i * j) for i in 1:6, j in 1:2], [mod1(5i, 6) for i in 1:9], ER_Y)),
    (ER.factored, (:x, :S, :y), (ER_X, [i == j ? 3.0 : 1 / (i + j) for i in 1:9, j in 1:9], ER_Y)),
    (ER.scalar_cells, (:x, :y), (ER_X, ER_Y)),
    (ER.array_cells, (:x, :rows), (ER_X, ER_ROWS)),
    (ER.branches, (:x, :y, :flag), (ER_X, ER_Y, 1.0)),
    (ER.branches, (:x, :y, :flag), (ER_X, ER_Y, -1.0)),
    (ER.scanned, (:x, :y), (ER_X, ER_Y)),
    (ER.summed, (:x, :y), (ER_X, ER_Y)),
    (ER.valued, (:x, :y), (ER_X, abs.(ER_Y))))

er_prepare(kernel, have, args) =
    prepare_nonallocating(prepare(kernel; have, want = :total), args...)
# The first difference between two tables of slots, with where it is, or
# `nothing`. A nested plate's slot is compared by its rows, tables and shapes.
er_differs(a, b, at = "") =
    typeof(a) === typeof(b) && isequal(a, b) ? nothing : (at, a, b)
function er_differs(a::Union{Tuple,Array}, b::Union{Tuple,Array}, at = "")
    typeof(a) === typeof(b) && size(collect(a)) == size(collect(b)) || return (at, a, b)
    for i in eachindex(a)
        found = er_differs(a[i], b[i], "$at[$i]")
        found === nothing || return found
    end
    nothing
end
er_differs(a::Base.RefValue, b::Base.RefValue, at = "") =
    typeof(a) === typeof(b) ? er_differs(a[], b[], at) : (at, a, b)
er_differs(a::ER_RK._NonallocTables, b::ER_RK._NonallocTables, at = "") =
    er_differs(a.caches, b.caches, at)
# The other half of `factors` is not part of a factorization. On Julia 1.12,
# `cholesky` leaves it as the memory was.
er_differs(a::ER.Cholesky, b::ER.Cholesky, at = "") =
    er_differs((a.uplo, a.info, er_half(a)), (b.uplo, b.info, er_half(b)), at)
er_half(F) = F.uplo == 'U' ? ER.triu(F.factors) : ER.tril(F.factors)
er_differs(a::ER_EXT._NestedPlateCache, b::ER_EXT._NestedPlateCache, at = "") =
    typeof(a) === typeof(b) ? er_differs((a.result, a.tables, a.shapes),
                                         (b.result, b.tables, b.shapes), at * " plate") : (at, a, b)
er_slots(k) = getfield(k, :caches)

# The specializations of `f` with native code. Inference alone also leaves
# entries in `Base.specializations`.
function er_native(f)
    found = Set{Core.MethodInstance}()
    for m in methods(f), mi in Base.specializations(m)
        mi === nothing && continue
        isdefined(mi, :cache) || continue
        code = mi.cache
        while true
            if code.invoke != C_NULL
                push!(found, mi)
                break
            end
            isdefined(code, :next) || break
            code = code.next
        end
    end
    found
end
er_compiled(f, op) = any(mi -> occursin(string(nameof(op)), string(mi.specTypes)), er_native(f))

# Run before the other tests so no earlier run has compiled this renewal.
@testset "renewing at another plate length reuses the sizing code" begin
    have = (:x, :y)
    args = (ER_X, ER_Y)
    k = ER_RK._ad_na_ordered(er_prepare(ER.cells_and_step, have, args))
    sizing = ER_RK._ADExemplarRun
    before = er_native(sizing.run)      # what package images hold
    # Preparation asks for a record. A renewal uses the same body without it.
    ER_RK._ad_exemplar_run!(k, args, ER_RK._PRPlateRecord())
    body = ER_RK._ad_exemplar_body(k)
    @test !body.compiled
    steps = er_native(sizing.fresh!)
    @test er_compiled(sizing.fresh!, ER.beside)
    longer = (ER_X, repeat(ER_Y, 3))
    ER_RK._ad_exemplar_run!(k, longer)
    @test ER_RK._ad_exemplar_body(k) === body
    @test er_native(sizing.run) == before
    @test er_native(sizing.fresh!) == steps
    called = ER_RK._ad_na_ordered(er_prepare(ER.cells_and_step, have, longer))
    called(longer...)
    @test er_differs(er_slots(k), er_slots(called)) === nothing
end

@testset "a sizing run does not compute what only the value needs" begin
    y = abs.(ER_Y) .+ 0.1
    k = ER_RK._ad_na_ordered(er_prepare(ER.valued, (:x, :y), (ER_X, y)))
    ER.VALUED[] = 0
    ER_RK._ad_exemplar_run!(k, (ER_X, y))
    @test ER.VALUED[] == 0
    # So a value that throws there leaves no step without its buffer, and
    # preparation has nothing to warn of. (At `:all` it also checks the
    # derivative, which evaluates the value.)
    logs, ad = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
        prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), -ER_X, y; active = :x, type_stability_level = :rk)
    end
    @test isempty(filter(!asks_for_thread_repair, logs))
    @test count(asks_for_thread_repair, logs) <= Int(MAY_ASK_FOR_THREAD_REPAIR)
    value, g = ad_value_and_gradient(ad, ER_X, y)
    s = ER_X[1] * sum(y)
    @test value ≈ sqrt(s) + s
    @test g ≈ [sum(y) * (1 / (2sqrt(s)) + 1), 0.0]
    @test_throws DomainError ad_value_and_gradient(ad, -ER_X, y)
end

@testset "a sizing run ends where the kernel returns early" begin
    slot, apply = ER_RK._CACHES_ARG, ER_RK._CACHE_APPLY_ARG
    ast = :(function ($slot, $apply, x)
        lane = $slot[1]
        if x < 0
            return sqrt(x)
        end
        y = $apply(lane, abs, x)
        z = sqrt(y)
        return z
    end)
    sizing = Core.eval(ER, ER_RK._ad_sizing_program(ast))
    steps = Any[]
    note(lane, op, args...) = (push!(steps, args); op(args...))
    # The value asked for at the end is not computed, nor the one returned early.
    Base.invokelatest(sizing, Any[Ref{Any}()], note, 4.0)
    @test steps == [(4.0,)]
    Base.invokelatest(sizing, Any[Ref{Any}()], note, -4.0)
    @test steps == [(4.0,)]
end

@testset "an exemplar run leaves what a first call leaves, inputs $have" for
        (kernel, have, args) in ER_CASES
    called = ER_RK._ad_na_ordered(er_prepare(kernel, have, args))
    run = ER_RK._ad_na_ordered(er_prepare(kernel, have, args))
    value = called(args...)
    @test ER_RK._ad_exemplar_run!(run, args) === nothing
    @test !ER_RK._ad_exemplar_body(run).compiled
    @test any(slot -> slot isa Base.RefValue, er_slots(run))
    @test er_differs(er_slots(run), er_slots(called)) === nothing
    # The kernel's own calls go on from there, as after a first call.
    @test isequal(run(args...), value)
    @test isequal(called(args...), value)
    @test er_differs(er_slots(run), er_slots(called)) === nothing
end

@testset "a branch that is not taken is not evaluated" begin
    k = er_prepare(ER.branches, (:x, :y, :flag), (ER_X, ER_Y, 1.0))
    ER.EVALUATED[] = 0
    ER_RK._ad_exemplar_run!(ER_RK._ad_na_ordered(k), (ER_X, ER_Y, -1.0))
    @test ER.EVALUATED[] == 0
    ER_RK._ad_exemplar_run!(ER_RK._ad_na_ordered(k), (ER_X, ER_Y, 1.0))
    @test ER.EVALUATED[] == 1
end

@testset "only a reached arm compiles its sizing loop" begin
    args = (ER_X, ER_Y, 1.0)
    k = ER_RK._ad_na_ordered(er_prepare(ER.choices, (:x, :y, :flag), args))
    fresh! = ER_RK._ADExemplarRun.fresh!
    ER_RK._ad_exemplar_run!(k, args)
    @test er_compiled(fresh!, ER.leftcell)
    @test !er_compiled(fresh!, ER.rightcell)
    ER_RK._ad_exemplar_run!(k, (ER_X, ER_Y, -1.0))
    @test er_compiled(fresh!, ER.rightcell)
    called = ER_RK._ad_na_ordered(er_prepare(ER.choices, (:x, :y, :flag), args))
    called(args...)
    called(ER_X, ER_Y, -1.0)
    @test er_differs(er_slots(k), er_slots(called)) === nothing
end

@testset "a filled slot takes a new result" begin
    kernel, have, args = first(ER_CASES)
    k = ER_RK._ad_na_ordered(er_prepare(kernel, have, args))
    k(args...)
    before = [slot[] for slot in er_slots(k) if slot isa Base.RefValue && slot[] isa Array]
    kept = deepcopy(before)
    ER_RK._ad_exemplar_run!(k, (2 .* ER_X, args[2:end]...))
    after = [slot[] for slot in er_slots(k) if slot isa Base.RefValue && slot[] isa Array]
    @test !isempty(before)
    @test before == kept
    @test !any(map(===, before, after))
end

@testset "the kernel's argument checks" begin
    kernel, have, args = ER_CASES[3]
    k = er_prepare(kernel, have, args)
    for wrong in ((ER_X, Float32.(ER_Y)), (ER_X,))
        expected = try k(wrong...) catch err; err end
        @test expected isa Exception
        @test_throws typeof(expected) ER_RK._ad_exemplar_run!(k, wrong)
    end
end

@testset "an exemplar that throws warns before the first gradient call" begin
    y = abs.(ER_Y) .+ 0.1
    k = er_prepare(ER.logarithms, (:x, :y), (-ER_X, y))
    ad = @test_logs (:warn, r"Non-allocating AD preparation evaluates the program once") match_mode = :any prepare_ad(
        k, AutoEnzyme(mode = Enzyme.Reverse), -ER_X, y; active = :x)
    if NEW_ARRAY_REFUSED
        # A failed log left an empty slot. On Julia 1.12, registered
        # Enzyme 0.13.240 gave -5.928 for +3.890 on the first valid call.
        check_new_array_refusal(() -> ad_value_and_gradient(ad, ER_X, y), (0,), size(y))
        # With a filled slot, both the gradient and the domain check work.
        ad = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), ER_X, y; active = :x)
    end
    value, g = ad_value_and_gradient(ad, ER_X, y)
    a = ER_X[1] .* y
    @test value ≈ sum(log.(a) .* a)
    @test g ≈ [sum(y .* (log.(a) .+ 1)), 0.0]
    @test_throws DomainError ad_value_and_gradient(ad, -ER_X, y)
    if NEW_ARRAY_REFUSED || NEW_ARRAY_REPAIRED
        reference = (sum(log.(a) .* a), [sum(y .* (log.(a) .+ 1)), 0.0])
        fresh = er_prepare(ER.logarithms, (:x, :y), (-ER_X, y))
        check_new_array_pushforward(fresh, :x, (-ER_X, y), (ER_X, y), reference, (0,), size(y))
    end
end

@testset "gradient setup compiles no refill of a step's buffer" begin
    k = er_prepare(ER.once, (:x, :y), (ER_X, ER_Y))
    ad = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), ER_X, ER_Y; active = :x)
    value, g = ad_value_and_gradient(ad, ER_X, ER_Y)
    v = ER_Y .+ ER_X[1]
    @test value ≈ sum(abs2, v) + ER_X[2] * sum(v)
    @test g ≈ [2 * sum(v) + ER_X[2] * length(v), sum(v)]
    @test er_compiled(ER_RK._ADExemplarRun.fresh!, ER.only_here)
    @test !ER_RK._ad_exemplar_body(ER_RK._ad_na_ordered(k)).compiled
    @test !er_compiled(ER_EXT._cache_apply!, ER.only_here)
    # A call of the kernel itself compiles the step it runs from then on.
    @test k(ER_X, ER_Y) ≈ value
    @test er_compiled(ER_EXT._cache_apply!, ER.only_here)
end
