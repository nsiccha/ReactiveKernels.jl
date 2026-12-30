module InputCheckTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test
const RK = ReactiveKernels

# A packed vector whose blocks start where data says: `a` is `x[1:n]` and `b`
# the coordinate after it, as ReactiveKernelsPPL reads a binding's positions.
# Without a check, a longer `x` is read at these positions and a shorter one
# fails at whichever read passes its end (snag `rk-prepared-cut-0e0b98ed`).
input_check_length(x, total) = (length(x) == total ||
    throw(DimensionMismatch("packed length $(length(x)) ≠ total $total")); nothing)

@kernel _input_check_blocks(x::AbstractVector{Float64}, n::Int) = begin
    stop::Int = n + 1
    a = view(x, 1:n)
    b = x[stop]
    total = sum(a) + 10 * b
end
RK.input_check!(_input_check_blocks, :x, input_check_length, :x, :stop)

@testset "an input check runs at every cut's entry" begin
    spec = _input_check_blocks
    x3, x4 = [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]
    refused = "packed length"
    # Bound data: the total is computed when the data is bound.
    cut = prepare(spec; have = (:x, :n), want = :total, bound = (; n = 2))
    @test cut(x3) == 33.0
    @test_throws refused cut(x4)
    @test_throws refused cut(x3[1:2])
    @test occursin("_input_check(", string(code_expr(cut)))
    @test occursin("input_check_length", string(code_expr(cut)))
    # Live data: the cut computes the total, which it does not return.
    live = prepare(spec; have = (:x, :n), want = :total)
    @test live(x3, 2) == 33.0
    @test_throws refused live(x4, 2)
    @test live(x4, 3) == 46.0
    # A cut that does not read the input runs no check.
    size_only = prepare(spec; have = (:x, :n), want = :stop)
    @test size_only(x4, 2) == 3
    @test !occursin("input_check_length", string(code_expr(size_only)))
    # Each lane of a vectorized cut.
    lanes = vectorize(cut; batched = :x)
    @test lanes(hcat(x3, 2x3)) == [33.0, 66.0]
    @test_throws refused lanes(hcat(x4, x4))
    # The primal of a derivative operator. A non-allocating kernel's check is
    # tested with MutatingFunctions, in `test_nonallocating.jl`.
    ad = prepare_ad(cut, AutoEnzyme(; mode = Enzyme.Reverse), x3; active = :x)
    value, gradient = ad_value_and_gradient(ad, x3)
    @test value == 33.0 && gradient == [1.0, 1.0, 10.0]
    @test_throws refused ad_value_and_gradient(ad, x4)
end

# Enzyme never inlines `_input_check`, which it treats as constant, so a
# gradient calls it as a compiled method. Each compiled method is specialized
# on the check's arguments. An unspecialized `Vararg` method was a generic call
# through the boxed calling convention, 10 to 14 ns on every gradient of a
# small model (snag `packed-point-inp-ce5df38b`).
@testset "a gradient calls the input check specialized" begin
    x3 = [1.0, 2.0, 3.0]
    cut = prepare(_input_check_blocks; have = (:x, :n), want = :total, bound = (; n = 2))
    ad = prepare_ad(cut, AutoEnzyme(; mode = Enzyme.Reverse), x3; active = :x)
    @test ad_value_and_gradient(ad, x3) == (33.0, [1.0, 1.0, 10.0])
    compiled = [Base.unwrap_unionall(mi.specTypes)
        for m in methods(RK._input_check) for mi in Base.specializations(m) if mi !== nothing]
    @test !isempty(compiled)
    @test !any(T -> Base.isvarargtype(last(T.parameters)), compiled)
end

# Kernels derived from a checked one keep its check on the same value.
@kernel _input_check_summary(total) = begin
    doubled = 2 * total
end
@kernel _input_check_caller(v::AbstractVector{Float64}, m::Int) = begin
    t = _input_check_blocks(v, m)
    halved = t / 2
end

@testset "derived kernels keep the check" begin
    x3, x4 = [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]
    refused = "packed length"
    composed = compose(_input_check_blocks, _input_check_summary)
    cut = prepare(composed; have = (:x, :n), want = :doubled, bound = (; n = 2))
    @test cut(x3) == 66.0
    @test_throws refused cut(x4)
    renamed = RK.rename(_input_check_blocks, :x => :y)
    cut = prepare(renamed; have = (:y, :n), want = :total, bound = (; n = 2))
    @test cut(x3) == 33.0
    @test_throws refused cut(x4)
    # A call of the kernel inside another checks the caller's argument.
    cut = prepare(_input_check_caller; have = (:v, :m), want = :halved, bound = (; m = 2))
    @test cut(x3) == 16.5
    @test_throws refused cut(x4)
    # The checked kernel itself is unchanged.
    @test length(_input_check_blocks.graph.checks) == 1
end

# A bound size that only the check reads. The bound range and record leave the
# plate's operands (its cells read their cached invariants), and the work only
# they needed leaves the plan; the size the check names stays (todo `0r7gp8k`).
input_check_size(x, n) = (length(x) == n ||
    throw(DimensionMismatch("length $(length(x)) ≠ $n")); nothing)
@kernel _input_check_window(x, n, window, settings) = begin
    selected = view(x, window)
    y = plate(selected) do value
        settings.gain * value + settings.offset
    end
    return y
end
RK.input_check!(_input_check_window, :x, input_check_size, :x, :n)

@testset "a bound size only the check reads" begin
    have = (:x, :n, :window, :settings)
    cache = PreparationCache()
    for n in (0, 3, 17)
        bound = (; n, window = 1:n, settings = (; gain = 2.0, offset = 0.1))
        fresh = prepare(_input_check_window; have, want = :y, bound)
        @test occursin("input_check_size", string(code_expr(fresh)))
        # A cached preparation rebinds the size with the other constants.
        cached = prepare!(cache, _input_check_window; have, want = :y, bound)
        for cut in (fresh, cached)
            x = collect(1.0:n)
            @test cut(x) == 2.0 .* x .+ 0.1
            @test_throws DimensionMismatch cut(ones(n + 1))
            n > 0 && @test_throws DimensionMismatch cut(ones(n - 1))
        end
    end
end

@kernel _input_check_names(x::Vector{Float64}) = begin
    y = 2 .* x
end
@testset "input_check! names values and refuses what it cannot run" begin
    @test_throws "not a value of this kernel" RK.input_check!(_input_check_names,
        :z, input_check_length, :z, 1)
    @test_throws "bound to a global name" RK.input_check!(_input_check_names,
        :x, (x, n) -> nothing, :x, 1)
end

# A call of a kernel with several results has a check of its declared input
# types for each result, and each was proven by the next one: a call of which two
# or more results were read had no check, computed with a value its declaration
# excludes and could write into the caller's array. An author's array type whose
# `copy` hands back its argument shows both.
struct InputCheckWrapped <: AbstractVector{Float64}
    x::Vector{Float64}
end
Base.size(w::InputCheckWrapped) = size(w.x)
Base.getindex(w::InputCheckWrapped, i::Int) = w.x[i]
Base.setindex!(w::InputCheckWrapped, v, i::Int) = (w.x[i] = v)
Base.copy(w::InputCheckWrapped) = w
input_check_same(z) = z
const InputCheckVector = Vector{Float64}

@kernel _input_check_two(bank::InputCheckVector) = begin
    kind = string(typeof(bank))
    b = begin
        a = copy(bank)
        a[1] = 7.0
        sum(a)
    end
end
@kernel _input_check_three(bank::InputCheckVector) = begin
    lo = minimum(bank)
    hi = maximum(bank)
    all = sum(bank)
end
@kernel _input_check_one(bank::InputCheckVector) = begin
    b = begin
        a = copy(bank)
        a[1] = 7.0
        sum(a)
    end
end
@kernel _input_check_number(n::Float64) = begin
    kind = string(typeof(n))
    twice = 2n
end
# `spare` is declared and not read.
@kernel _input_check_spare(x::InputCheckVector, spare::InputCheckVector) = begin
    lo = minimum(x)
    hi = maximum(x)
end
@kernel _input_check_spare_one(x::InputCheckVector, spare::InputCheckVector) = begin
    lo = minimum(x)
end
@kernel _input_check_middle(z) = begin
    s = _input_check_two(z)
    t = s.b
    u = s.kind
end

@kernel _input_check_field(z) = begin; r = _input_check_two(z).b; end
@kernel _input_check_record(z) = begin; r = _input_check_two(z); end
@kernel _input_check_both(z) = begin; (; kind, b) = _input_check_two(z); r = (kind, b); end
@kernel _input_check_numbers(z) = begin; r = _input_check_number(z); end
@kernel _input_check_nested(z) = begin; r = _input_check_middle(z); end
@kernel _input_check_calls(z) = begin; r = _input_check_two(z).b + _input_check_two(z).b; end
@kernel _input_check_triple(z) = begin; (; lo, hi, all) = _input_check_three(z); r = lo + hi + all; end
@kernel _input_check_pair(z) = begin; (; lo, hi, all) = _input_check_three(z); r = lo + all; end
@kernel _input_check_arms(z, on::Bool) = begin
    (; kind, b) = _input_check_two(z)
    r = on ? length(kind) + 0.0 : b
end
@kernel _input_check_unread(x, z) = begin
    s = input_check_same(z)
    (; lo, hi) = _input_check_spare(x, s)
    r = lo + hi
end
# Each result reads one of the two arguments.
@kernel _input_check_halves(a::Float64, b::Float64) = begin
    u = a + 1.0
    v = b + 2.0
end
@kernel _input_check_bound(x, z) = begin; (; u, v) = _input_check_halves(x, z); r = u + v; end
@kernel _input_check_bound_turned(x, z) = begin; (; v, u) = _input_check_halves(x, z); r = v + u; end
@kernel _input_check_bound_fields(x, z) = begin
    r = _input_check_halves(x, z).u + _input_check_halves(x, z).v
end
# What a call computes from a bound argument alone runs at preparation.
input_check_float(::Float64) = 2.0
input_check_float(::Int) = error("the called body ran")
@kernel _input_check_body(a::Float64, b::Float64) = begin
    u = input_check_float(a)
    v = b + 2.0
end
@kernel _input_check_body_turned(a::Float64, b::Float64) = begin
    v = b + 2.0
    u = input_check_float(a)
end
@kernel _input_check_body_one(a::Float64, b::Float64) = begin
    u = input_check_float(a)
    r = u + b
    return r
end
@kernel _input_check_body_array(a::InputCheckVector, b::Float64) = begin
    u = begin
        c = copy(a)
        c[1] = 7.0
        sum(c)
    end
    v = b + 2.0
end
@kernel _input_check_runs(x, z) = begin; (; u, v) = _input_check_body(x, z); r = u + v; end
@kernel _input_check_runs_turned(x, z) = begin; (; u, v) = _input_check_body_turned(x, z); r = u + v; end
@kernel _input_check_runs_one(x, z) = begin; r = _input_check_body_one(x, z); end
@kernel _input_check_runs_array(x, z) = begin; (; u, v) = _input_check_body_array(x, z); r = u + v; end
# Adding the check of `a` must preserve the intermediate values copied at preparation.
@kernel _input_check_scaled(a::InputCheckVector, b::Float64) = begin
    mapped = input_check_same.(a)
    total = sum(mapped)
    return total * b
end
@kernel _input_check_kept(x, z) = begin; r = _input_check_scaled(x, z); end
# Neither result reads `c`.
@kernel _input_check_third(a::Float64, b::Float64, c::Float64) = begin
    u = a + 1.0
    v = b + 2.0
end
@kernel _input_check_third_one(a::Float64, b::Float64, c::Float64) = begin
    r = a + b
end
@kernel _input_check_thirds(x, y, z) = begin; (; u, v) = _input_check_third(x, y, z); r = u + v; end
@kernel _input_check_thirds_one(x, y, z) = begin; r = _input_check_third_one(x, y, z); end
# These had their check.
@kernel _input_check_reads_one(z) = begin; (; kind, b) = _input_check_two(z); r = b; end
@kernel _input_check_single(z) = begin; r = _input_check_one(z); end
@kernel _input_check_declared(z::InputCheckVector) = begin; r = _input_check_two(z).b; end
@kernel _input_check_loop(z, n::Int) = begin; r = sum(_input_check_two(z).b for i in 1:n); end
@kernel _input_check_arm(z, on::Bool) = begin; r = on ? _input_check_two(z).b : 0.0; end
@kernel _input_check_unread_one(x, z) = begin
    s = input_check_same(z)
    r = _input_check_spare_one(x, s)
end

@testset "a call checks its declared inputs whichever results are read" begin
    x = [1.0, 2.0]
    text = string(Vector{Float64})
    rows = [
        # Not checked before: two or more results are read.
        (_input_check_field, z -> (z,), 9.0),
        (_input_check_record, z -> (z,), (; kind = text, b = 9.0)),
        (_input_check_both, z -> (z,), (text, 9.0)),
        (_input_check_nested, z -> (z,), (; t = 9.0, u = text)),
        (_input_check_calls, z -> (z,), 18.0),
        (_input_check_triple, z -> (z,), 6.0),
        (_input_check_pair, z -> (z,), 4.0),
        (_input_check_arms, z -> (z, true), length(text) + 0.0),
        (_input_check_arms, z -> (z, false), 9.0),
        (_input_check_unread, z -> (x, z), 3.0),
        # Checked before too.
        (_input_check_reads_one, z -> (z,), 9.0),
        (_input_check_single, z -> (z,), 9.0),
        (_input_check_declared, z -> (z,), 9.0),
        (_input_check_loop, z -> (z, 2), 18.0),
        (_input_check_arm, z -> (z, true), 9.0),
        (_input_check_unread_one, z -> (x, z), 1.0),
    ]
    for (spec, arguments, expected) in rows
        call = prepare(spec; want = :r)
        given = [1.0, 2.0]
        @test call(arguments(given)...) == expected
        @test given == [1.0, 2.0]
        wrong = InputCheckWrapped([1.0, 2.0])
        refused = try
            call(arguments(wrong)...)
        catch e
            e
        end
        @test refused isa MethodError && refused.f isa RK._AuthoredInputCheck
        @test wrong.x == [1.0, 2.0]
    end
    @test length(rows) == 16 && x == [1.0, 2.0]

    number = prepare(_input_check_numbers; want = :r)
    @test number(1.5) == (; kind = "Float64", twice = 3.0)
    @test_throws MethodError number(InputCheckWrapped([1.0, 2.0]))
    @test_throws MethodError number(1)

    # One check runs for each call, however many results are read.
    checks(spec) = count("_input_check(", string(code_expr(prepare(spec; want = :r))))
    @test checks(_input_check_reads_one) == 1
    @test checks(_input_check_field) == 1
    @test checks(_input_check_record) == 1
    @test checks(_input_check_triple) == 1
    @test checks(_input_check_single) == 1

    # A bound argument divides the plan: one result may be computed when it is
    # bound and the other at the call, which checks both arguments then.
    refuses(f) = try
        f()
        false
    catch e
        e isa MethodError && e.f isa RK._AuthoredInputCheck
    end
    for spec in (_input_check_bound, _input_check_bound_turned, _input_check_bound_fields)
        run_all(x, z) = (() -> prepare(spec; want = :r)(x, z),
            () -> prepare(spec; want = :r, bound = (; x))(z),
            () -> prepare(spec; want = :r, bound = (; z))(x),
            () -> prepare(spec; want = :r, bound = (; x, z))())
        @test map(f -> f(), run_all(1.0, 2.0)) == (6.0, 6.0, 6.0, 6.0)
        @test map(refuses, run_all(1, 2.0)) == (true, true, true, true)
        @test map(refuses, run_all(1.0, 2)) == (true, true, true, true)
    end

    # Preparation refuses the bound argument before the called body reads it.
    for (spec, right, wrong, expected) in ((_input_check_runs, 1.0, 1, 6.0), (_input_check_runs_turned, 1.0, 1, 6.0),
            (_input_check_runs_one, 1.0, 1, 4.0),
            (_input_check_runs_array, [1.0, 2.0], InputCheckWrapped([1.0, 2.0]), 13.0),
            (_input_check_kept, [1.0, 2.0], InputCheckWrapped([1.0, 2.0]), 6.0))
        call = prepare(spec; want = :r, bound = (; x = right))
        @test call(2.0) == expected
        @test refuses(() -> call(2))
        @test refuses(() -> prepare(spec; want = :r, bound = (; x = wrong)))
        right isa Vector && @test right == [1.0, 2.0] && wrong.x == [1.0, 2.0]
    end

    # Three arguments, each bound or live, one of them of another type.
    tried = 0
    for (spec, expected) in ((_input_check_thirds, 6.0), (_input_check_thirds_one, 3.0)), wrong in (nothing, :x, :y, :z), bits in 0:7
        given = map(k -> k === wrong ? 1 : (x = 1.0, y = 2.0, z = 3.0)[k], (x = :x, y = :y, z = :z))
        bound = Tuple(k for (i, k) in enumerate((:x, :y, :z)) if isodd(bits >> (i - 1)))
        live = Tuple(given[k] for k in (:x, :y, :z) if !(k in bound))
        run() = isempty(bound) ? prepare(spec; want = :r)(live...) :
            prepare(spec; want = :r, bound = NamedTuple{bound}(given))(live...)
        @test wrong === nothing ? run() == expected : refuses(run)
        tried += 1
    end
    @test tried == 64

    # Results the caller hands in bypass the call and its check.
    supplied = prepare(_input_check_both; have = (:kind, :b), want = :r)
    @test supplied("given", 1.0) == ("given", 1.0)
    @test !occursin("_input_check(", string(code_expr(supplied)))
end
end
