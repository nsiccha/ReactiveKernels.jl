module NonallocatingScanReaders
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: logsumexp
import Enzyme

const RK = ReactiveKernels
const backend = AutoEnzyme(mode = Enzyme.Reverse)

calls(x, f) = x isa Expr ?
    Int(Meta.isexpr(x, :call) && first(x.args) == GlobalRef(RK, f)) +
    sum(y -> calls(y, f), x.args; init = 0) : 0

# Each copy of the loop body gives emit a different step but the same type.
@kernel columns(x::Vector{Float64}, z::Matrix{Float64}, b::Vector{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        emit = b .+ t
        M = carry .+ z
        state = vec(logsumexp(M; dims = 1)) .+ emit
        (state, logsumexp(state))
    end
    total = sum(history)
end

@kernel rows(x::Vector{Float64}, b::Vector{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        emit = b .+ t
        v = 0.5 .* carry
        entries = permutedims(v) .+ emit
        state = carry .+ emit
        (state, sum(entries))
    end
    total = sum(history)
end

function check(k::K, ad::A, args::T, expected, slope; products = false) where {K,A,T}
    x = first(args)
    before = deepcopy(args)
    g = slope isa Tuple ? map(similar, slope) : similar(slope)
    parts = g isa Tuple ? g : (g,)
    expected_parts = slope isa Tuple ? slope : (slope,)
    for _ in 1:3
        @test k(args...) ≈ expected
        # A value call with another input must not overwrite the slope's storage.
        k(-x, Base.tail(args)...)
        for part in parts
            fill!(part, NaN)
        end
        value, dest = ad_value_and_gradient!(ad, g, args...)
        @test value ≈ expected
        @test dest === g && all(isapprox.(parts, expected_parts))
    end
    @test (@allocated k(args...)) == 0
    reuse = !products || isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:constant_shared_callees)
    @test (@allocated ad_value_and_gradient!(ad, g, args...)) == 0 skip = !reuse
    @test all(isapprox.(parts, expected_parts)) && args == before
end

@testset "a scan can read the parent of a row or column directly" begin
    x, a, b = [0.2, -0.3, 0.6], [0.25, 0.5, -0.5], [-0.5, 0.3, 0.1]
    z = a .+ transpose(b)
    u = [0.125, -0.25, 0.5]
    c = prepare_nonallocating(columns, x, z, b, u; have = (:x, :z, :b, :u), want = :total)
    r = prepare_nonallocating(rows, x, b, u; have = (:x, :b, :u), want = :total)
    @test calls(code_expr(c), :_LinearColumn) > 0
    @test calls(code_expr(r), :_matrix_reader) > 0
    for k in (c, r)
        @test calls(code_expr(k), :_array_header!) == 0
    end
    lse(y) = log(sum(exp, y))
    weights(y) = exp.(y) ./ sum(exp, y)
    # Changing b changes each emission. z stays fixed as an independent input.
    for steps in (u[1:1], u[1:2], u, repeat(u, 6))
        cad = prepare_ad(c, backend, x, z, b, steps; active = (:x, :b))
        rad = prepare_ad(r, backend, x, b, steps; active = (:x, :b))
        for y in (x, -x)
            n = length(steps)
            # With z[i,j] = a[i] + b[j], every new column equals the same
            # scalar plus 2b[j]. Only the first scalar depends on y.
            values = lse(y + a) .+ cumsum(steps) .+ (0:n-1) .* lse(a + 2b) .+ lse(2b)
            # A change in the emission affects its own score and each later
            # score. Across n steps there are n*(n-1)/2 such later scores.
            later = n * (n - 1) ÷ 2
            dx = n .* weights(y + a)
            db = n .* weights(2b) .+ later .* weights(a + 2b)
            check(c, cad, (y, z, b, steps), sum(values), (dx, db))
            state, value = copy(y), 0.0
            for t in steps
                value += length(y) * (0.5 * sum(state) + sum(b .+ t))
                state .+= b .+ t
            end
            dx = fill(0.5 * n * length(y), length(y))
            db = fill((n + 0.5 * later) * length(y), length(y))
            check(r, rad, (y, b, steps), value, (dx, db))
        end
    end
end

@kernel products(x::Vector{Float64}, a::Matrix{Float64}, b::Matrix{Float64}) = begin
    v::Vector{Float64} = x[2:length(x)]
    w::Matrix{Float64} = reshape(v, 2, :)
    left = a * w
    right = b * w
    total = sum(abs2, left) + sum(abs2, right)
end

@testset "two products read a reshape unless it also escapes" begin
    x = [1.0, 0.3, -0.2, 0.6, -0.5, 0.2, 0.7]
    a, b = [1.0 0.5; -1.0 2.0], [-0.5 -1.0; 1.0 1.5; 2.0 0.25]
    have = (:x, :a, :b)
    keep = prepare_nonallocating(products, x, a, b; have, want = (:w, :total))
    @test calls(code_expr(keep), :_matrix_reader) == 0
    @test calls(code_expr(keep), :_array_header!) == 1
    for bound in (NamedTuple(), (; a, b))
        inputs(y) = isempty(bound) ? (y, a, b) : (y,)
        k = prepare_nonallocating(products, inputs(x)...; have, want = :total, bound)
        @test calls(code_expr(k), :_matrix_reader) == 1
        @test calls(code_expr(k), :_array_header!) == 0
        ad = prepare_ad(k, backend, inputs(x)...; active = :x)
        for y in (x, -x[1:5], x)
            w = reshape(y[2:end], 2, :)
            expected = sum(abs2, a * w) + sum(abs2, b * w)
            slope = vcat(0.0, vec(2 .* (a' * a + b' * b) * w))
            check(k, ad, inputs(y), expected, slope; products = true)
            stored, value = keep(y, a, b)
            @test stored isa Matrix{Float64} && stored == w && value ≈ expected
        end
        @test_throws DimensionMismatch k(inputs(x[1:6])...)
    end
end

# At the input of the header pass the branches write two step temporaries,
# then assign their common name through an alias. A declared type can change
# what the alias holds even when the two steps have the same type.
function column_body(T, declaration, ports)
    prog = RK._StepProgram(Any[], Any[], nothing)
    step(R, x) = RK._step_call(RK._step!(prog, RK._MaterializeStep(), RK._nonalloc_slot(R)), x)
    assign(x, y) = Expr(:(=), x, y)
    arm(tmp, R) = Expr(:block, assign(tmp, step(R, :input)), assign(:v, tmp))
    add = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), GlobalRef(Base, :+), :column, :u)
    body = Expr(:block, declaration,
        Expr(:if, :flag, arm(:left, Vector{Float64}), arm(:right, T)),
        assign(:u, :v), assign(:m, step(Matrix{Float64}, :data)),
        assign(:column, Expr(:call, GlobalRef(Base, :vec), :m)),
        assign(:out, step(Vector{Float64}, add)))
    facts = RK._nonalloc_header_facts(prog, body, ports)
    counts = RK._program_symbol_counts(body; declarations = false)
    RK._nonalloc_headers!(prog, body, Dict{Symbol,Int}(), Dict{Symbol,Any}(),
        RK._nonalloc_table_definitions(body), (), counts, RK._nonalloc_typed_locals(body), facts)
    body
end

@testset "a common array type must survive assignment and aliasing" begin
    plain = Expr(:local, :v)
    typed = Expr(:local, Expr(:(::), :v, Vector{Float32}))
    allowed = column_body(Vector{Float64}, plain, ())
    @test calls(allowed, :_LinearColumn) == 1
    @test calls(allowed, :_array_header!) == 0
    for body in (column_body(Vector{Float64}, typed, ()),
                 column_body(Vector{Float32}, plain, ()),
                 column_body(Vector{Float64}, plain, (:v,)))
        @test calls(body, :_LinearColumn) == 0
        @test calls(body, :_array_header!) == 1
    end
end
end
