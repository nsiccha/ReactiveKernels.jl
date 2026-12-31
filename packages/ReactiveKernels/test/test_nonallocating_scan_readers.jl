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

# Registered Enzyme 0.13.244 stops at `carry .+ z` with an EnzymeRuntimeActivityError when
# `z` is constant, and keeps the caches of its reverse pass in the row gradients. Both also
# happen in 0.2.484, where each step makes its headers. So only this error at a known call
# counts as a broken check. Enzyme's `dogfood` line with its own native library has to give
# every gradient, in 0 bytes. A gradient that is given is checked with either Enzyme.
const ENZYME_REPAIRED = isdefined(Enzyme, :dogfood_libenzyme) && Enzyme.dogfood_libenzyme().matches
# The value of the first gradient call, or `nothing` where Enzyme refuses a known call.
function first_gradient!(ad, g, args; known)
    try
        first(ad_value_and_gradient!(ad, g, args...))
    catch e
        known && !ENZYME_REPAIRED && e isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        nothing
    end
end

# A result that nobody reads can vanish with its bytes, so the count keeps it, and the call stays a call.
@noinline kept_call(f::F, args::T) where {F,T} = f(args...)
value_bytes(k::K, args::T) where {K,T} = @allocated Base.donotdelete(kept_call(k, args))
gradient_bytes(ad::A, g, args::T) where {A,T} =
    @allocated Base.donotdelete(kept_call(ad_value_and_gradient!, (ad, g, args...)))

function check(k::K, ad::A, args::T, expected, slope; products = false, known = false) where {K,A,T}
    x = first(args)
    before = deepcopy(args)
    g = slope isa Tuple ? map(similar, slope) : similar(slope)
    parts = g isa Tuple ? g : (g,)
    expected_parts = slope isa Tuple ? slope : (slope,)
    found = first_gradient!(ad, g, args; known)
    given = found !== nothing
    given && @test found ≈ expected && all(isapprox.(parts, expected_parts))
    for _ in 1:3
        @test k(args...) ≈ expected
        given || continue
        # A value call with another input must not overwrite the slope's storage.
        k(-x, Base.tail(args)...)
        for part in parts
            fill!(part, NaN)
        end
        value, dest = ad_value_and_gradient!(ad, g, args...)
        @test value ≈ expected
        @test dest === g && all(isapprox.(parts, expected_parts))
    end
    @test value_bytes(k, args) == 0
    @test args == before
    given || return @test_broken false
    reuse = products ? isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:constant_shared_callees) : ENZYME_REPAIRED
    @test gradient_bytes(ad, g, args) == 0 skip = !reuse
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
            check(c, cad, (y, z, b, steps), sum(values), (dx, db); known = true)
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

# A column and a row in one step, each beside an emission of that step and the number
# from the sequence itself. `test_nonallocating_scan_elements.jl` has the number alone.
@kernel both(x::Vector{Float64}, z::Matrix{Float64}, b::Vector{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        emit = b .* t
        M = carry .+ z
        v = 0.5 .* carry
        entries = permutedims(v) .+ emit .+ t
        state = vec(logsumexp(M; dims = 1)) .+ emit .+ t
        (state, logsumexp(state) + sum(entries))
    end
    total = sum(history)
end

@testset "a column and a row beside an emission and the scan's number" begin
    x, a, d, b = [0.2, -0.3, 0.6], [0.25, 0.5, -0.5], [-0.5, 0.3, 0.1], [0.4, -0.2, 0.7]
    z, u = a .+ transpose(d), [0.125, -0.25, 0.5]
    k = prepare_nonallocating(both, x, z, b, u; have = (:x, :z, :b, :u), want = :total)
    @test calls(code_expr(k), :_LinearColumn) > 0
    @test calls(code_expr(k), :_matrix_reader) > 0
    @test calls(code_expr(k), :_array_header!) == 0
    lse(y) = log(sum(exp, y))
    weights(y) = exp.(y) ./ sum(exp, y)
    # z[i,j] = a[i] + d[j], so a new column is one number of the carry plus d[j].
    function expected(y, steps)
        # The carry depends on b through the last step's emission and through `common`,
        # the slope in b of the number that all its entries share.
        carry, value, last, common, db = y, 0.0, 0.0, zero(b), zero(b)
        for t in steps
            value += sum(0.5 * c + e * t + t for e in b, c in carry)
            db += length(y) * t .+ 0.5 * length(b) * (length(y) * common .+ last)
            common += last * weights(carry + a)
            carry, last = lse(carry + a) .+ d .+ b .* t .+ t, t
            value += lse(carry)
            db += common + t * weights(carry)
        end
        # Every entry of a later carry has the slope `p` in y, and so has its logsumexp.
        n, p = length(steps), weights(y + a)
        value, (n .* p .+ 0.5 * length(y) .+ (n - 1) * 0.5 * length(y)^2 .* p, db)
    end
    # With b fixed, the gradient would make each step's emission anew.
    for steps in (u[1:1], u[1:2], u, repeat(u, 6))
        ad = prepare_ad(k, backend, x, z, b, steps; active = (:x, :b))
        for y in (x, -x)
            check(k, ad, (y, z, b, steps), expected(y, steps)...; known = true)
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

@kernel one_product(x::Vector{Float64}, a::Matrix{Float64}) = begin
    v::Vector{Float64} = x[2:length(x)]
    w::Matrix{Float64} = reshape(v, 2, :)
    left = a * w
    total = sum(abs2, left)
end

# Julia 1.10 stores the constant matrix and the vector read as a matrix in one tuple.
# Registered Enzyme 0.13.244 then stops with an EnzymeRuntimeActivityError, for one product
# in 0.2.484 too. So this error at these calls counts as a broken check with registered Enzyme.
@testset "one product reads a reshape beside a constant matrix" begin
    x, a = [1.0, 0.3, -0.2, 0.6, -0.5, 0.2, 0.7], [1.0 0.5; -1.0 2.0]
    k = prepare_nonallocating(one_product, x, a; have = (:x, :a), want = :total)
    @test calls(code_expr(k), :_matrix_reader) == 1
    ad = prepare_ad(k, backend, x, a; active = :x)
    for y in (x, -x[1:5], x)
        w = reshape(y[2:end], 2, :)
        check(k, ad, (y, a), sum(abs2, a * w), vcat(0.0, vec(2 .* a' * a * w)); products = true, known = true)
    end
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
            check(k, ad, inputs(y), expected, slope; products = true, known = true)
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
