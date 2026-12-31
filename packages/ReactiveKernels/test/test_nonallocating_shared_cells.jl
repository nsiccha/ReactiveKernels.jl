using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# A composed value (`_cell_array_broadcast`) computes each entry where it is
# read. In a non-allocating step program, one that two statements read fills
# one buffer instead, so its entries, gathers included, are computed once per
# call rather than once per reader (snag fused-row-operan-f914f8a0: BRM's
# one-formula predictor, read by its buffered inverse link and by the stable
# complement of a beta-binomial's second shape, ran twice per row).
module SharedCellFixture
using ReactiveKernels
import ReactiveKernelsDistributionKernels
const logistic = ReactiveKernels.LogExpFunctions.logistic
# A link the composition does not take as total arithmetic, as RKPPL's
# `_ppl_logistic` is not: its broadcast is stored, in a buffer of its own.
shared_link(x) = exp(-ReactiveKernels.LogExpFunctions.log1pexp(-x))
@kernel shared_predictor(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                         y::Vector{Float64}, a::Float64, phi::Float64) = begin
    r = B[I, 1]
    eta = .+(a, r, h)
    mu = shared_link.(eta)
    first_shape = mu .* phi
    second_shape = exp.(.-eta) .* phi
    terms = plate(y, first_shape, second_shape) do yi, ai, bi
        yi * log(ai) - bi
    end
    total = sum(terms)
    return total
end
# A plate computes a part of its cell that one lane decides once per change of
# that lane (`a - 1` of the Beta law given `a`). For that it asks the lane
# whether it is an axis and whether its coordinate moved, and its loop function
# takes the lane under its own name. None of these reads an entry.
const beta_law = ReactiveKernelsDistributionKernels.DistributionKernelSources.beta
@kernel scheduled_lanes(u::Float64, x::Vector{Float64}, y::Vector{Float64},
                        kappa::Float64) = begin
    mu = logistic.(u .+ 2.0 .* x)
    a = mu .* kappa
    b = (1 .- mu) .* kappa
    lp = plate(y, a, b) do yi, ai, bi
        beta_law(ai, bi).logpdf(yi)
    end
    total = sum(lp)
    return total
end
# A lane beside a matrix. A lane known to be a vector moves at every cell, so the
# plate asks nothing of it.
@kernel scheduled_rows(u::Float64, x::Vector{Float64}, y::Matrix{Float64}) = begin
    a = u .+ 2.0 .* x
    lp = plate(y, a) do yi, ai
        less = ai - 1
        less * log(yi)
    end
    total = sum(lp)
    return total
end
# The same without declared types: the plate cannot know that the lane is a vector,
# and asks at every cell whether it moved.
@kernel undeclared_rows(u, x, y) = begin
    a = u .+ 2.0 .* x
    lp = plate(y, a) do yi, ai
        less = ai - 1
        less * log(yi)
    end
    total = sum(lp)
    return total
end
# A stored broadcast under a declaration of its name, as RKPPL writes a
# response's mean (`mu::AbstractVector = 0.5 .* erfc.(.-eta ./ sqrt(2))`), and
# the same statement without one.
@kernel declared_stored(x::Vector{Float64}, y::Vector{Float64}, a::Float64) = begin
    eta = a .+ 2.0 .* x
    mu::AbstractVector = shared_link.(eta)
    terms = plate(y, mu) do yi, mi
        yi * log(mi)
    end
    total = sum(terms)
    return total
end
@kernel undeclared_stored(x::Vector{Float64}, y::Vector{Float64}, a::Float64) = begin
    eta = a .+ 2.0 .* x
    mu = shared_link.(eta)
    terms = plate(y, mu) do yi, mi
        yi * log(mi)
    end
    total = sum(terms)
    return total
end
# Each intermediate has just one reader. The square root must be evaluated
# even if no plate entry is read. The difference can stay lazy.
@kernel weighted_difference(x::Vector{Float64}, z::Vector{Float64}) = begin
    energy = x .* (x .+ abs.(z))
    weight = sqrt.(energy)
    curve = z .+ x .* (z .- x)
    delta = curve .- z
    shifted = delta .+ 0.25
    terms = plate(weight, shifted) do a, b
        a * b
    end
    total = sum(terms)
    return total
end
# A composed value that is a plate's only lane is also its axis marker, which
# gives the plate's buffer its container type and shape and reads no entry.
@kernel single_lane(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                    a::Float64) = begin
    r = B[I, 1]
    eta = .+(a, r, h)
    terms = plate(eta) do e
        abs2(e)
    end
    total = sum(terms)
    return total
end
# The same value read by one statement.
@kernel single_reader(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                      y::Vector{Float64}, a::Float64, phi::Float64) = begin
    r = B[I, 1]
    eta = .+(a, r, h)
    mu = shared_link.(eta)
    terms = plate(y, mu) do yi, mi
        yi * log(mi * phi)
    end
    total = sum(terms)
    return total
end
# Whole columns of one product, each a statement of its own (BRM's
# `pop_<target> = pop_<columns>[:, t]`), and the same columns read inline.
@kernel named_columns(X::Matrix{Float64}, W::Matrix{Float64}, h::Vector{Float64},
                      y::Vector{Float64}, a::Float64) = begin
    P = X * W
    left = P[:, 1]
    right = P[:, 2]
    eta = .+(a, left, h)
    zeta = .+(a, right, h)
    terms = plate(eta, zeta, y) do e, z, yi
        abs2(yi - e) + abs2(yi - z)
    end
    total = sum(terms)
    return total
end
@kernel inline_columns(X::Matrix{Float64}, W::Matrix{Float64}, h::Vector{Float64},
                       y::Vector{Float64}, a::Float64) = begin
    P = X * W
    eta = .+(a, P[:, 1], h)
    zeta = .+(a, P[:, 2], h)
    terms = plate(eta, zeta, y) do e, z, yi
        abs2(yi - e) + abs2(yi - z)
    end
    total = sum(terms)
    return total
end
end

shared_cell_data(n) = (reshape(collect(range(-1.0, 1.0; length=12)), 6, 2),
    [mod1(5i, 6) for i in 1:n], [0.1 * sin(i) for i in 1:n], [0.2 * cos(i) for i in 1:n])
shared_eta(B, I, h, a) = a .+ B[I, 1] .+ h
function shared_value(B, I, h, y, a, phi)
    eta = shared_eta(B, I, h, a)
    sum(y .* log.(SharedCellFixture.logistic.(eta) .* phi) .- exp.(.-eta) .* phi; init=0.0)
end
# d/d eta of each term: y (1 - logistic(eta)) + exp(-eta) phi.
function shared_row_partials(B, I, h, y, a, phi)
    eta = shared_eta(B, I, h, a)
    y .* (1 .- SharedCellFixture.logistic.(eta)) .+ exp.(.-eta) .* phi
end
function shared_B(B, I, h, y, a, phi)
    gradient = zero(B)
    for (row, d) in enumerate(shared_row_partials(B, I, h, y, a, phi))
        gradient[I[row], 1] += d
    end
    gradient
end
const SHARED_HAVE = (:B, :I, :h, :y, :a, :phi)

function weighted_bytes(k, r, g, x, z)
    k(x, z)
    ad_value_and_gradient!(r, g, x, z)
    ((@allocated k(x, z)), (@allocated ad_value_and_gradient!(r, g, x, z)))
end

@testset "deep broadcast operands of a stored and a lazy reader" begin
    spec = SharedCellFixture.weighted_difference
    x, z = [0.2, 0.7, 1.5], [-0.5, 0.8, 1.1]
    k = prepare_nonallocating(spec, x, z; have=(:x, :z), want=:total)
    code = string(code_expr(k))
    @test occursin(r"\benergy = __cache_apply__\(", code)
    @test occursin(r"\bcurve = __cache_apply__\(", code)
    @test occursin(r"\bdelta = ReactiveKernels\._cell_array_broadcast", code)
    @test occursin(r"\bshifted = ReactiveKernels\._cell_array_broadcast", code)
    r = prepare_ad(k, AutoEnzyme(mode=Enzyme.Reverse), x, z; active=:x,
                   type_stability=:error, type_stability_level=:all)
    for (a, b) in ((x, z), (reverse(x), -z), (Float64[], Float64[]),
                   (repeat(x, 20), repeat(z, 20)), (x, z))
        saved = copy(a), copy(b)
        weight = sqrt.(a .* (a .+ abs.(b)))
        delta = ((b .+ a .* (b .- a)) .- b) .+ 0.25
        value = sum(weight .* delta)
        gradient = delta .* (2 .* a .+ abs.(b)) ./ (2 .* weight) .+ weight .* (b .- 2 .* a)
        g = similar(a)
        @test k(a, b) ≈ value
        @test first(ad_value_and_gradient!(r, g, a, b)) ≈ value
        @test g ≈ gradient
        @test weighted_bytes(k, r, g, a, b) == (0, 0)
        @test g ≈ gradient
        @test (a, b) == saved
    end
    @test_throws DomainError k([-0.5], [1.0])
    @test_throws DimensionMismatch k(x, z[1:2])
end

@testset "a composed value two statements read fills one buffer" begin
    F = SharedCellFixture
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    bytes = Tuple{Int,Int}[]
    for n in (0, 1, 9, 40)
        B, I, h, y = shared_cell_data(n)
        args = (B, I, h, y, 0.3, 4.0)
        saved = deepcopy(args)
        ordinary = prepare(F.shared_predictor)
        k = prepare_nonallocating(F.shared_predictor, args...; have=SHARED_HAVE, want=:total)
        code = string(code_expr(k))
        # `eta` is one step's buffer, and both readers read that buffer.
        @test occursin(r"\beta = __cache_apply__\(", code)
        @test !occursin(r"\beta = ReactiveKernels\._cell_array_broadcast", code)
        @test k(args...) ≈ shared_value(args...) atol=1e-12
        @test k(args...) ≈ ordinary(args...) atol=1e-12
        da = prepare_ad(k, backend, args...; active=:a)
        @test ad_gradient(da, args...) ≈ sum(shared_row_partials(args...); init=0.0) atol=1e-12
        dB = prepare_ad(k, backend, args...; active=:B)
        @test ad_gradient(dB, args...) ≈ shared_B(args...) atol=1e-12
        @test args == saved
        k(args...); ad_gradient(da, args...)
        push!(bytes, ((@allocated k(args...)), (@allocated ad_gradient(da, args...))))
    end
    # The buffer is reused: no call after the first allocates more for more rows.
    @test bytes[3] == bytes[4]

    # Read by one statement, the value stays an entry its reader computes.
    B, I, h, y = shared_cell_data(9)
    single = prepare_nonallocating(F.single_reader, B, I, h, y, 0.3, 4.0;
                                   have=SHARED_HAVE, want=:total)
    @test occursin(r"\beta = ReactiveKernels\._cell_array_broadcast", string(code_expr(single)))
    eta = shared_eta(B, I, h, 0.3)
    @test single(B, I, h, y, 0.3, 4.0) ≈ sum(y .* log.(F.shared_link.(eta) .* 4.0)) atol=1e-12

    # A composed value that is a plate's axis marker as well as its only lane
    # stays lazy: the marker reads no entry (RK 0.1.432 stored it, one more
    # pass per call for nothing).
    lane = prepare_nonallocating(F.single_lane, B, I, h, 0.3; have=(:B, :I, :h, :a), want=:total)
    code = string(code_expr(lane))
    @test occursin(r"\beta = ReactiveKernels\._cell_array_broadcast", code)
    @test occursin("plate_axis", code)
    @test lane(B, I, h, 0.3) ≈ sum(abs2, eta) atol=1e-12
    dl = prepare_ad(lane, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, 0.3; active=:a)
    @test ad_gradient(dl, B, I, h, 0.3) ≈ 2sum(eta) atol=1e-12
end

# The plate's scheduling queries of a lane are not readers: both shapes of a
# Beta with a logit mean stay entries the plate computes, as in the allocating
# program. Counted as readers they were stored, one more pass and one buffer
# per shape on every call.
const LANE_QUERIES = (GlobalRef(ReactiveKernels, :_plate_dependency_changed),
    GlobalRef(ReactiveKernels, :_authored_plate_is_axis),
    GlobalRef(ReactiveKernels, :_plate_unconditional_root))
lane_query(ex) = Meta.isexpr(ex, :call) && first(ex.args) in LANE_QUERIES
lane_queries(ex, lane) = ex isa Expr ?
    (lane_query(ex) && last(ex.args) === lane) + sum(a -> lane_queries(a, lane), ex.args; init=0) : 0
without_queries(ex) = lane_query(ex) ? true :
    ex isa Expr ? Expr(ex.head, map(without_queries, ex.args)...) : ex
@testset "a plate's scheduling queries of a lane are not its readers" begin
    F = SharedCellFixture
    x, y, kappa = [0.0, 0.5, -0.25], [0.2, 0.7, 0.4], 5.0
    k = prepare_nonallocating(F.scheduled_lanes)
    code = string(code_expr(k))
    @test !occursin("_plate_dependency_changed", code)
    @test occursin(r"\ba = ReactiveKernels\._cell_array_broadcast", code)
    @test occursin(r"\bb = ReactiveKernels\._cell_array_broadcast", code)
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    # Beside a matrix a vector still moves at every cell: no queries, no buffer.
    # Without declared types the queries are there.
    Y = [0.2 0.7; 0.4 0.6; 0.9 0.3]
    rows, undeclared = prepare_nonallocating(F.scheduled_rows), prepare_nonallocating(F.undeclared_rows)
    @test !occursin("_plate_dependency_changed", string(code_expr(rows)))
    for r in (rows, undeclared)
        @test occursin(r"\ba = ReactiveKernels\._cell_array_broadcast", string(code_expr(r)))
        for x in (x, [0.5])
            @test r(0.3, x, Y) ≈ sum((0.3 .+ 2 .* x .- 1) .* log.(Y)) rtol=1e-13
            dr = prepare_ad(r, backend, 0.3, x, Y; active=:u)
            @test ad_gradient(dr, 0.3, x, Y) ≈ sum(log, Y) rtol=1e-12
        end
    end
    # No kernel shows the count by its buffers: a lane of unknown type is never stored,
    # and one of a known type is not asked. So the count itself, over the same program
    # with the plate's loop in place, as it stands when the readers are counted.
    program = ReactiveKernels._inline_plate_programs(code_expr(undeclared))
    @test lane_queries(program, :a) == 3
    @test ReactiveKernels._nonalloc_entry_reads(program, Set([:a])) ==
        ReactiveKernels._nonalloc_entry_reads(without_queries(program), Set([:a])) > 0
    # Only the three-level operand of `a` exceeds the fusion limit.
    @test occursin(r"\bmu = __cache_apply__\(", code)
    @test count("_cell_broadcast_recipe", code) == 1
    scheduled_bytes(k, u, x, y, kappa) = (k(u, x, y, kappa);
        @allocated k(u, x, y, kappa))
    @test scheduled_bytes(k, 0.3, x, y, kappa) == 0
    allocating = prepare(F.scheduled_lanes)
    for u in (-0.4, 0.0, 0.3)
        @test k(u, x, y, kappa) ≈ allocating(u, x, y, kappa) rtol=1e-13
        dk = prepare_ad(k, backend, u, x, y, kappa; active=:u)
        da = prepare_ad(allocating, backend, u, x, y, kappa; active=:u)
        @test ad_gradient(dk, u, x, y, kappa) ≈ ad_gradient(da, u, x, y, kappa) rtol=1e-12
    end
end

# A broadcast the composition stores takes its buffer under a declaration of
# its name too. Since declarations are kept in the program (RK 0.1.443) the
# declared statement is the conversion of that broadcast, which the step
# program left as it was: a fresh array at every call and one more for its
# cotangent (RKPPL's probit mean, 1,088 B per gradient at 60 rows).
@testset "a stored broadcast keeps its buffer under a declaration" begin
    F = SharedCellFixture
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    stored_value(x, y, a) = sum(y .* log.(F.shared_link.(a .+ 2.0 .* x)); init=0.0)
    bytes = Dict{Symbol,Vector{Tuple{Int,Int}}}()
    for (name, spec) in ((:declared, F.declared_stored), (:undeclared, F.undeclared_stored)),
            n in (9, 40)
        x, y = [0.1 * sin(i) for i in 1:n], [0.2 * cos(i) for i in 1:n]
        args = (x, y, 0.3)
        k = prepare_nonallocating(spec, args...; have=(:x, :y, :a), want=:total)
        code = string(code_expr(k))
        # `mu`'s broadcast is one step's buffer in both spellings; declared,
        # the declaration converts that step's value
        # (`_nonalloc_declared_broadcast!`, RK 0.1.550).
        if name === :declared
            m = match(r"\bmu = ReactiveKernels\._cell_array_as\(AbstractVector, (var\"[^\"]+\"|[^\s(),]+)\)", code)
            @test m !== nothing && occursin(m.captures[1] * " = __cache_apply__(", code)
        else
            @test occursin(r"\bmu = __cache_apply__\(", code)
        end
        @test k(args...) ≈ stored_value(args...) atol=1e-12
        @test k(args...) ≈ prepare(spec)(args...) atol=1e-12
        da = prepare_ad(k, backend, args...; active=:a)
        @test ad_gradient(da, args...) ≈
            sum(y .* (1 .- F.logistic.(args[3] .+ 2.0 .* x)); init=0.0) atol=1e-12
        k(args...); ad_gradient(da, args...)
        push!(get!(bytes, name, Tuple{Int,Int}[]),
            ((@allocated k(args...)), (@allocated ad_gradient(da, args...))))
    end
    # Nothing more for more rows, and the declaration costs nothing.
    @test bytes[:declared][1] == bytes[:declared][2]
    @test bytes[:declared] == bytes[:undeclared]
end

# A whole column of a product read as its own statement is read in place, as
# the inline read is: the step program's gradient allocates the same for both
# spellings and nothing more for more rows (snag cell-array-gathe-9104f7a5:
# each named column was copied at every call, with a second vector for the
# copy's cotangent, 2,976 B per gradient at 80 rows against 32 B inline).
column_data(n) = (reshape(collect(range(-1.0, 1.0; length=3n)), n, 3),
    reshape(collect(range(0.2, 0.9; length=6)), 3, 2),
    [0.1 * sin(i) for i in 1:n], [0.2 * cos(i) for i in 1:n])
column_residuals(X, W, h, y, a) = y .- (a .+ X * W .+ h)

@testset "a named whole column is read in place by a non-allocating gradient" begin
    F = SharedCellFixture
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    bytes = Dict{Tuple{Symbol,Int},Int}()
    for (label, spec) in ((:named, F.named_columns), (:inline, F.inline_columns)), n in (8, 80)
        X, W, h, y = column_data(n)
        args = (X, W, h, y, 0.3)
        saved = deepcopy(args)
        k = prepare_nonallocating(spec, args...; have=(:X, :W, :h, :y, :a), want=:total)
        @test k(args...) ≈ sum(abs2, column_residuals(args...)) atol=1e-12
        dW = prepare_ad(k, backend, args...; active=:W)
        gradient = similar(W)
        ad_value_and_gradient!(dW, gradient, args...)
        @test gradient ≈ -2 .* (X' * column_residuals(args...)) atol=1e-12
        @test args == saved
        ad_value_and_gradient!(dW, gradient, args...)
        bytes[(label, n)] = @allocated ad_value_and_gradient!(dW, gradient, args...)
    end
    @test bytes[(:named, 8)] == bytes[(:named, 80)]
    @test bytes[(:named, 80)] == bytes[(:inline, 80)]
end
