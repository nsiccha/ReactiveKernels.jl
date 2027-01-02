module ADSplitTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme, Test
const RK = ReactiveKernels
const backend = AutoEnzyme(; mode = Enzyme.Reverse)

# The differentiated body of a large program runs in separately compiled
# pieces (`ad_split.jl`, snag `rkbrmi-start-up-c31e3789`). A program large
# enough to split by itself takes minutes to compile, so these tests split
# small ones by lowering the two sizes (`_AD_SPLIT_SIZES_SCOPE`).

# Each predictor has its own design matrix, built from the parameters.
@kernel predictors(b::Vector{Float64}, x::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    X1 = hcat(exp.(b[1] .* x[1]), exp.(b[2] .* x[1]), exp.(b[3] .* x[1]))
    mu1 = X1 * view(b, 1:3)
    l1 = sum(abs2, y[1] .- mu1)
    X2 = hcat(exp.(b[4] .* x[2]), exp.(b[5] .* x[2]), exp.(b[6] .* x[2]))
    mu2 = X2 * view(b, 4:6)
    l2 = sum(abs2, y[2] .- mu2)
    X3 = hcat(exp.(b[7] .* x[3]), exp.(b[8] .* x[3]), exp.(b[9] .* x[3]))
    mu3 = X3 * view(b, 7:9)
    l3 = sum(abs2, y[3] .- mu3)
    total::Float64 = l1 + l2 + l3
    return total
end

# Plates, whose loops and running totals the lowering writes into the body, and
# a value every later statement reads.
@kernel plates(b::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    scale = exp(b[1])
    p1 = plate(x, y) do xi, yi
        -0.5 * ((yi - b[2] * xi) / scale)^2 - log(scale)
    end
    s1 = sum(p1)
    p2 = plate(x, y) do xi, yi
        xi > 0 ? -abs2(yi - b[3] * xi) / scale : b[3] * yi
    end
    s2 = sum(p2)
    p3 = plate(x, y) do xi, yi
        cos(b[4] * xi) * yi * scale
    end
    s3 = sum(p3)
    total::Float64 = s1 + s2 * s3
    return total
end

# The final body the backend differentiates, and how many pieces it calls.
function body(prepared)
    f = getfield(prepared.call, 1)
    while !(f isa RK.RuntimeGeneratedFunctions.RuntimeGeneratedFunction)
        f = getfield(f, 1)
    end
    RK._program_expression(f)
end
statements(prepared) = filter(s -> !(s isa LineNumberNode), body(prepared).args[2].args)
is_piece(s) = s isa Expr && (s.head === :call ? first(s.args) isa RK._PlateCall :
    s.head === :(=) && is_piece(s.args[2]))
pieces(prepared) = count(is_piece, statements(prepared))

prepared_gradient(k, b, sizes; kw...) =
    task_local_storage(() -> prepare_ad(k, backend, b; active = :b, kw...), RK._AD_SPLIT_SIZES_SCOPE, sizes)
evaluate(prepared, b) = (g = similar(b); (ad_value_and_gradient!(prepared, g, b)[1], g))
const WHOLE = (typemax(Int), 1)
const EXT = Base.get_extension(RK, :ReactiveKernelsEnzymeExt)
const SPLITS = isdefined(Enzyme, :has_dogfood_repair) &&
    EXT._ad_split_available(Enzyme.has_dogfood_repair, VERSION)

@testset "split eligibility excludes the Julia 1.10 guarded-read regression" begin
    # benchmark/repro_enzyme_guarded_read_split.jl records a silent zero on
    # Julia 1.10 from libEnzyme d106f97c until the repair in 9e85705d.
    before = (:forward_over_reverse_tape, :batched_box_float_shadow)
    affected = (before..., :array_grow_callee_shadow_address)
    repaired = (affected..., :reverse_only_array_shadows)
    @test !EXT._ad_split_available(in((:forward_over_reverse_tape,)), v"1.10.12")
    @test !EXT._ad_split_available(in((:batched_box_float_shadow,)), v"1.10.12")
    @test EXT._ad_split_available(in(before), v"1.10.12")
    @test !EXT._ad_split_available(in(affected), v"1.10.12")
    @test EXT._ad_split_available(in(repaired), v"1.10.12")
    @test EXT._ad_split_available(in(affected), v"1.12.7")
end

x3 = [collect(range(-1.0, 1.0; length = n)) for n in (5, 7, 4)]
y3 = [sin.(1:n) for n in (5, 7, 4)]
xs, ys = collect(range(-1.0, 1.0; length = 9)), cos.(1:9)
kernel(spec, x, y) = prepare_nonallocating(spec; have = (:b, :x, :y), want = :total, bound = (; x, y))

@testset "a split body computes the whole body's value and gradient" begin
    for (spec, x, y, points, sizes) in
            ((predictors, x3, y3, [[sin(i + s) / 5 for i in 1:9] for s in 0:2], (200, 60)),
             (plates, xs, ys, [[0.1, 0.4, -0.3, 0.8], [-0.7, 0.0, 1.5, -2.0]], (1, 40)))
        k = kernel(spec, x, y)
        whole = prepared_gradient(k, first(points), WHOLE)
        split, reports = ad_split_report() do
            prepared_gradient(k, first(points), sizes; type_stability = :error)
        end
        @test pieces(whole) == 0
        @test SPLITS ? pieces(split) >= 2 : pieces(split) == 0
        report = only(reports)
        @test report.operator === :gradient
        @test report.threshold == first(sizes)
        @test report.pieces == pieces(split)
        if SPLITS
            @test (report.status, report.reason) == (:split, :extracted)
            @test report.statements >= report.threshold
        end
        for b in points
            (v0, g0), (v1, g1) = evaluate(whole, b), evaluate(split, b)
            @test v1 ≈ v0 rtol = 1e-14
            @test v1 ≈ k(b) rtol = 1e-13
            @test g1 ≈ g0 rtol = 1e-13
            h = 1e-6
            differences = map(eachindex(b)) do i
                e = [j == i ? h : 0.0 for j in eachindex(b)]
                (k(b .+ e) - k(b .- e)) / 2h
            end
            @test g1 ≈ differences rtol = 1e-6
        end
    end
end

@testset "an ordinary program stays whole" begin
    k = kernel(predictors, x3, y3)
    b = [sin(i) / 5 for i in 1:9]
    default, reports = ad_split_report() do
        prepare_ad(k, backend, b; active = :b)
    end
    report = only(reports)
    @test report.status === :ineligible
    @test report.threshold == RK._AD_SPLIT_MIN_CODE
    @test report.pieces == 0
    if SPLITS
        @test report.reason === :below_threshold
        @test 0 < report.statements < report.threshold
    end
    @test pieces(default) == 0
    @test body(default) == body(prepared_gradient(k, b, WHOLE))
end

@testset "an Enzyme that cannot compile pieces gets none" begin
    @test RK._AD_SPLIT_ENZYME[] == SPLITS
    k = kernel(predictors, x3, y3)
    b = [sin(i) / 5 for i in 1:9]
    RK._AD_SPLIT_ENZYME[] = false
    whole, reports = try
        ad_split_report(() -> prepared_gradient(k, b, (200, 60)))
    finally
        RK._AD_SPLIT_ENZYME[] = SPLITS
    end
    @test pieces(whole) == 0
    @test only(reports) == (; operator = :gradient, status = :ineligible, reason = :enzyme_build,
                              statements = nothing, threshold = 200, pieces = 0)
    @test RK._ad_split_supported(backend) == SPLITS
    @test !RK._ad_split_supported(AutoForwardDiff())
end

@testset "bindings of one program, and other array lengths, share the pieces" begin
    b = [sin(i) / 5 for i in 1:9]
    first_binding, original = ad_split_report() do
        prepared_gradient(kernel(predictors, x3, y3), b, (200, 60))
    end
    longer = [collect(range(-2.0, 1.0; length = n)) for n in (40, 2, 13)]
    k = kernel(predictors, longer, [cos.(eachindex(x)) for x in longer])
    second_binding, reports = ad_split_report() do
        prepared_gradient(k, b, (200, 60))
    end
    @test only(reports) == only(original)
    @test only(reports).pieces == pieces(second_binding)
    @test typeof(second_binding.call) === typeof(first_binding.call)
    (v0, g0), (v1, g1) = evaluate(prepared_gradient(k, b, WHOLE), b), evaluate(second_binding, b)
    @test v1 ≈ v0 rtol = 1e-14
    @test g1 ≈ g0 rtol = 1e-13
end

@kernel quadratic(b::Vector{Float64}) = begin
    total::Float64 = sum(abs2, b)
    return total
end

@testset "only completed preparations in the innermost scope and current task" begin
    b = [0.2, -0.5]
    k = prepare_nonallocating(quadratic; have = :b, want = :total)
    # No bound operands. The program reaches the size threshold but cannot
    # fill even one piece of this size.
    prepare_one() = prepared_gradient(k, b, (1, 100_000_000))
    first_ad = prepare_one() # populate the cache without a collector
    value, reports = ad_split_report() do
        @test_throws ArgumentError prepare_ad(k, backend, b; active = ())
        @test_throws ErrorException ad_split_report(() -> error("stop"))
        p = prepare_one()
        inner = ad_split_report(prepare_one)
        @test only(inner.reports).threshold == 1
        fetch(@async prepare_one())
        prepared_gradient(k, b, WHOLE)
        evaluate(p, b)
    end
    @test value == evaluate(first_ad, b)
    @test value[2] ≈ 2b
    @test [r.threshold for r in reports] == [1, first(WHOLE)]
    if SPLITS
        report = first(reports)
        @test (report.status, report.reason) == (:fallback, :too_few_groups)
        @test report.pieces == pieces(first_ad) == 0
        @test report.statements == last(reports).statements >= 1
    end
    @test isempty(ad_split_report(() -> evaluate(first_ad, b)).reports)
end

@testset "count only pieces that survive extraction" begin
    # A block that writes a parameter stays inline. One or both of the
    # proposed pieces disappear, even though grouping found two.
    block(s) = RK._plate_block(Expr(:block, s))
    for (second, result, expected) in ((:(b = b * b), :b, 0), (:(v = b * b), :v, 1))
        ast = Expr(:function, Expr(:tuple, :b),
            Expr(:block, block(:(b = b + b)), block(second), Expr(:return, result)))
        extracted = RK._extract_plate_programs(ast; caches = true)
        entry = RK._ad_split_extracted(extracted, 100)
        @test (entry.status, entry.reason) == (:fallback, :too_few_pieces)
        calls = count(is_piece, RK._program_expression(entry.body).args[2].args)
        @test entry.pieces == calls == expected
        @test entry.body(3.0) == 36.0
    end
end

# A body large enough to group needs two reads of a copy. Nothing but the copy
# holds its source, so a collection in between once left a large program whole.
@generated collecting(x) = (GC.gc(); :(x + 1))
@testset "split sizes survive collection and only grouping needs locals" begin
    ast = Expr(:->, Expr(:tuple, :b), Expr(:block, :(u = $collecting(b)), :(return u)))
    statements = RK._ad_split_statements(ast)
    profile_for(T, threshold) =
        RK._ad_split_profile(ast, statements, Any[T], threshold, Base.get_world_counter())
    read = profile_for(Float64, 0)
    @test read.code[1] > 0
    @test read.locals[:u] == Any[Float64]
    @test read.total == sum(read.code)
    small = profile_for(Float64, read.total + 1)
    @test small.locals === nothing
    @test small.code === read.code
    boundary = profile_for(Float64, read.total)
    @test boundary.code === read.code
    @test boundary.locals == read.locals
    other = profile_for(Int, 0)
    @test other.code !== read.code
    @test other.locals[:u] == Any[Int]
end

module SplitWorld
using ReactiveKernels, Test
const RK = ReactiveKernels

# The argument types, body and thresholds stay the same. A new method changes
# the inlined code, invalidating both the counts and the memoized decision.
@inline step(x::Real) = x + 1
const body = RK._compile_as_written(Expr(:->, Expr(:tuple, :x),
    Expr(:block, :(u = $step(x)), :(return u))))
const memo = RK._ExternalizedBodies()
measure(cache) = RK._ad_cached_split!(cache, body, (1.0,), [1], (typemax(Int), 1))
const before = measure(memo)
@inline step(x::Float64) = (x * x - x) * (x + 3.0) + x
@testset "split counts and decisions follow method changes" begin
    after = measure(memo)
    @test after.statements > before.statements
    @test after.statements == measure(nothing).statements
end
end

# The grouping on its own: which statements may move, and where a piece ends.
profile(statements, code, types) = (; code,
    locals = Dict{Symbol,Vector{Any}}(name => Any[T] for (name, T) in types))
function grouped(statements, code, types; active = Set([:b]), piece = 10)
    ast = Expr(:function, :((__constants__, __callables__, __caches__, b)), Expr(:block, statements...))
    out = RK._ad_split(ast, Any[statements...], profile(statements, code, types), active, piece)
    out === nothing ? nothing : out.args[2].args
end
called(s) = s isa Expr && s.head === :(=) && s.args[2] isa Expr &&
    first(s.args[2].args) isa RK._PlateProgram
returned(s) = s.args[1] isa Symbol ? [s.args[1]] : s.args[1].args

@testset "what a piece may return" begin
    floats(names...) = [name => Float64 for name in names]
    # Two pieces, with the data-only call between them left in the body.
    data_between = grouped([:(u = f(b)), :(d = g(__constants__[1])), :(v = h(u, d, b)), :(return v)],
                           [10, 10, 10, 0], floats(:u, :d, :v))
    @test [called(s) for s in data_between] == [true, false, true, false]
    @test data_between[2] == :(d = g(__constants__[1]))
    # A type never leaves the piece that computes it, so its readers join it.
    typed = grouped([:(T = typeof(b)), :(u = f(T, b)), :(v = h(u, b)), :(return v)],
                    [10, 10, 10, 0], [:T => Type{Float64}, floats(:u, :v)...])
    @test [called(s) for s in typed] == [true, true, false]
    @test returned(typed[1]) == [:u]
    # Nor does a value of no one type, or one assigned on some paths only.
    for first_statement in (:(u = f(b)), :(if b > 0; u = f(b); end))
        T = first_statement.head === :if ? Float64 : Union{Nothing,Float64}
        out = grouped([first_statement, :(v = h(u, b)), :(w = h(v, b)), :(return w)],
                      [10, 10, 10, 0], [:u => T, floats(:v, :w)...])
        @test returned(out[1]) == [:v]
    end
    # A conditional binding cannot cross a cut until a later assignment
    # guarantees a value on both paths. It can then leave before its last use.
    definite = grouped([:(if b > 0; u = f(b); end), :(u = g(b)), :(v = h(u, b)), :(return v)],
                       [10, 10, 10, 0], floats(:u, :v))
    @test [called(s) for s in definite] == [true, true, false]
    @test returned(definite[1]) == [:u]
    # One piece alone is no split.
    @test grouped([:(u = f(b)), :(return u)], [10, 0], floats(:u)) === nothing
end

@testset "loop and nested array results crossing a reverse call" begin
    loop = :(for i in eachindex(a); a[i] += b; end)
    work = [:(a = f(b)), :(c = g(b)), loop, :(u = h(a, b)), :(v = j(u, c)), :(return v)]
    sizes = [3, 3, 4, 10, 10, 0]
    vectors = [:a => Vector{Float64}, :c => Vector{Float64}, :u => Float64, :v => Float64]
    # Keep both results and the loop in the caller, with the same two
    # independent cuts afterwards.
    out = grouped(work, sizes, vectors)
    @test out[1:3] == work[1:3]
    @test [returned(s) for s in out if called(s)] == [[:u], [:v]]
    # The same two columns of a straight-line calculation can leave together.
    columns = copy(work)
    columns[3] = :(a = scale(a, b))
    @test returned(first(grouped(columns, sizes, vectors))) == [:a, :c]
    # A single vector and a scalar also do not require keeping the loop inline.
    scalar = [:a => Vector{Float64}, :c => Float64, :u => Float64, :v => Float64]
    @test returned(first(grouped(work, sizes, scalar))) == [:a, :c]

    table = [:(a = cells(b)), :(u = h(a, b)), :(v = j(u, b)), :(return v)]
    nested = [:a => Vector{Vector{Float64}}, :u => Float64, :v => Float64]
    out = grouped(table, [10, 10, 10, 0], nested)
    @test first(out) == first(table)
    @test [returned(s) for s in out if called(s)] == [[:u], [:v]]
    @test grouped([table[1], table[2], :(return u)], [10, 10, 0], nested) === nothing
end

@testset "set-up statements move only past what they do not read" begin
    floats = [name => Float64 for name in (:u, :v, :w, :a, :c)]
    # `c` names data and is read by the second piece: it runs before the first.
    out = grouped([:(u = f(b)), :(c = __constants__[2]), :(v = f(u, b)), :(w = h(v, c, b)), :(return w)],
                  [5, 0, 5, 10, 0], floats)
    @test out[1] == :(c = __constants__[2])
    @test returned(out[2]) == [:v] && returned(out[3]) == [:w]
    # `a` names a value the piece computes: it stays after it.
    out = grouped([:(u = f(b)), :(a = u), :(v = f(a, b)), :(w = h(v, b)), :(return w)],
                  [5, 0, 5, 10, 0], floats)
    @test returned(out[1]) == [:v]
    @test occursin("a = u", string(out[1]))
end

@testset "a chain of loads joins its last reader at the operand limit" begin
    # The grouping pass counts b, the table name and each distinct slot.
    n = RK._PLATE_CALL_MAX_ARGUMENTS - 2
    slots = [:(__constants__[$i]) for i in 1:n]
    function chain(slot)
        grouped([:(u = f(b, $(slots...))), :(c = __constants__[$slot]), :(d = c),
                 :(v = h(u, d, b)), :(w = g(v, b)), :(return w)],
                [5, 0, 0, 5, 10, 0], [name => Float64 for name in (:u, :c, :d, :v, :w)])
    end
    # Reusing a slot costs no extra operand. The two aliases are now local.
    same = chain(1)
    @test [called(s) for s in same] == [true, true, false]
    @test returned(same[1]) == [:v]
    # A new slot pushes the cut before v. Both loads stay outside the first piece.
    extra = chain(n + 1)
    @test extra[1:2] == [:(c = __constants__[$(n + 1)]), :(d = c)]
    @test called(extra[3]) && returned(extra[3]) == [:u]
end
end
