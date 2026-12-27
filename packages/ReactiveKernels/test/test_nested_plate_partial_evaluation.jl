module NestedPlatePartialEvaluationTests
using ReactiveKernels, Enzyme, Test
using DifferentiationInterface: AutoEnzyme

@kernel nested_terms(groups::Vector{Vector{Int}}, cuts::Vector{Vector{Float64}},
                     x::Float64) = begin
    terms = plate(groups, cuts) do group, cut
        rows = plate(group) do y
            y > 0 ? x * log(cut[1]) : x * log(cut[end]) + length(cut)
        end
        sum(rows)
    end
    return sum(terms)
end

@kernel nested_rows(groups::Vector{Vector{Int}}, cuts::Vector{Vector{Float64}},
                    x::Float64) = begin
    rows = plate(groups, cuts) do group, cut
        plate(group) do y
            x * log(cut[1]) + y
        end
    end
    return rows
end

function oracle(groups, cuts, x)
    total, slope = 0.0, 0.0
    for (group, cut) in zip(groups, cuts), y in group
        l = y > 0 ? log(cut[1]) : log(cut[end])
        total += x*l + (y > 0 ? 0 : length(cut))
        slope += l
    end
    total, slope
end

# A summed plate's loop has a direct-read copy taken when its arrays span the
# plate (`ReactiveKernels._plate_direct_read_loop`); it is the same loop, so
# only the loop it copies is counted.
_spans_check(c) = c isa Expr && (c.head === :&& ? _spans_check(c.args[1]) :
    c.head === :call && c.args[1] == GlobalRef(ReactiveKernels, :_plate_spans_axis))
head_count(ex, head) = ex isa ReactiveKernels._PlateProgram ? head_count(ex.ast, head) :
    ex isa Expr && ex.head === :if && length(ex.args) == 3 && _spans_check(ex.args[1]) ?
    head_count(ex.args[3], head) :
    ex isa Expr ?
    (ex.head === head) + sum(arg -> head_count(arg, head), ex.args; init=0) : 0
# The `if` that selects a plate's variant from its arguments' runtime types
# (`isconcretetype(T) && T <: D` for each authored check).
type_guard(c) = Meta.isexpr(c, :&&) ? all(type_guard, c.args) :
    Meta.isexpr(c, :call, 2) && occursin("isconcretetype", string(c.args[1])) ||
    Meta.isexpr(c, :call, 3) && c.args[1] == GlobalRef(Core, :(<:))
# `for` loops of the program as authored. Since RK 0.1.448 (CHANGELOG 0.1.447,
# "Native plate lowering can select a dimensional loop from runtime type
# evidence while retaining a checked fallback") a plate whose authored checks
# its declared argument types cannot prove lowers to `if <types prove the
# checks> <loops without them> else <checked loop> end`; the fast arm may
# split its loop (direct reads, then a SIMD loop). Count the checked arm,
# and of a spanning-axis branch only the loop it copies, as `head_count` does.
function checked_arm_loops(ex)
    ex isa ReactiveKernels._PlateProgram && return checked_arm_loops(ex.ast)
    ex isa Expr || return 0
    ex.head === :if && length(ex.args) == 3 &&
        (type_guard(ex.args[1]) || _spans_check(ex.args[1])) &&
        return checked_arm_loops(ex.args[3])
    Int(ex.head === :for) + sum(checked_arm_loops, ex.args; init = 0)
end
scalar_caches(kernel) = [r.op.value for r in kernel.plan.recipes
    if r.op isa ReactiveKernels._BoundConstant && r.op.value isa Vector{Float64}]
# Factor hoisting retains a fixed fallback loop beside the optimized loop.
# Depth checks that binding removes the inner axis from every alternative;
# the size comparison below independently checks bounded emitted-body growth.
loop_depth(ex) = ex isa ReactiveKernels._PlateProgram ? loop_depth(ex.ast) :
    ex isa Expr ? (ex.head === :for) + maximum(loop_depth, ex.args; init=0) : 0

@testset "nested shared bound scalars preserve lazy cells" begin
    for (groups, cuts) in (
        ([[1,0], [0], Int[]], [[1.5,2.5], [-1.0,4.0], Float64[]]),
        ([[0]], [[0.0,4.0]]),
        ([[0]], [[NaN,4.0]]),
        ([Int[]], [Float64[]]),
        (Vector{Vector{Int}}(), Vector{Vector{Float64}}()),
        ([[1], [0,1,0]], [[2.0], [3.0,5.0]]))
        saved = deepcopy((groups,cuts))
        kernel = prepare(nested_terms; bound=(;groups,cuts), type_stability=:error)
        for x in (0.3, 1.7)
            value, slope = oracle(groups,cuts,x)
            @test kernel(x) ≈ value
            @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
                Enzyme.Active, Enzyme.Active(x)))) ≈ slope
        end
        @test isequal((groups,cuts), saved)
    end
    # A failed speculative read stays under the original loop and branch.
    groups, cuts = [[1]], [[-1.0,4.0]]
    throwing = prepare(nested_terms; bound=(;groups,cuts))
    @test_throws DomainError throwing(0.3)
    groups, cuts = [[0]], [Float64[]]
    bounds = prepare(nested_terms; bound=(;groups,cuts))
    @test_throws BoundsError bounds(0.3)
    # Declining a lift also preserves selected nonfinite results.
    for low in (0.0, NaN)
        kernel = prepare(nested_terms; bound=(;groups=[[1]], cuts=[[low,4.0]]))
        @test isequal(kernel(0.3), 0.3*log(low))
        @test isequal(only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
            Enzyme.Active, Enzyme.Active(0.3)))), log(low))
    end
end

@testset "nested scalar caches retain runtime loops and rebind" begin
    original = plan(nested_terms)
    graph_values, graph_recipes = copy(original.graph.values), copy(original.graph.recipes)
    first_kernel = nothing
    for n in (2, 29)
        groups = [isodd(i) ? [1,0] : [0,1,0] for i in 1:n]
        cuts = [[1.0+i/10, 2.0+i/5] for i in 1:n]
        kernel = prepare(nested_terms; bound=(;groups,cuts), type_stability=:error)
        @test kernel(0.7) ≈ first(oracle(groups,cuts,0.7))
        ast = code_expr(kernel)
        @test head_count(ast, :for) == 2
        @test log.(first.(cuts)) in scalar_caches(kernel)
        @test log.(last.(cuts)) in scalar_caches(kernel)
        if first_kernel === nothing
            first_kernel = kernel
        else
            @test typeof(kernel.f) === typeof(first_kernel.f)
            @test head_count(ast, :if) == head_count(code_expr(first_kernel), :if)
        end
    end
    @test original.graph.values == graph_values
    @test original.graph.recipes == graph_recipes
    @test isempty(scalar_caches(prepare(nested_terms)))
    # Rebinding after a refused speculation must not retain stale cached data
    # or the previous binding's refusal decision.
    rebound = prepare(nested_terms; bound=(;groups=[[1,0]], cuts=[[2.0,5.0]]))
    @test rebound(0.7) ≈ first(oracle([[1,0]], [[2.0,5.0]], 0.7))
    @test [log(2.0)] in scalar_caches(rebound)
    @test [log(5.0)] in scalar_caches(rebound)
end

@testset "nested cached scalars do not share result storage" begin
    groups, cuts = [[1,2], Int[], [3]], [[2.0], Float64[], [4.0]]
    saved = deepcopy((groups,cuts))
    kernel = prepare(nested_rows; bound=(;groups,cuts), type_stability=:error)
    expected = [[0.3*log(2)+1, 0.3*log(2)+2], Float64[], [0.3*log(4)+3]]
    first_result = kernel(0.3)
    @test first_result ≈ expected
    first_result[1][1] = -100.0
    @test kernel(0.3) ≈ expected
    @test (groups,cuts) == saved
end

@kernel count_terms(counts::Vector{Int}) = begin
    terms = plate(counts) do y
        log(Float64(y) + 1)
    end
    return sum(terms)
end

@kernel bound_nested_score(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        count_terms(y) * a
    end
    return sum(terms)
end

const bound_calls = Ref(0)
counted_term(y) = (bound_calls[] += 1; log(Float64(y) + 1))
@kernel counted_terms(counts::Vector{Int}) = begin
    terms = plate(counts) do y
        counted_term(y)
    end
    return sum(terms)
end
@kernel counted_score(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        counted_terms(y) * a
    end
    return sum(terms)
end

@kernel guarded_score(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        a > 0 ? count_terms(y) * a : 0.0
    end
    return sum(terms)
end

@kernel safe_terms(counts::Vector{Int}) = begin
    terms = plate(counts) do y
        y >= 0 ? log(Float64(y) + 1) : 0.0
    end
    return sum(terms)
end
@kernel safe_score(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        safe_terms(y) * a
    end
    return sum(terms)
end

@kernel scan_terms(counts::Vector{Int}) = begin
    terms = scan(counts; init=0.0) do carry, y
        next = carry + log(Float64(y) + 1)
        (next, next)
    end
    return sum(terms)
end
const PREPARED_TERMS = prepare(count_terms)
@kernel bound_scan_score(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        scan_terms(y) * a
    end
    return sum(terms)
end
@kernel bound_prepared_score(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        PREPARED_TERMS(y) * a
    end
    return sum(terms)
end
@kernel deep_terms(groups::Vector{Vector{Int}}) = begin
    terms = plate(groups) do y
        count_terms(y)
    end
    return sum(terms)
end
@kernel deep_score(events::Vector{Vector{Vector{Int}}}, a::Float64) = begin
    terms = plate(events, Ref(a)) do y, a
        deep_terms(y) * a
    end
    return sum(terms)
end

@kernel indexed_terms(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events) do event
        cells = plate(event) do y
            sin(a * counted_term(y))
        end
        sum(cells)
    end
    return sum(terms)
end

@kernel deep_indexed_terms(events::Vector{Vector{Vector{Int}}}, a::Float64) = begin
    terms = plate(events) do event
        indexed_terms(event, a)
    end
    return sum(terms)
end

@kernel indexed_positions(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events) do event
        cells = plate(1:length(event)) do i
            sin(a * counted_term(event[i]))
        end
        sum(cells)
    end
    return sum(terms)
end

@testset "indexed bound work inside live nested cells" begin
    for spec in (indexed_terms, indexed_positions, deep_indexed_terms)
        first_kernel = nothing
        for n in (2, 29, 0)
            # Distinct rows: repeated rows would run once per distinct row
            # (`duplicate_cells.jl`, `nested_duplicate_cells.jl`), a program
            # of its own, while these bindings share one.
            rows = [collect(i:(i + i % 7)) for i in 1:n]
            events = spec === deep_indexed_terms ? [rows, [Int[]]] : rows
            saved = deepcopy(events)
            bound_calls[] = 0
            kernel = prepare(spec; bound=(; events), type_stability=:error)
            @test bound_calls[] == sum(length, rows; init=0)
            logarithms = [log(Float64(y) + 1) for row in rows for y in row]
            for a in (0.3, -1.2)
                @test kernel(a) ≈ sum(l -> sin(a*l), logarithms; init=0.0)
                @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
                    Enzyme.Active, Enzyme.Active(a)))) ≈
                    sum(l -> l*cos(a*l), logarithms; init=0.0)
            end
            @test bound_calls[] == sum(length, rows; init=0)
            @test !occursin("counted_term", string(code_expr(kernel)))
            @test head_count(code_expr(kernel), :for) ==
                (spec === deep_indexed_terms ? 3 : 2)
            if first_kernel === nothing
                first_kernel = kernel
            else
                @test typeof(kernel.f) === typeof(first_kernel.f)
                @test head_count(code_expr(kernel), :(=)) ==
                    head_count(code_expr(first_kernel), :(=))
            end
            @test events == saved
        end
    end
end

@kernel composed_term(y::Int, a::Float64) = begin
    result::Float64 = a * counted_term(y)
    return result
end

@kernel composed_branch(y::Int, a::Float64) = begin
    result::Float64 = a > 0 ? composed_term(y, a) + a : a * y
    return result
end

@kernel nested_composed_branches(events::Vector{Vector{Int}}, a::Float64) = begin
    terms = plate(events) do event
        cells = plate(event) do y
            composed_branch(y, a)
        end
        sum(cells)
    end
    return sum(terms)
end

@testset "scalar kernel branch graphs survive nested composition" begin
    first_kernel = nothing
    for n in (2, 29, 0)
        # Distinct rows, as in the testset above.
        events = [collect(i:(i + i % 7)) for i in 1:n]
        flat = reduce(vcat, events; init=Int[])
        bound_calls[] = 0
        kernel = prepare(nested_composed_branches; bound=(;events),
            type_stability=:error)
        @test bound_calls[] == length(flat)
        op = prepare_ad(kernel, AutoEnzyme(;mode=Enzyme.Reverse), 0.3; active=:a)
        for a in (0.3, -1.2)
            slope = a > 0 ? sum(y -> log(Float64(y) + 1) + 1, flat; init=0.0) :
                sum(flat; init=0)
            value, gradient = ad_value_and_gradient(op, a)
            @test value ≈ a * slope
            @test gradient ≈ slope
        end
        @test bound_calls[] == length(flat)
        @test checked_arm_loops(code_expr(kernel)) == 2
        if first_kernel === nothing
            first_kernel = kernel
        else
            @test typeof(kernel.f) === typeof(first_kernel.f)
            @test head_count(code_expr(kernel), :(=)) ==
                head_count(code_expr(first_kernel), :(=))
        end
    end
end

@kernel indexed_guarded_terms(events::Vector{Vector{Float64}}, a::Float64) = begin
    terms = plate(events) do event
        cells = plate(event) do y
            a > 0 ? a * log(y) : a * y
        end
        sum(cells)
    end
    return sum(terms)
end

@kernel indexed_owned_results(events::Vector{Vector{Int}}, a::Float64) = begin
    rows = plate(events) do event
        plate(event) do y
            a > 0 ? fill(y, 2) : fill(y + 1, 2)
        end
    end
    return rows
end

@testset "indexed speculation retains guards and result ownership" begin
    for events in ([[2.0, 3.0], Float64[]], [[-1.0]], [[0.0]], [Float64[]])
        kernel = prepare(indexed_guarded_terms; bound=(; events), type_stability=:error)
        slope = sum(row -> sum(row; init=0.0), events; init=0.0)
        @test kernel(-0.7) ≈ -0.7slope
        @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
            Enzyme.Active, Enzyme.Active(-0.7)))) ≈ slope
    end
    throwing = prepare(indexed_guarded_terms; bound=(events=[[-1.0]],))
    @test_throws DomainError throwing(0.7)
    kernel = prepare(indexed_owned_results; bound=(events=[[1, 2], Int[]],),
        type_stability=:error)
    first_result = kernel(0.7)
    @test first_result == [[[1, 1], [2, 2]], Vector{Int}[]]
    first_result[1][1][1] = 100
    @test kernel(0.7) == [[[1, 1], [2, 2]], Vector{Int}[]]
    @test kernel(-0.7) == [[[2, 2], [3, 3]], Vector{Int}[]]
end

@testset "whole bound nested plate runs at preparation" begin
    events = [[2, 3, 1], [0, 6, 0]]
    saved = deepcopy(events)
    kernel = prepare(bound_nested_score; bound=(; events), type_stability=:error)
    slope = sum(y -> sum(c -> log(Float64(c) + 1), y), events)
    for a in (0.5, -1.3)
        @test kernel(a) ≈ a * slope
        @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
            Enzyme.Active, Enzyme.Active(a)))) ≈ slope
    end
    @test !occursin(".log(", string(code_expr(kernel)))
    @test loop_depth(code_expr(kernel)) == 1
    @test events == saved
end

@testset "bound nested regions retain iteration and rebind" begin
    original = plan(counted_score)
    graph_values = copy(original.graph.values)
    graph_recipes = copy(original.graph.recipes)
    first_kernel = nothing
    for n in (2, 29)
        # Distinct rows, as in the testsets above.
        events = [collect(i:(i + i % 7)) for i in 1:n]
        bound_calls[] = 0
        kernel = prepare(counted_score; bound=(; events), type_stability=:error)
        @test bound_calls[] == sum(length, events)
        slope = sum(y -> sum(c -> log(Float64(c) + 1), y), events)
        @test kernel(0.3) ≈ 0.3slope
        @test kernel(-1.2) ≈ -1.2slope
        @test bound_calls[] == sum(length, events)
        @test !occursin("counted_term", string(code_expr(kernel)))
        @test loop_depth(code_expr(kernel)) == 1
        if first_kernel === nothing
            first_kernel = kernel
        else
            @test typeof(kernel.f) === typeof(first_kernel.f)
            @test head_count(code_expr(kernel), :for) ==
                  head_count(code_expr(first_kernel), :for)
            @test head_count(code_expr(kernel), :(=)) ==
                  head_count(code_expr(first_kernel), :(=))
        end
    end
    @test original.graph.values == graph_values
    @test original.graph.recipes == graph_recipes
end

@testset "bound nested regions preserve empty cells and lazy guards" begin
    for events in ([Int[], [2, 0], Int[]], [Int[]], Vector{Vector{Int}}())
        kernel = prepare(bound_nested_score; bound=(; events), type_stability=:error)
        slope = sum(y -> sum(c -> log(Float64(c) + 1), y; init=0.0),
                    events; init=0.0)
        @test kernel(0.7) ≈ 0.7slope
        @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
            Enzyme.Active, Enzyme.Active(0.7)))) ≈ slope
    end
    safe = prepare(safe_score; bound=(events=[[-2, 3], Int[]],),
                   type_stability=:error)
    @test safe(0.7) ≈ 0.7log(4.0)
    @test !occursin(".log(", string(code_expr(safe)))
    @test only(only(Enzyme.autodiff(Enzyme.Reverse, safe,
        Enzyme.Active, Enzyme.Active(0.7)))) ≈ log(4.0)

    # A child inside a lazy arm must stay under its live guard.
    bad = prepare(guarded_score; bound=(events=[[-2]],))
    @test bad(-0.7) == 0.0
    @test_throws DomainError bad(0.7)
    good = prepare(guarded_score; bound=(events=[[3], Int[]],),
                   type_stability=:error)
    @test good(-0.7) == 0.0
    @test good(0.7) ≈ 0.7log(4.0)
end

@testset "bound nested scans, prepared calls and deeper plates" begin
    events = [[2, 3, 1], Int[], [0, 6]]
    for (spec, slope) in (
        (bound_scan_score, sum(y -> sum(cumsum(log.(Float64.(y) .+ 1))), events)),
        (bound_prepared_score, sum(y -> sum(log.(Float64.(y) .+ 1)), events)))
        kernel = prepare(spec; bound=(; events), type_stability=:error)
        @test kernel(0.5) ≈ 0.5slope
        @test !occursin(".log(", string(code_expr(kernel)))
        @test loop_depth(code_expr(kernel)) == 1
        @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
            Enzyme.Active, Enzyme.Active(0.5)))) ≈ slope
    end
    events = [[[2, 3], Int[]], [[0, 6], [1]], Vector{Vector{Int}}()]
    slope = sum(g -> sum(y -> sum(log.(Float64.(y) .+ 1)), g; init=0.0), events)
    kernel = prepare(deep_score; bound=(; events), type_stability=:error)
    @test kernel(0.5) ≈ 0.5slope
    @test !occursin(".log(", string(code_expr(kernel)))
    @test loop_depth(code_expr(kernel)) == 1
    @test only(only(Enzyme.autodiff(Enzyme.Reverse, kernel,
        Enzyme.Active, Enzyme.Active(0.5)))) ≈ slope
end
end
