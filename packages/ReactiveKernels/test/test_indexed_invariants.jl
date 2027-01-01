module IndexedInvariantTests
using ReactiveKernels, Test, Enzyme, DifferentiationInterface, MutatingFunctions
import LogExpFunctions
using LogExpFunctions: log1pexp

@kernel indexed_log_choices(events, p::Matrix{Float64}) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                value = p[j,k]
                event[j] ? log(value) : log1p(-value)
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end

@kernel indexed_logit_choices(events, p::Matrix{Float64}) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                value = p[j,k]
                -log1pexp(ifelse(event[j], -value, value))
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end

function reference(p, events, logit)
    total = 0.0
    for event in events
        event_total = 0.0
        for k in axes(p, 2)
            component_total = 0.0
            for j in eachindex(event)
                x = p[j,k]
                component_total += logit ? -log1pexp(ifelse(event[j], -x, x)) :
                    (event[j] ? log(x) : log1p(-x))
            end
            event_total += component_total
        end
        total += event_total
    end
    total
end
function reference_gradient(p, events, logit)
    gradient = zero(p)
    value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, reference, Active,
        Duplicated(p, gradient), Const(events), Const(logit))[2]
    value, gradient
end
nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 0
nodes(x::ReactiveKernels._PlateProgram) = nodes(x.ast)
function table_depths!(depths, x, depth=0)
    # Retained plate programs execute their bodies at the call's loop depth.
    x isa ReactiveKernels._PlateProgram && return table_depths!(depths, x.ast, depth)
    x isa Expr || return depths
    x.head in (:quote,:inert) && return depths
    if x.head === :call && first(x.args) == GlobalRef(ReactiveKernels,:_indexed_map)
        push!(depths,depth)
    end
    foreach(a -> table_depths!(depths,a,depth + (x.head in (:for,:while))),x.args)
    depths
end
backend = AutoEnzyme(; mode=Enzyme.Reverse)

@testset "indexed invariant scalar expressions" begin
    for (spec, logit) in ((indexed_log_choices, false), (indexed_logit_choices, true))
        p = [0.2 0.3; 0.6 0.7; 0.8 0.4]
        histories = [Bool[isodd(i >> j) for j in 0:2] for i in 1:37]
        bound = prepare(spec; bound=(; events=histories))
        @test table_depths!(Int[],code_expr(bound)) == [0,0]
        @test ReactiveKernels._indexed_data_safe((bound.constants,p))
        @test isempty(ReactiveKernels._level_code_findings(:all,bound,(typeof(p),)))
        for data in (histories, [Bool[true], Bool[false, true]],
                     [Bool[], Bool[]], Vector{Bool}[], [Bool[true, false, true]])
            saved = deepcopy((p, data))
            for reader in (prepare(spec), prepare(spec; bound=(; events=data)))
                args = length(inputs(reader)) == 1 ? (p,) : (data, p)
                ad = prepare_ad(reader, backend, args...; active=:p)
                actual, gradient = ad_value_and_gradient(ad, args...)
                expected, expected_gradient = reference_gradient(p, data, logit)
                @test actual ≈ expected
                @test gradient ≈ expected_gradient
            end
            @test (p, data) == saved
        end
        longer = prepare(spec; bound=(; events=repeat(histories, 4)))
        @test nodes(code_expr(bound)) == nodes(code_expr(longer))
        # Grow positions and components as well as the observation domain.
        # Bound event extents and live matrix sizes remain runtime iteration.
        wide_p = repeat(p,4,3)
        wide_events = [repeat(event,4) for event in repeat(histories,4)]
        wide_reader = prepare(spec; bound=(; events=wide_events))
        @test nodes(code_expr(bound)) == nodes(code_expr(wide_reader))
        @test table_depths!(Int[],code_expr(wide_reader)) == [0,0]
        wide_ad = prepare_ad(wide_reader,backend,wide_p;active=:p)
        wide_value, wide_gradient = ad_value_and_gradient(wide_ad,wide_p)
        wide_expected, wide_expected_gradient = reference_gradient(wide_p,wide_events,logit)
        @test wide_value ≈ wide_expected
        @test wide_gradient ≈ wide_expected_gradient
        for changed in (p .+ 0.05, p .* 0.9)
            @test bound(changed) ≈ reference(changed, histories, logit)
        end
    end

    # Inactive singular and invalid logarithms must retain ordinary lazy
    # execution and ordinary derivatives through the guarded fallback.
    for (p, data) in ((reshape([0.0, 1.0], 2, 1), [Bool[false,true] for _ in 1:5]),
                      (reshape([-0.2, 1.2], 2, 1), [Bool[false,true] for _ in 1:5]),
                      (reshape([-0.2], 1, 1), Vector{Bool}[]))
        reader = prepare(indexed_log_choices; bound=(; events=data))
        ad = prepare_ad(reader, backend, p; active=:p)
        actual, gradient = ad_value_and_gradient(ad, p)
        expected, expected_gradient = reference_gradient(p, data, false)
        @test actual ≈ expected
        @test gradient ≈ expected_gradient
    end
    reader = prepare(indexed_log_choices)
    @test_throws BoundsError reader([Bool[true,true] for _ in 1:5], fill(0.4,1,1))
    @test_throws DomainError reader([Bool[true] for _ in 1:5], fill(-0.4,1,1))
    @test_throws TypeError reader([[1] for _ in 1:5], fill(0.4,1,1))
    cyclic = Any[]
    append!(cyclic,(cyclic,cyclic))
    @test_throws TypeError reader(cyclic,fill(0.4,2,1))
end

@kernel indexed_subterms(events, p) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                x = p[j,k]
                event[j] > 0 ? event[j] * log(x) : event[j] + log1p(-x)
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end
function subterm_reference(p, events)
    total = 0.0
    for event in events
        event_total = 0.0
        for k in axes(p, 2)
            component_total = 0.0
            for j in eachindex(event)
                x = p[j,k]
                component_total += event[j] > 0 ? event[j] * log(x) : event[j] + log1p(-x)
            end
            event_total += component_total
        end
        total += event_total
    end
    total
end
struct ObservedReads <: AbstractMatrix{Float64}
    values::Matrix{Float64}
    count::Base.RefValue{Int}
end
Base.size(x::ObservedReads) = size(x.values)
Base.getindex(x::ObservedReads, i::Int, j::Int) = (x.count[] += 1; x.values[i,j])

@testset "invariant subterms in event-dependent arithmetic" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    p = [0.2 0.3; 0.6 0.7; 0.8 0.4]
    data = [[1.2, -0.1, 0.0], [0.0, 2.0], Float64[], [-1.0, 3.0, 2.0]]
    k = prepare(indexed_subterms)
    @test !isempty(table_depths!(Int[], code_expr(k)))
    for events in (data, Vector{Float64}[], [Float64[], Float64[]])
        for reader in (k, prepare(indexed_subterms; bound=(; events)))
            args = length(inputs(reader)) == 1 ? (p,) : (events, p)
            ad = prepare_ad(reader, backend, args...; active=:p)
            actual, derivative = ad_value_and_gradient(ad, args...)
            expected_derivative = zero(p)
            expected = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Const(subterm_reference), Active,
                Duplicated(p, expected_derivative), Const(events))[2]
            @test actual ≈ expected
            @test derivative ≈ expected_derivative
        end
    end
    custom = ObservedReads(p, Ref(0))
    @test k(data, custom) ≈ subterm_reference(p, data)
    @test custom.count[] == size(p, 2) * sum(length, data)
    @test k(Vector{Float64}[], custom) == 0.0
    @test custom.count[] == size(p, 2) * sum(length, data)
    p32, data32 = Float32.(p), [Float32.(row) for row in data]
    ad32 = prepare_ad(k,backend,data32,p32;active=:p)
    actual32, gradient32 = ad_value_and_gradient(ad32,data32,p32)
    expected_gradient32 = zero(p32)
    expected32 = Enzyme.autodiff(Enzyme.ReverseWithPrimal,Const(subterm_reference),Active,
        Duplicated(p32,expected_gradient32),Const(data32))[2]
    @test actual32 ≈ expected32 rtol=5e-6
    @test gradient32 ≈ expected_gradient32 rtol=5e-6
end

# A source value that is also consumed directly must retain its load.
@kernel indexed_shared_values(events, p::Matrix{Float64}) = begin
    rows = plate(events) do event
        cells = plate(eachindex(event)) do j
            x = p[j,1]
            event[j] ? x + log(x) : x + log1p(-x)
        end
        sum(cells)
    end
    total = sum(rows)
    return total
end

struct MutatingEvent <: AbstractVector{Bool}
    values::Vector{Bool}
    victim::Matrix{Float64}
    reads::Base.RefValue{Int}
end
Base.size(event::MutatingEvent) = size(event.values)
function Base.getindex(event::MutatingEvent, i::Int)
    event.reads[] += 1
    event.victim[1,1] += 0.01
    event.values[i]
end

@testset "reuse retains direct consumers and observable effects" begin
    events = [Bool[true,false], Bool[false,true], Bool[true,true]]
    p = reshape([0.3,0.7],2,1)
    reader = prepare(indexed_shared_values)
    @test reader(events,p) ≈ sum(sum(p[j,1] + (e[j] ? log(p[j,1]) :
        log1p(-p[j,1])) for j in eachindex(e)) for e in events)
    # Enough reads to build both tables if the guard were to allow these events.
    events = repeat(events, 7)
    actual_p, expected_p = copy(p), copy(p)
    actual_reads, expected_reads = Ref(0), Ref(0)
    custom = [MutatingEvent(e,actual_p,actual_reads) for e in events]
    reference_events = [MutatingEvent(e,expected_p,expected_reads) for e in events]
    effectful = prepare(indexed_log_choices)
    @test effectful(custom,actual_p) ≈ reference(expected_p,reference_events,false)
    @test actual_p == expected_p
    @test actual_reads[] == expected_reads[] == sum(length,events)
    @test effectful(MutatingEvent[],actual_p) == 0.0
    @test actual_reads[] == sum(length,events)
end

@testset "tuple-held observations keep storage proofs bounded" begin
    p = [0.2 0.3; 0.6 0.7; 0.8 0.4]
    short = Tuple(Bool[isodd(i >> j) for j in 0:2] for i in 1:13)
    long = (short...,short...,short...,short...)
    readers = map((short,long)) do events
        reader = prepare(indexed_log_choices;bound=(; events))
        @test table_depths!(Int[],code_expr(reader)) == [0,0]
        for bound in (false,true)
            kernel = bound ? reader : prepare(indexed_log_choices)
            args = bound ? (p,) : (events,p)
            ad = prepare_ad(kernel,backend,args...;active=:p)
            actual, gradient = ad_value_and_gradient(ad,args...)
            expected, expected_gradient = reference_gradient(p,events,false)
            @test actual ≈ expected
            @test gradient ≈ expected_gradient
        end
        reader
    end
    @test nodes(code_expr(readers[1])) == nodes(code_expr(readers[2]))
    # Inspect the reachable generated helper too: a bounded caller alone
    # would miss one emitted storage check per tuple-held observation.
    proof_sizes = map((short,long)) do events
        data = (readers[1].constants,(; events),[events],p)
        @test ReactiveKernels._indexed_data_safe(data)
        lowered = only(code_lowered(ReactiveKernels._indexed_data_safe,(typeof(data),)))
        length(lowered.code) + sum(nodes,lowered.code;init=0)
    end
    @test proof_sizes[1] == proof_sizes[2]
    custom = ObservedReads(p,Ref(0))
    @test !ReactiveKernels._indexed_data_safe((; events=short,custom))
    @test custom.count[] == 0
    @test !ReactiveKernels._indexed_data_safe(Any[short])
    @test !ReactiveKernels._indexed_passive_type(Tuple)
    # Reused native output buffers have an ordinary-array-or-nothing field.
    # The proof must cover every possible value without reading that field.
    lane = Ref{Union{Nothing,Matrix{Float64}}}(nothing)
    @test ReactiveKernels._indexed_data_safe(lane)
    lane[] = p
    @test ReactiveKernels._indexed_data_safe(lane)
    @test !ReactiveKernels._indexed_data_safe(Ref{Union{Nothing,ObservedReads}}(nothing))
end

@kernel indexed_changing_columns(columns, p::Matrix{Float64}) = begin
    rows = plate(columns) do k
        cells = plate(axes(p,1)) do j
            x = p[j,k]
            log(x)
        end
        sum(cells)
    end
    total = sum(rows)
    return total
end

@testset "enclosing coordinates do not imply indexed reuse" begin
    reader = prepare(indexed_changing_columns)
    p = [0.2 0.3; 0.6 0.7; 0.8 0.4]
    @test isempty(table_depths!(Int[], code_expr(reader)))
    @test reader([1,2],p) ≈ sum(log,p)
    @test reader(Int[],p) == 0.0
end

@kernel indexed_state(events::Vector{Vector{Bool}}, p::Matrix{Float64}) = begin
    total::Float64 = indexed_log_choices(events,p)
    return total
end

@testset "compiled reactive inputs invalidate invariant work" begin
    events = [Bool[true,false],Bool[false,true],Bool[true,true]]
    p = reshape([0.3,0.7],2,1)
    program = prepare_reactive(indexed_state)
    state = program(events,copy(p))
    source = statevalue(program,indexed_state.p)
    wanted = statevalue(program,indexed_state.total)
    @test get!(state,wanted) ≈ reference(p,events,false)
    mutate!(state,source) do values
        values[1,1] = 0.5
    end
    changed = reshape([0.5,0.7],2,1)
    @test get!(state,wanted) ≈ reference(changed,events,false)
    set!(state,statevalue(program,indexed_state.events),[Bool[],Bool[]])
    @test get!(state,wanted) == 0.0
    @test p == reshape([0.3,0.7],2,1)
end

@kernel indexed_rk_softplus_choices(events, p) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                value = p[j,k]
                -rk_log1pexp(ifelse(event[j], -value, value))
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end

@kernel indexed_qualified_softplus_choices(events, p) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                value = p[j,k]
                -LogExpFunctions.log1pexp(ifelse(event[j], -value, value))
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end

@kernel indexed_exp_choices(events, p) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                value = p[j,k]
                event[j] ? exp(value) : exp(-value)
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end

@testset "rk_log1pexp, qualified log1pexp, exp, and passive view/range containers reuse tables" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    events = [Bool[true, false, true], Bool[false, true, true], Bool[true, true, false]]
    full_p = [-0.4 0.3 0.9; 0.2 -0.7 0.5; 0.8 0.1 -0.2]
    p = copy(full_p[:, 1:2])
    p_view = view(full_p, :, 1:2)
    exp_ref(mat) = sum(sum(sum(ev[j] ? exp(mat[j, k]) : exp(-mat[j, k]) for j in eachindex(ev))
                           for k in axes(mat, 2)) for ev in events)

    for spec in (indexed_rk_softplus_choices, indexed_qualified_softplus_choices)
        k = prepare(spec)
        @test table_depths!(Int[], code_expr(k)) == [0, 0]
        expected, expected_grad = reference_gradient(p, events, true)
        ad = prepare_ad(k, backend, events, p; active=:p)
        actual, grad = ad_value_and_gradient(ad, events, p)
        @test actual ≈ expected
        @test grad ≈ expected_grad
        @test k(events, p_view) ≈ expected
    end

    k_exp = prepare(indexed_exp_choices)
    @test table_depths!(Int[], code_expr(k_exp)) == [0, 0]
    @test k_exp(events, p) ≈ exp_ref(p)
    @test k_exp(events, p_view) ≈ exp_ref(p)
    ad_exp = prepare_ad(k_exp, backend, events, p; active=:p)
    # The analytic gradient: Enzyme dogfood cannot yet differentiate `exp_ref`
    # itself (snag `dogfood-runtime-d7aa5f73`, reproducer
    # benchmark/enzyme_generator_closure_activity.jl).
    grad_ref = sum(ev -> [ev[j] ? exp(p[j, k]) : -exp(-p[j, k]) for j in axes(p, 1), k in axes(p, 2)],
                   events)
    @test ad_gradient(ad_exp, events, p) ≈ grad_ref

    # Float32 rk_log1pexp preserves its Float64 element result via safe fallback.
    p32 = Float32.(p)
    k32 = prepare(indexed_rk_softplus_choices)
    @test k32(events, p32) isa Float64
    @test k32(events, p32) ≈ reference(Float64.(p32), events, true)

    @test ReactiveKernels._indexed_data_safe((:tag, "label", 1:2:9, range(0.0, 1.0; length=4), p_view))
end

@kernel one_column_choices(events::Vector{Vector{Bool}}, p::Matrix{Float64}) = begin
    event_terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[j, 2]
            event[j] ? log(value) : log1p(-value)
        end
        sum(cells)
    end
    total = sum(event_terms)
end
@kernel indexed_reversed_choices(events, p::Matrix{Float64}) = begin
    event_terms = plate(events) do event
        components = plate(axes(p, 2)) do k
            cells = plate(eachindex(event)) do j
                value = p[j,k]
                event[j] ? log1p(-value) : log(value)
            end
            sum(cells)
        end
        sum(components)
    end
    total = sum(event_terms)
    return total
end

# A prepared call may keep the loop in a separate plate program.
visit_table_exprs(f, x) = nothing
visit_table_exprs(f, x::ReactiveKernels._PlateProgram) = visit_table_exprs(f, x.ast)
function visit_table_exprs(f, x::Expr)
    x.head in (:quote, :inert) && return
    f(x)
    foreach(a -> visit_table_exprs(f, a), x.args)
end

function indexed_table_uses(ast)
    tables = Set{Symbol}()
    reads = Symbol[]
    visit_table_exprs(ast) do x
        if Meta.isexpr(x, :(=), 2) && Meta.isexpr(x.args[2], :call) &&
                first(x.args[2].args) == GlobalRef(ReactiveKernels, :_indexed_map)
            push!(tables, x.args[1])
        elseif x.head === :ref && first(x.args) in tables
            push!(reads, first(x.args))
        end
    end
    tables, reads
end

@testset "both arms read their tables" begin
    for (kernel, yes) in ((indexed_log_choices, true), (indexed_reversed_choices, false))
        reader = prepare(kernel)
        # A table can be filled and never read. Check the reads themselves.
        tables, reads = indexed_table_uses(reader.ast)
        @test length(tables) == 2
        @test !isempty(reads)
        @test Set(reads) == tables

        p = reshape([0.25, 0.75, 0.5], 3, 1)
        invalid = reshape([-0.25, 1.25, 0.5], 3, 1)
        @test reader(fill(Bool[], 20), invalid) == 0.0
        for n in (59, 60)
            rows = [fill(Bool[yes, !yes, yes], 19); fill(Bool[yes], n - 57)]
            @test reader(rows, p) ≈ 19 * (2log(0.25) + log(0.5)) + (n - 57) * log(0.25)
            inactive = [fill(Bool[!yes, yes], n ÷ 2); [fill(!yes, n % 2)]]
            @test reader(inactive, invalid) ≈ n * log(1.25)
            long = Bool[!yes, yes, yes, yes]
            bad = fill(Bool[yes], n - 4)
            @test_throws BoundsError reader([[long]; bad], invalid)
            @test_throws DomainError reader([bad; [long]], invalid)
        end
    end
end

@testset "an arm read needs the same assignment and guard with no earlier effect" begin
    for which in (:same, :copy, :guard, :effect), i in (2, 3)
        child = :(v = let a = x; log1p(-a) end)
        arm = Expr(:block, LineNumberNode(1), child, :v)
        which === :effect && insert!(arm.args, 2, :(touch!()))
        rhs = Expr(:if, :condition, :x, :x)
        rhs.args[i] = arm
        parent = Expr(:(=), :value, rhs)
        fast = Expr(:if, rhs.args...)
        fast.args[5-i] = :from_table
        entry = :(table[j])
        guard(x) = Expr(:call, GlobalRef(Core, :isa), x, :(Union{Float32,Float64}))
        replacement(s, x, value) = Expr(:(=), s.args[1], Expr(:if, guard(x), value, s.args[2]))
        key = which === :copy ? deepcopy(child) : child
        transformed = IdDict(parent => fast, key => entry)
        replacements = IdDict(parent => replacement(parent, :x, fast),
                              key => replacement(key, which === :guard ? :y : :x, entry))
        original = deepcopy(rhs)
        ReactiveKernels._indexed_arm_reads!(transformed, replacements)
        branch = replacements[parent].args[2]
        @test branch.args[3] === rhs && isequal(rhs, original)
        @test branch.args[2] === transformed[parent]
        if which === :same
            @test branch.args[2].args[i].args[2].args[2] === entry
        else
            @test branch.args[2].args[i] === arm
        end
    end
end

# The number of table entries that a call fills, counted on the program itself:
# each table is made by a call of `_indexed_map` with the part it covers.
const FILLS = Int[]
count_map(formula, array) = (push!(FILLS, length(array)); ReactiveKernels._indexed_map(formula, array))
function table_fills(k, args...)
    replaced(x) = x == GlobalRef(ReactiveKernels, :_indexed_map) ? count_map :
        x isa Expr ? Expr(x.head, map(replaced, x.args)...) :
        x isa ReactiveKernels._PlateProgram ?
            ReactiveKernels._PlateProgram(replaced(x.ast), x.axes, x.always_inline) : x
    f = ReactiveKernels._compile(replaced(k.ast), ReactiveKernels,
        GlobalRef(ReactiveKernels, Symbol("@_native_context")))
    empty!(FILLS)
    value = f(k.constants, k.callables, args...)
    value, copy(FILLS)
end
function filled_entries(k, args...)
    value, fills = table_fills(k, args...)
    value, sum(fills)
end

# Declaring the total rules out an array result, so only the row order is needed.
@kernel typed_column_choices(events::Vector{Vector{Bool}}, p::Matrix{Float64}) = begin
    event_terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[j, 2]
            event[j] ? log(value) : log1p(-value)
        end
        sum(cells)
    end
    total::Float64 = sum(event_terms)
end

@testset "a table covers the column that is read, and is made from a number of possible reads on" begin
    events_of(m, n = 3) = [Bool[isodd((i + j) ÷ 2) for j in 1:n] for i in 1:m]
    plain(events, p) = sum((e[j] ? log(p[j, 2]) : log1p(-p[j, 2]) for e in events for j in eachindex(e)); init = 0.0)
    slopes(events, p) = (d = zero(p); for e in events, j in eachindex(e); d[j, 2] += e[j] ? 1 / p[j, 2] : -1 / (1 - p[j, 2]); end; d)
    wide = [0.1 + 0.8 * abs(sin(j + 5k)) for j in 1:3, k in 1:50]
    k = prepare(one_column_choices)
    @test table_depths!(Int[], code_expr(k)) == [0, 0]
    # Two tables of three entries, or none: 10 reads of an entry for each table.
    for (m, entries) in ((0, 0), (1, 0), (2, 0), (19, 0), (20, 6), (400, 6))
        value, filled = filled_entries(k, events_of(m), wide)
        @test value ≈ plain(events_of(m), wide)
        @test filled == entries
    end
    # Reads are counted event by event, whatever each event's length is.
    ragged = [Bool[], Bool[true], Bool[true, false, true], Bool[false, false]]
    @test filled_entries(k, ragged, wide) == (k(ragged, wide), 0)
    @test filled_entries(k, repeat(ragged, 10), wide)[2] == 6
    # Every column is read here, so a table covers them all.
    all_columns = prepare(indexed_log_choices)
    @test filled_entries(all_columns, events_of(37), wide)[2] == 2length(wide)
    @test filled_entries(all_columns, events_of(5), wide)[2] == 0

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    @testset "only distinct bound rows count towards the two tables" begin
        p = [0.1 + 0.8 * abs(sin(j + 5c)) for j in 1:5, c in 1:2]
        for spec in (one_column_choices, typed_column_choices), n in (19, 20, 25)
            # Three copies of each row. At 20 distinct rows the two logarithms
            # reach their joint threshold of 100 reads of the second column.
            events = [Bool[isodd(mod(i, n) >> j) for j in 0:4] for i in 0:3n-1]
            bound = prepare(spec; bound = (; events))
            @test any(x -> x isa ReactiveKernels._CellRowOrder, bound.constants)
            @test any(x -> x isa ReactiveKernels._BoundStorage, bound.constants) ==
                (spec === one_column_choices)
            custom = ObservedReads(p, Ref(0))
            @test !ReactiveKernels._indexed_data_safe((bound.constants, custom))
            @test !ReactiveKernels._indexed_data_safe(((bound.constants..., custom), p))
            value = bound(p)
            @test value ≈ plain(events, p)
            @test table_fills(bound, p) == (value, n < 20 ? Int[] : [5, 5])
            if n == 20
                ad = prepare_ad(bound, backend, p; active = :p)
                @test ad_gradient(ad, p) ≈ slopes(events, p)
            end
        end
    end

    for reader in (k, prepare_nonallocating(one_column_choices)), m in (0, 1, 2, 40)
        events = events_of(m)
        for p in (wide, wide[:, 1:2])
            @test reader(events, p) ≈ plain(events, p)
        end
        gradient = zero(wide)
        Enzyme.autodiff(Reverse, Const(reader), Active, Const(events), Duplicated(wide, gradient))
        @test gradient ≈ slopes(events, wide)
    end
    for reader in (k, prepare_nonallocating(one_column_choices)), m in (2, 40)
        # An entry that no cell reads is not looked at.
        elsewhere = copy(wide); elsewhere[1, 3] = -1.0
        @test reader(events_of(m), elsewhere) ≈ plain(events_of(m), wide)
        # One that is read raises as in Julia, and only in the arm that is taken.
        invalid = copy(wide); invalid[1, 2] = -1.0
        @test_throws DomainError reader(fill(Bool[true], m), invalid)
        @test reader(fill(Bool[false], m), invalid) ≈ m * log(2)
        # The column that is read does not exist: an error if a cell reads it.
        @test reader(fill(Bool[], m), wide[:, 1:1]) == 0
        @test_throws BoundsError reader(events_of(m), wide[:, 1:1])
        @test_throws BoundsError reader(events_of(m, 4), wide)
    end
    # One program keeps its tables' storage from call to call: its size changes.
    kept = prepare_nonallocating(one_column_choices)
    for (m, n) in ((40, 3), (60, 2), (25, 3), (2, 3), (80, 1))
        @test kept(events_of(m, n), wide[1:n, :]) ≈ plain(events_of(m, n), wide)
    end
end

# A `CartesianIndex` names several axes or none, so the 2 is not the second axis's.
@kernel cartesian_reads(events::Vector{Vector{Bool}}, p::Array{Float64,3}, ij::Vector{CartesianIndex{2}},
                        ks::Vector{CartesianIndex{0}}) = begin
    event_terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[ij[j], 2, ks[j]]
            event[j] ? log(value) : 0.0
        end
        sum(cells)
    end
    total = sum(event_terms)
end
@kernel cartesian_reads_kept(events::Vector{Vector{Bool}}, p::Matrix{Float64}, ij::Vector{CartesianIndex{2}}) = begin
    event_terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[ij[j], 1]
            event[j] ? log(value) + value : 0.0
        end
        sum(cells)
    end
    total = sum(event_terms)
end
# The inner plate combines three arguments. In the second kernel it is in an arm,
# which is a program of its own: a row that is not used is not looked at.
@kernel weighted_column(events::Vector{Vector{Bool}}, weights::Vector{Vector{Float64}}, p::Matrix{Float64}) = begin
    event_terms = plate(events, weights) do event, weight
        cells = plate(event, weight, eachindex(event)) do e, w, j
            value = p[j, 2]
            e ? w * log(value) : 0.0
        end
        sum(cells)
    end
    total = sum(event_terms)
end
@kernel used_rows(use::Vector{Bool}, events::Vector{Vector{Bool}}, weights::Vector{Vector{Float64}}, p::Matrix{Float64}) = begin
    event_terms = plate(use, events, weights) do u, event, weight
        u ? sum(plate(event, weight, eachindex(event)) do e, w, j
            value = p[j, 2]
            e ? w * log(value) : 0.0
        end) : 0.0
    end
    total = sum(event_terms)
end

@testset "a table of a part is read only where every index names one axis" begin
    p = reshape(collect(1.0:8.0), 2, 2, 2)
    events, ij, ks = fill(Bool[true], 100), [CartesianIndex(2, 1)], [CartesianIndex()]
    k = prepare(cartesian_reads)
    for reader in (k, prepare_nonallocating(cartesian_reads))
        @test reader(events, p, ij, ks) ≈ 100log(6.0)
    end
    @test filled_entries(k, events, p, ij, ks)[2] == 4
    q = [1.0 3.0; 2.0 4.0]
    kept = prepare(cartesian_reads_kept)
    for reader in (kept, prepare_nonallocating(cartesian_reads_kept)), i in CartesianIndices(q)
        @test reader(events, q, [i]) ≈ 100(log(q[i]) + q[i])
    end
    @test filled_entries(kept, events, q, [CartesianIndex(1, 2)])[2] == 2
end

@testset "the count of a table's reads leaves a cell's errors to the cell" begin
    p = [0.1 0.4; 0.2 0.5; 0.3 0.6]
    event, weight = Bool[true, false, true], [1.0, 2.0, 3.0]
    one = log(0.4) + 3log(0.6)
    k = prepare(weighted_column)
    @test filled_entries(k, fill(event, 5), fill(weight, 5), p) == (k(fill(event, 5), fill(weight, 5), p), 0)
    @test filled_entries(k, fill(event, 40), fill(weight, 40), p)[2] == 3
    for reader in (k, prepare_nonallocating(weighted_column))
        @test reader(fill(event, 40), fill(weight, 40), p) ≈ 40one
        @test_throws DimensionMismatch reader(fill(event, 2), [weight, [1.0, 2.0]], p)
    end
    for reader in (prepare(used_rows), prepare_nonallocating(used_rows)), m in (2, 40)
        weights = [[weight]; fill([1.0, 2.0], m - 1)]
        @test reader([true; falses(m - 1)], fill(event, m), weights, p) ≈ one
        @test_throws DimensionMismatch reader(fill(true, m), fill(event, m), weights, p)
    end
end

# A retained plate can receive the count and the table buffers as arguments.
# Resolve those arguments on a copy for inspection. A program may stay where a
# plate only asks for the types of its cells (`_plate_moves_no_whole`), which
# never runs it, but none may still be called.
calls_program(x) = x isa Expr && x.head !== :quote &&
    (x.head === :call && first(x.args) isa ReactiveKernels._PlateProgram || any(calls_program, x.args))
function table_body(k)
    body = ReactiveKernels._inline_plate_programs(k.ast;
        expand = (node, call, declared) -> ReactiveKernels._inline_plate_program(call, declared))
    @test !calls_program(body)
    body
end

function bound_counts(k)
    counts = Any[]
    comparisons = 0
    ReactiveKernels._index_run_visit(table_body(k)) do x
        ReactiveKernels._index_run_call(x, GlobalRef(Base, :>=), 2) || return
        comparisons += 1
        slot = ReactiveKernels._constant_slot(x.args[2])
        slot === nothing || push!(counts, k.constants[slot])
    end
    @test comparisons > 0
    counts
end
counts_rows(k) = occursin("indexed_reads#", sprint(show, code_expr(k; cells=true)))

# On a new non-allocating reader each table slot starts empty. After one
# call only the tables that were filled have a buffer.
function table_buffer_sizes(k)
    definitions = ReactiveKernels._nonalloc_table_definitions(table_body(k))
    sizes = Int[]
    for expr in values(definitions)
        ReactiveKernels._index_run_call(expr, GlobalRef(ReactiveKernels, :_indexed_map), 3) ||
            continue
        slot = ReactiveKernels._cache_slot(definitions[expr.args[4]])
        buffer = k.caches[slot][]
        push!(sizes, buffer === nothing ? 0 : length(buffer))
    end
    sizes
end

@kernel cheap_column(events::Vector{Vector{Bool}}, p::Matrix{Float64}) = begin
    terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[j, 2]
            event[j] ? value : -value
        end
        sum(cells)
    end
    total = sum(terms)
end

# Preparation caches `log(size + m)`, and the plate then drops its operand `n`.
# The count stays, although no recipe reads it. The program still reads `n`.
@kernel column_beside_sizes(events::Vector{Vector{Bool}}, sizes::Vector{Float64}, n::Int,
                            p::Matrix{Float64}) = begin
    terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[j, 2]
            event[j] ? log(value) : log1p(-value)
        end
        sum(cells)
    end
    shifted = plate(sizes, Ref(n), Ref(p)) do size, m, q
        weight = log(size + m)
        weight * q[1, 1]
    end
    total = sum(terms) + sum(shifted) + n * p[1, 1]
end
@kernel column_of_any_rows(events, p::Matrix{Float64}) = begin
    terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[j, 2]
            event[j] ? log(value) : log1p(-value)
        end
        sum(cells)
    end
    total = sum(terms)
end

@testset "A later binding computes only the count of its rows" begin
    p = [0.1 + 0.8 * abs(sin(j + 5k)) for j in 1:5, k in 1:2]
    rows(n) = push!([Bool[isodd(i >> j) for j in 0:4] for i in 1:19],
                    Bool[false, false], Bool[j == 1 for j in 1:n])
    cache = PreparationCache()
    bind(events) = prepare!(cache, column_of_any_rows; bound=(; events))
    original = bind(rows(2))
    # Other row types keep the live counter, in a program of their own.
    ranges = bind([view(row, :) for row in rows(3)])
    @test counts_rows(ranges) && isempty(bound_counts(ranges))
    @test length(ReactiveKernels._bound_constants(ranges.plan)) == 1
    @test ranges.f !== original.f
    @test ranges(p) ≈ reference(p[:, 2:2], rows(3), false)
    k = bind(rows(3))
    @test k.f === original.f
    @test only(bound_counts(k)) === 100
    # The inner-plate pass leaves a plan with distinct rows alone. The last
    # part of a template's key is its signature, empty for such a plan.
    entry = only(values(cache.bound))
    @test length(entry.templates) == 2
    @test all(key -> last(key.key) === (), keys(entry.templates))

    # A bound integer equal to the count must not cost the template. The
    # programs would still be shared, so the template itself is checked.
    sizes = [1.0, 2.0, 3.0]
    for first_n in (99, 7)
        cache = PreparationCache()
        beside(events, n) = prepare!(cache, column_beside_sizes; bound=(; events, sizes, n))
        original = beside(rows(2), first_n)
        @test only(values(only(values(cache.bound)).templates)) isa ReactiveKernels._BoundTemplate
        kept = prepare_nonallocating(original, p)
        for (n, m) in ((2, 99), (3, 99), (3, 100), (2, 7))
            k = beside(rows(n), m)
            reused = prepare_nonallocating(k, p)
            @test k.f === original.f
            @test reused.f === kept.f
            @test only(bound_counts(k)) === only(bound_counts(reused)) === 97 + n
            expected = reference(p[:, 2:2], rows(n), false) +
                p[1, 1] * (sum(log.(sizes .+ m)) + m)
            @test k(p) ≈ reused(p) ≈ expected
        end
    end

    # A vectorized product is kept only if its table holds every constant of
    # the plan, the count included.
    batch = cat(p, 0.9 .* p; dims=3)
    for (spec, extra) in ((one_column_choices, (;)), (column_beside_sizes, (; sizes, n=99))),
        reuse in (false, true)

        cache = PreparationCache()
        for n in (2, 3)
            k = prepare!(cache, spec; bound=(; events=rows(n), extra...))
            @test vectorize(k; batched=:p, reuse)(batch) ≈ [k(p), k(0.9 .* p)]
            @test length(k.rebinding.products) == 1
        end
    end
end

# The stored count reads the rows ahead of the plate, so the binding's own
# program runs a check of the rows (`_partial_boundary`).
checked_row_number(events, m) = (length(events) == m ||
    throw(DimensionMismatch("$(length(events)) rows, not $m")); nothing)
@kernel checked_choices(events::Vector{Vector{Bool}}, m::Int, p::Matrix{Float64}) = begin
    terms = plate(events) do event
        cells = plate(eachindex(event)) do j
            value = p[j, 2]
            event[j] ? log(value) : log1p(-value)
        end
        sum(cells)
    end
    total = sum(terms)
end
ReactiveKernels.input_check!(checked_choices, :events, checked_row_number, :events, :m)

@testset "A check of the bound rows runs beside their stored count" begin
    p = [0.1 + 0.8 * abs(sin(j + 5k)) for j in 1:5, k in 1:2]
    rows(n) = push!([Bool[isodd(i >> j) for j in 0:4] for i in 1:19],
                    Bool[false, false], Bool[j == 1 for j in 1:n])
    cache = PreparationCache()
    bind(events; number...) = prepare!(cache, checked_choices; bound=(; events, number...))
    # The first binding, before the cache holds a program, and later ones.
    @test_throws DimensionMismatch bind(rows(2); m=20)
    for n in (2, 3)
        k = bind(rows(n); m=21)
        @test only(bound_counts(k)) === 97 + n
        @test k(p) ≈ reference(p[:, 2:2], rows(n), false)
        @test_throws DimensionMismatch bind(rows(n); m=20)
        @test_throws DimensionMismatch bind(rows(n)[1:20]; m=21)
    end
    # Without the number the binding cannot check its rows, so each call does.
    for n in (2, 3)
        k = bind(rows(n))
        for reader in (k, prepare_nonallocating(k, 21, p))
            @test only(bound_counts(reader)) === 97 + n
            @test reader(21, p) ≈ reference(p[:, 2:2], rows(n), false)
            @test_throws DimensionMismatch reader(20, p)
        end
    end
end

@testset "A fixed column counts the bound rows once per binding" begin
    p = [0.1 + 0.8 * abs(sin(j + 5k)) for j in 1:5, k in 1:2]
    cache = PreparationCache()
    bind(events) = prepare!(cache, one_column_choices; bound=(; events))
    # Keep both the types and the number of distinct rows fixed. Only the
    # length of the last row moves us across the cutoff of 20 * 5 reads.
    full(m) = [Bool[isodd(i >> j) for j in 0:4] for i in 1:m]
    rows(n) = push!(full(19), Bool[false, false], Bool[j == 1 for j in 1:n])
    a, b = rows(2), rows(3)
    original = bind(a)
    kept = prepare_nonallocating(original, p)
    for (events, total) in ((a, 99), (b, 100), (a, 99), (rows(4), 101))
        k = bind(events)
        reused = prepare_nonallocating(k, p)
        @test k.f === original.f
        @test reused.f === kept.f
        expected, slope = reference_gradient(p[:, 2:2], events, false)
        for reader in (k, reused)
            @test only(bound_counts(reader)) === total
            @test !counts_rows(reader)
            @test ReactiveKernels._indexed_data_safe((reader.constants, p))
            @test table_depths!(Int[], reader.ast) == [0, 0]
            @test reader(p) ≈ expected
        end
        @test filled_entries(k, p)[2] == (total >= 100 ? 10 : 0)
        @test filled_entries(k, vcat(p, p[1:1, :]))[2] == 0
        ad = prepare_ad(k, backend, p; active=:p)
        actual, gradient = ad_value_and_gradient(ad, p)
        @test actual ≈ expected
        @test gradient ≈ hcat(zero(slope), slope)
        @test only(bound_counts(original)) === only(bound_counts(kept)) === 99
        @test original(p) ≈ reference(p[:, 2:2], a, false)
        @test kept(p) ≈ original(p)
    end
    @test nodes(original.ast) == nodes(bind(full(25)).ast)
    # Multiplicity affects the value and slope. Only the representatives
    # contribute to the table decision, including exactly at the cutoff.
    for n in (19, 20, 25)
        events = [Bool[isodd(mod(i, n) >> j) for j in 0:4] for i in 0:3n-1]
        grouped = bind(events)
        reused = prepare_nonallocating(grouped, p)
        value, slope = reference_gradient(p[:, 2:2], events, false)
        for reader in (grouped, reused)
            @test only(bound_counts(reader)) === 5n
            @test !counts_rows(reader)
            @test ReactiveKernels._indexed_data_safe((reader.constants, p))
            @test reader(p) ≈ value
        end
        @test filled_entries(grouped, p)[2] == (n < 20 ? 0 : 10)
        @test table_buffer_sizes(reused) == (n < 20 ? [0, 0] : [5, 5])
        for reader in (grouped, reused)
            ad = prepare_ad(reader, backend, p; active=:p)
            @test ad_gradient(ad, p) ≈ hcat(zero(slope), slope)
        end
    end
    @test_throws BoundsError bind(b)(p[:, 1:1])
    bad = copy(p)
    bad[1, 2] = -1.0
    @test_throws DomainError bind(b)(bad)
    for data in (Vector{Bool}[], [Bool[]])
        @test filled_entries(bind(data), p[:, 1:1]) == (0.0, 0)
    end
    @test ReactiveKernels._indexed_row_total(Vector{Vector{Bool}}(undef, 2)) === nothing
    # A zero-size element lets the total overflow with no large allocation.
    huge = Vector{Nothing}(undef, typemax(Int) ÷ 2 + 1)
    @test ReactiveKernels._indexed_row_total([huge, huge]) === nothing

    # A live column extent or an unbound outer domain keeps the original
    # counter and adds no bound value. The same holds for a live weight row.
    both = prepare(indexed_log_choices; bound=(; events=b))
    weighted = prepare(weighted_column; bound=(; events=b))
    for reader in (prepare(one_column_choices), both, prepare_nonallocating(both, p), weighted)
        @test counts_rows(reader)
        @test isempty(bound_counts(reader))
        @test !any(r -> r.source isa ReactiveKernels._IndexedRowTotal, reader.plan.recipes)
    end
    @test filled_entries(both, p)[2] == 2length(p)
    cheap = prepare(cheap_column; bound=(; events=b))
    @test !any(r -> r.source isa ReactiveKernels._IndexedRowTotal, cheap.plan.recipes)
    @test isempty(table_depths!(Int[], cheap.ast))
    weights = [ones(length(row)) for row in b]
    pop!(weights[end])
    @test_throws DimensionMismatch weighted(weights, p)
end

end
