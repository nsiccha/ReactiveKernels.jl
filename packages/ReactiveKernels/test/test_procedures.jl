module ProcedureTests

using ReactiveKernels
using ReactiveKernels.Procedures
using Test

const P = ReactiveKernels.Procedures

# The printed Julia of a procedure, compiled and bound to its callees.
function compiled(p; externals = (;))
    f = Core.eval(Module(:ProcedureTestScope), julia_function(p))
    fs = callables(p; externals)
    (args...) -> Base.invokelatest(f, fs, args...)
end
function inferred(p, types...; externals = (;))
    f = Core.eval(Module(:ProcedureTestScope), julia_function(p))
    fs = callables(p; externals)
    only(Base.invokelatest(Base.return_types, f, Tuple{typeof(fs),types...}))
end

include("procedure_cases.jl")
include("procedure_random.jl")

@testset "the shared cases: ordinary Julia gives the reference results" begin
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        f = compiled(p; externals = CASE_FUNCTIONS)
        for arguments in case.arguments
            kept = deepcopy(arguments)
            expected = interpret(case.procedure, arguments...; externals = CASE_FUNCTIONS)
            @test f(arguments...) == expected
            @test typeof(f(arguments...)) == typeof(expected)
            @test arguments == kept
        end
        for (arguments, site) in case.failures
            @test_throws P.exception(site) f(arguments...)
            @test_throws P.exception(site) interpret(p, arguments...; externals = CASE_FUNCTIONS)
        end
    end
    filled = PROCEDURE_CASES[findfirst(c -> c.procedure.name === :filled, PROCEDURE_CASES)].procedure
    @test isempty(slice_copies(filled))
    @test any(s -> s isa Repeat && any(t -> t isa ReplaceSlice && t.in_place, s.body), update_in_place(filled).body)
end

# Every shared case cut at every one of its open calls, run to its end three
# ways: step by step, as printed Julia, and as printed Julia that updates in
# place. The driver makes the calls and counts them.
@testset "a procedure cut at an open call gives the results of the original" begin
    cuts = 0
    for case in PROCEDURE_CASES, callee in externals(case.procedure)
        p, name = case.procedure, callee.name
        c = cut_at(p, name)
        cuts += 1
        f = CASE_FUNCTIONS[name]
        runs = ((a...) -> interpret(c.procedure, a...; externals = CASE_FUNCTIONS),
            compiled(c.procedure; externals = CASE_FUNCTIONS),
            compiled(update_in_place(c.procedure); externals = CASE_FUNCTIONS))
        @test !any(e -> e.name === name, externals(c.procedure))
        for arguments in case.arguments
            asked = Ref(0)
            counted = (a...) -> (asked[] += 1; f(a...))
            expected = interpret(p, arguments...; externals = merge(CASE_FUNCTIONS, NamedTuple{(name,)}((counted,))))
            calls = asked[]
            for (k, enter) in enumerate(runs)
                asked[] = 0
                kept = deepcopy(arguments)
                # Step by step, a value the procedure keeps is unreadable until it is written.
                result = run_cut(enter, c, counted, arguments...; blank = k == 1 ? (_ -> P.Reserved()) : P.blank_value)
                @test result == expected
                @test typeof(result) == typeof(expected)
                @test asked[] == calls
                @test arguments == kept
            end
        end
        for (arguments, site) in case.failures, enter in runs
            @test_throws P.exception(site) run_cut(enter, c, f, arguments...)
        end
    end
    @test cuts == 32
end

const add = FunctionCallee(:add, (x, delta) -> x + delta)
const under = FunctionCallee(:under, (x, limit) -> x < limit)
const pair = FunctionCallee(:pair, (x, y) -> 10 * x + y)
const scale = FunctionCallee(:scale, (row, factor) -> row .* factor)
const total = FunctionCallee(:total, row -> sum(row))
const zero_columns = FunctionCallee(:zero_columns, (col, n) -> zeros(eltype(col), length(col), n))

@testset "branches and loops give the reference results" begin
    swap = Assign((:x, :y), (:y, :x))
    # The count is read once: writing it inside the loop changes no pass.
    loop = Repeat(:count, [If(:take, swap; merged = (:x, :y)), Literal(:count, 0)];
        index = :i, carried = (:x, :y, :i, :count))
    p = Procedure(:swaps; inputs = [:x => Float64, :y => Float64, :count => Int, :take => Bool],
        outputs = :result, body = [loop, Call(:result, pair, (:x, :y))])
    f = compiled(p)
    @test interpret(p, 1.0, 2.0, 3, true) === 21.0
    @test interpret(p, 1.0, 2.0, 2, true) === 12.0
    @test interpret(p, 1.0, 2.0, 3, false) === 12.0
    for count in 0:4, take in (false, true)
        @test f(1.0, 2.0, count, take) === interpret(p, 1.0, 2.0, count, take)
    end
    @test_throws ArgumentError f(1.0, 2.0, -1, true)
    @test_throws ArgumentError interpret(p, 1.0, 2.0, -1, true)
    @test inferred(p, Float64, Float64, Int, Bool) === Float64
    facts = liveness(p)
    @test joined(p.body[1], facts[1]) == [:x, :y]
    @test facts[1].before == Set([:x, :y, :count, :take])
    @test facts[end].after == Set([:result])

    # The index has the type of the count.
    p = Procedure(:last; inputs = [:count => Int32], outputs = :i,
        body = [Literal(:i, 0), Repeat(:count, Step[]; index = :i)], types = (; i = Int32))
    @test compiled(p)(Int32(3)) === interpret(p, Int32(3)) === Int32(3)
    @test compiled(p)(Int32(0)) === interpret(p, Int32(0)) === Int32(0)
    @test inferred(p, Int32) === Int32

    # What the test assigns is visible when the body never runs.
    step = Call(:x, add, (:x, :delta))
    p = Procedure(:advance; inputs = [:x => Float64, :delta => Float64, :limit => Float64], outputs = :x,
        body = [While([Call(:running, under, (:x, :limit))], :running, [step]; carried = (:x, :running))])
    f = compiled(p)
    @test interpret(p, 0.0, 0.5, 2.0) === 2.0
    for x in (0.0, 2.0, 3.0)
        @test f(x, 0.5, 2.0) === interpret(p, x, 0.5, 2.0)
    end
    @test joined(p.body[1], liveness(p)[1]) == [:x]

    # A first pass of its own, a finish, and an arm for no pass. The count is
    # captured before the first pass writes it.
    peeled = peeled_repeat(:count; index = :i, first = [Literal(:count, 0), step], body = [step],
        finish = [step], empty = [Literal(:x, -1.0)], captured = :captured, positive = :any,
        carried = (:x, :i), merged = (:x, :count))
    p = Procedure(:peeled; inputs = [:x => Float64, :delta => Float64, :count => Int], outputs = :x, body = peeled)
    f = compiled(p)
    @test interpret(p, 0.0, 0.5, 0) === -1.0
    @test interpret(p, 0.0, 0.5, 3) === 2.0
    for count in 0:4
        @test f(0.0, 0.5, count) === interpret(p, 0.0, 0.5, count)
    end
    @test_throws ArgumentError f(0.0, 0.5, -1)
    @test_throws ArgumentError interpret(p, 0.0, 0.5, -1)
end

@testset "a counted loop that runs at least once" begin
    case(name) = PROCEDURE_CASES[findfirst(k -> k.procedure.name === name, PROCEDURE_CASES)].procedure
    calls(block, name) = sum(s -> (s isa Call && P.callee_name(s.callee) === name) + sum(b -> calls(b, name), P.blocks(s); init = 0), block; init = 0)
    # Without a first pass of its own the round stands in the procedure once.
    p = case(:rounds)
    round, finish, none = p.body[3].yes[1].body, p.body[3].yes[2:end], p.body[3].no
    @test calls(p.body, :gradient) == 1
    twice = Procedure(:twice; inputs = [n => P.type_of(p, n) for n in p.inputs], p.outputs,
        body = peeled_repeat(:steps; first = round, body = round, finish, empty = none, captured = :captured, positive = :any))
    @test calls(twice.body, :gradient) == 2
    for steps in 0:3
        arguments = ([0.3, -1.2], [1.0, 0.5], 0.1, steps)
        @test interpret(p, arguments...; externals = CASE_FUNCTIONS) == interpret(twice, arguments...; externals = CASE_FUNCTIONS)
    end
    # What only the passes make has no value before the loop, and one after it.
    loop, facts = p.body[3].yes[1], liveness(p)[3].inner[1][1]
    @test joined(loop, facts) == [:g, :p, :q, :value]
    @test facts.before == Set([:captured, :q, :p, :h])
    @test joined(p.body[3], liveness(p)[3]) == [:p, :q, :value]
    @test inferred(case(:last_pass), Vector{Float64}, Int; externals = CASE_FUNCTIONS) ===
        NamedTuple{(:last, :i),Tuple{Vector{Float64},Int}}
    @test occursin("repeat captured, at least once\n", sprint(show, MIME("text/plain"), p))

    # No pass at all is a failure of the loop itself.
    q = case(:last_pass)
    @test first(error_sites(q)) == P.REPEAT_NONE
    for n in (0, -1)
        @test_throws P.exception(P.REPEAT_NONE) interpret(q, [1.0], n; externals = CASE_FUNCTIONS)
        @test_throws P.exception(P.REPEAT_NONE) compiled(q; externals = CASE_FUNCTIONS)([1.0], n)
    end
    for more in ((; first = 2), (; first = :n), (; until = :go), (; next = :n))
        @test_throws ProcedureError Repeat(:n, Step[]; at_least_once = true, more...)
    end
    inputs = [:x => Float64, :flag => Bool, :n => Int]
    # A plain loop may not run, also behind a test of its count, and a name that
    # one arm of the body assigns has no value for certain.
    @test_throws "`y` is read by" Procedure(:refused; inputs, outputs = :x, body = [Positive(:any, :n),
        If(:any, [Repeat(:n, [Assign(:y, :x)]), Assign(:x, :y)])])
    @test_throws "`y` is read by" Procedure(:refused; inputs, outputs = :x,
        body = [Repeat(:n, [If(:flag, [Assign(:y, :x)])]; at_least_once = true), Assign(:x, :y)])
    @test_throws "also carries [:y]" Procedure(:refused; inputs, outputs = :x,
        body = [Repeat(:n, [Assign(:y, :x)]; at_least_once = true, carried = ()), Assign(:x, :y)])

    # A gradient made for all items at once needs no array to be put into.
    V, M = Vector{Float64}, Matrix{Float64}
    all_gradients = External(:gradients; inputs = (M,), outputs = (V, M))
    b = batched(p; whole = (:h, :steps), at_once = (; gradient = all_gradients))
    @test !(:g_all in b.inputs)
    functions = (; CASE_FUNCTIONS..., gradients = q -> (vec(-sum(abs2, q; dims = 1) / 2), -q))
    q0, p0 = [0.3 1.0; -1.2 0.5], [1.0 0.0; 0.5 -0.25]
    for steps in (0, 1, 3)
        given = Dict(:items => 2, :q_all => q0, :p_all => p0, :h => 0.1, :steps => steps, :value_all => zeros(2))
        items = [interpret(p, q0[:, k], p0[:, k], 0.1, steps; externals = CASE_FUNCTIONS) for k in 1:2]
        @test interpret(b, (given[n] for n in b.inputs)...; externals = functions) ==
            (q = stacked_items([r.q for r in items]), p = stacked_items([r.p for r in items]), value = [r.value for r in items])
    end

    # Passes that a target may run together still need one.
    doubled = Procedure(:doubled; inputs = [:xs => V, :n => Int], outputs = :xs, body = [Repeat(:n,
        [ReadSlice(:x, :xs, :k; dimension = 1), Call(:x, add, (:x, :x)), ReplaceSlice(:xs, :xs, :k, :x; dimension = 1)];
        index = :k, at_least_once = true)])
    together = run_together(doubled)
    @test only(together.body).independent && only(together.body).at_least_once
    @test interpret(together, [1.0, 2.0], 2) == [2.0, 4.0]
    @test_throws P.exception(P.REPEAT_NONE) interpret(together, [1.0, 2.0], 0)
end

@testset "slices, a record result and the three failures" begin
    # A zero-based row is read, scaled and written back to the same row.
    body = [ReadSlice(:row, :bank, :level; dimension = 1, origin = 0),
        Call(:row, scale, (:row, :factor)),
        ReplaceSlice(:bank, :bank, :level, :row; dimension = 1, origin = 0),
        Call(:total, total, :row)]
    p = Procedure(:rows; inputs = [:bank => Matrix{Float64}, :level => Int, :factor => Float64],
        outputs = (:bank, :total, :row), output_names = (:bank, :sum, :row), body)
    f = compiled(p)
    bank = [1.0 2 3; 4 5 6]
    @test interpret(p, bank, 0, 2.0) == (bank = [2.0 4 6; 4 5 6], sum = 12.0, row = [2.0, 4.0, 6.0])
    for level in (0, 1)
        result = f(bank, level, 2.0)
        @test keys(result) == (:bank, :sum, :row)
        @test result == interpret(p, bank, level, 2.0)
    end
    @test bank == [1.0 2 3; 4 5 6]
    for level in (-1, 2)
        @test_throws ArgumentError("indexed storage index is out of range") f(bank, level, 2.0)
        @test_throws ArgumentError("indexed storage index is out of range") interpret(p, bank, level, 2.0)
    end
    @test inferred(p, Matrix{Float64}, Int, Float64) ===
        NamedTuple{(:bank, :sum, :row),Tuple{Matrix{Float64},Float64,Vector{Float64}}}

    # A column of the wrong length, and an entry of a vector.
    p = Procedure(:column; inputs = [:m => Matrix{Float64}, :j => Int, :v => Vector{Float64}], outputs = :m,
        body = [ReplaceSlice(:m, :m, :j, :v; dimension = 2)])
    f = compiled(p)
    m = zeros(2, 3)
    @test f(m, 3, [1.0, 2.0]) == interpret(p, m, 3, [1.0, 2.0]) == [0 0 1.0; 0 0 2.0]
    @test iszero(m)
    @test_throws DimensionMismatch("replacement slice axes") f(m, 1, [1.0, 2.0, 3.0])
    @test_throws DimensionMismatch("replacement slice axes") interpret(p, m, 1, [1.0, 2.0, 3.0])
    p = Procedure(:entry; inputs = [:a => Vector{Float64}, :i => Int], outputs = (:a, :x),
        body = [ReadSlice(:x, :a, :i; dimension = 1), Call(:x, add, (:x, :x)),
            ReplaceSlice(:a, :a, :i, :x; dimension = 1)])
    a = [1.0, 2.0, 3.0]
    @test compiled(p)(a, 2) == interpret(p, a, 2) == (a = [1.0, 4.0, 3.0], x = 4.0)
    @test a == [1.0, 2.0, 3.0]

    # A slice of a three-dimensional array.
    p = Procedure(:middle; inputs = [:a => Array{Float64,3}, :j => Int], outputs = (:a, :s),
        body = [ReadSlice(:s, :a, :j; dimension = 2), Call(:s, scale, (:s, :j)),
            ReplaceSlice(:a, :a, :j, :s; dimension = 2)])
    a = reshape(collect(1.0:24.0), 2, 3, 4)
    result = compiled(p)(a, 2)
    @test result == interpret(p, a, 2)
    @test result.s == 2 .* a[:, 2, :] && result.a[:, 2, :] == result.s && result.a[:, 1, :] == a[:, 1, :]

    check = Check(:ok, ErrorSite(:failure, "the step size must be positive"))
    p = Procedure(:checked; inputs = [:ok => Bool, :x => Float64], outputs = :x, body = [check])
    @test compiled(p)(true, 1.0) === interpret(p, true, 1.0) === 1.0
    @test_throws ErrorException("the step size must be positive") compiled(p)(false, 1.0)
    @test_throws ErrorException("the step size must be positive") interpret(p, false, 1.0)
    @test_throws ProcedureError ErrorSite(:bounds, "x")
end

@testset "storage directives change allocations, never results" begin
    scaled = FunctionCallee(:scaled, (col, i) -> col .* i)
    filled(in_place) = Procedure(:filled; inputs = [:col => Vector{Float64}, :n => Int], outputs = :buf,
        body = [Call(:buf, zero_columns, (:col, :n)),
            Repeat(:n, [Call(:tmp, scaled, (:col, :i)),
                ReplaceSlice(:buf, :buf, :i, :tmp; dimension = 2, in_place)]; index = :i)])
    col = [1.0, 2.0, 3.0, 4.0]
    expected = col * transpose(collect(1.0:64.0))
    growth = map((false, true)) do in_place
        p = filled(in_place)
        f = compiled(p)
        @test f(col, 64) == interpret(p, col, 64) == expected
        f(col, 256)
        (@allocated f(col, 256)) / (@allocated f(col, 64))
    end
    # A copy per write is quadratic in the number of columns; a write in place is linear.
    @test growth[1] > 8
    @test growth[2] < 8
    @test col == [1.0, 2.0, 3.0, 4.0]

    # An input is never written: its copy is.
    p = Procedure(:overwrite; inputs = [:a => Vector{Float64}, :i => Int, :v => Float64], outputs = :b,
        body = [Copy(:b, :a), ReplaceSlice(:b, :b, :i, :v; dimension = 1, in_place = true)])
    a = [1.0, 2.0, 3.0]
    @test compiled(p)(a, 2, 9.0) == interpret(p, a, 2, 9.0) == [1.0, 9.0, 3.0]
    @test a == [1.0, 2.0, 3.0]
    @test_throws ProcedureError ReplaceSlice(:b, :a, :i, :v; dimension = 1, in_place = true)

    # Arrays inside a record are copied too.
    record = FunctionCallee(:record, (a, x) -> (; a, x))
    first_of = FunctionCallee(:first_of, r -> r.a)
    p = Procedure(:records; inputs = [:a => Vector{Float64}, :i => Int, :v => Float64], outputs = (:r, :b),
        body = [Call(:r, record, (:a, :v)), Copy(:s, :r), Call(:b, first_of, :s),
            ReplaceSlice(:b, :b, :i, :v; dimension = 1, in_place = true)])
    result = compiled(p)(a, 1, 7.0)
    @test result == interpret(p, a, 1, 7.0) == (r = (a = [1.0, 2.0, 3.0], x = 7.0), b = [7.0, 2.0, 3.0])
    @test a == [1.0, 2.0, 3.0]
end

@testset "slice updates are written in place where no later read can see it" begin
    zero_cols = FunctionCallee(:zero_cols, (col, n) -> zeros(length(col), n))
    zeros_count = FunctionCallee(:zeros_count, (col, n) -> (zeros(length(col), n), length(col)); outputs = 2)
    scaled = FunctionCallee(:scaled, (col, s) -> col .* s)
    flat = FunctionCallee(:flat, buf -> vec(buf))                   # the array's own storage
    record = FunctionCallee(:record, (buf, total) -> (; buf, total))  # holds the array
    record_sum = FunctionCallee(:record_sum, rec -> sum(rec.buf) + rec.total)
    plus = FunctionCallee(:plus, (a, b) -> a + b)
    write_column(array, index, value) = ReplaceSlice(array, array, index, value; dimension = 2)
    repeat_i(steps...) = Repeat(:n, Step[steps...]; index = :i)
    program(outputs, steps...) = Procedure(:storage; inputs = [:col => Vector{Float64}, :n => Int],
        outputs, body = Step[steps...])
    col = [1.0, 2.0, 3.0, 4.0]
    in_place(p) = (found = Set{Symbol}(); each_step(s -> s isa ReplaceSlice && s.in_place && push!(found, s.array), p); found)
    copied(p) = (found = Symbol[]; each_step(s -> s isa Copy && push!(found, s.destination), p); sort!(found))
    each_step(f, p::Procedure) = each_step(f, p.body)
    each_step(f, block::Vector{Step}) = for s in block
        f(s)
        foreach(b -> each_step(f, b), P.blocks(s))
    end
    # The transformed procedure gives the reference results of the original,
    # and what filling `n` columns allocates at two sizes.
    function check(p; n = 3)
        q = update_in_place(p)
        f = compiled(q)
        @test f(col, n) == interpret(p, col, n) == interpret(q, col, n)
        @test col == [1.0, 2.0, 3.0, 4.0]
        f(col, 64)
        q, ((@allocated f(col, 64)), (@allocated f(col, 256)))
    end
    linear((small, large)) = large < 8 * small

    start = Call(:buf, zero_cols, (:col, :n))
    fill = (Call(:tmp, scaled, (:col, :i)), write_column(:buf, :i, :tmp))
    sum_buf = Call(:total, total, :buf)

    # A read after the loop does not make each write copy.
    q, cost = check(program((:buf, :total), start, repeat_i(fill...), sum_buf))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf] && linear(cost)
    @test isempty(slice_copies(q))
    # Read between the writes: every pass sees the columns written so far.
    q, cost = check(program((:buf, :total), start, sum_buf, repeat_i(sum_buf, Call(:sum, plus, (:total, :i)),
        Call(:tmp, scaled, (:col, :sum)), write_column(:buf, :i, :tmp))))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf] && linear(cost)
    # One call that gives several outputs starts the array.
    q, cost = check(program((:buf, :k), Call((:buf, :k), zeros_count, (:col, :n)), repeat_i(fill...)))
    @test in_place(q) == Set([:buf]) && linear(cost)

    # `flat` is the array's own storage. Read after more writes, it keeps its
    # value through one copy where it is assigned.
    q, cost = check(program((:buf, :flat), start, repeat_i(fill...), Call(:flat, flat, :buf),
        repeat_i(Call(:tmp, scaled, (:col, :n)), write_column(:buf, :i, :tmp))))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf, :flat] && linear(cost)
    # Read only before the next write, it needs no copy.
    q, _ = check(program((:buf, :total), start, repeat_i(fill...), Call(:flat, flat, :buf),
        Call(:total, total, :flat), write_column(:buf, :n, :col)))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf]
    # Held by a record, and by a value taken from one that shares it.
    q, cost = check(program((:buf, :total), start, sum_buf, repeat_i(fill...),
        Call(:rec, record, (:buf, :total)), write_column(:buf, :n, :col), Call(:total, record_sum, :rec)))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf, :rec] && linear(cost)
    q, _ = check(program((:buf, :late), start, repeat_i(fill...), Call(:flat, flat, :buf),
        Call(:late, flat, :flat), write_column(:buf, :n, :col)))
    @test copied(q) == [:buf, :flat]
    # Borrowed in one pass of a loop and read in the next, after the write.
    q, _ = check(program((:buf, :total), start, Call(:flat, flat, :buf), sum_buf,
        repeat_i(Call(:sum, total, :flat), Call(:total, plus, (:total, :sum)), Call(:flat, flat, :buf), fill...)))
    # Only the value assigned inside the loop is read after a write.
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf, :flat]
    @test q.body[2:4] == [Copy(:buf, :buf), Call(:flat, flat, :buf), sum_buf]
    @test q.body[5].body[3:4] == [Call(:flat, flat, :buf), Copy(:flat, :flat)]
    # The value written shares the array it is written to.
    q, _ = check(program(:buf, start, repeat_i(fill...), Call(:flat, flat, :buf),
        ReadSlice(:x, :flat, :n; dimension = 1), ReplaceSlice(:flat, :flat, :n, :x; dimension = 1),
        Call(:tmp, scaled, (:col, :n)), Call(:view, FunctionCallee(:first_column, buf -> view(buf, :, 1)), :buf),
        Call(:tmp, plus, (:tmp, :view)), write_column(:buf, :n, :tmp)))
    @test in_place(q) == Set([:buf, :flat])
    # A view has no copy of its own type; what is computed from it is copied.
    @test Copy(:tmp, :tmp) in q.body && !(:view in copied(q))

    # Another name for the array, read after a write, is copied where it is assigned,
    # as `previous = copy(x)` before a loop that writes `x`.
    q, cost = check(program((:buf, :other), start, Assign(:other, :buf), repeat_i(fill...)))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf, :other] && linear(cost)
    kept = Procedure(:sweeps; inputs = [:col => Vector{Float64}, :n => Int], outputs = (:buf, :other, :total),
        body = [start, sum_buf, Call(:other, zero_cols, (:col, :n)), Literal(:sweeps, 2),
            Repeat(:sweeps, [Assign(:other, :buf), repeat_i(fill...), Call(:total, total, :other)])])
    q, cost = check(kept)
    @test isempty(slice_copies(kept)) && in_place(q) == Set([:buf]) && copied(q) == [:buf, :other] && linear(cost)
    # An assignment that runs more often than the writes would copy more than
    # they do. The array then keeps its copy per write, and the reason is given.
    for (often, write) in ((repeat_i(Assign(:other, :buf)), write_column(:buf, :n, :col)),
                           (repeat_i(Assign(:other, :buf), Call(:last, FunctionCallee(:is_last, ==), (:i, :n)),
                                If(:last, [write_column(:buf, :i, :col)])), sum_buf))
        renamed = program((:buf, :other), start, Assign(:other, :buf), often, write)
        q, _ = check(renamed)
        @test isempty(in_place(q)) && isempty(copied(q))
        @test only(slice_copies(renamed)) == only(slice_copies(q)) == (:buf =>
            "`other` is another name for it (`other = buf`), is read after a write, and is assigned more often than the array is written")
    end
    # Read before the next write, the second name changes nothing.
    q, cost = check(program((:buf, :total), start, repeat_i(fill...), Assign(:other, :buf), Call(:total, total, :other)))
    @test in_place(q) == Set([:buf]) && linear(cost)
    # An updated copy under another name leaves the array it came from alone.
    q, _ = check(program((:buf, :other), start, repeat_i(fill...), Call(:tmp, scaled, (:col, :n)),
        ReplaceSlice(:other, :buf, :n, :col; dimension = 2), write_column(:other, :n, :tmp),
        write_column(:buf, :n, :tmp)))
    @test in_place(q) == Set([:buf, :other]) && copied(q) == [:buf]
    # An array that an assignment gives a value, as `x = previous` after a rejected
    # step, is copied there; it keeps its copies where that would be more often.
    q, cost = check(program(:buf, start, Assign(:kept, :buf), Assign(:buf, :kept), repeat_i(fill...)))
    @test in_place(q) == Set([:buf]) && copied(q) == [:buf, :buf] && linear(cost)
    assigned = program(:buf, start, Assign(:kept, :buf), repeat_i(Assign(:buf, :kept)), write_column(:buf, :n, :col))
    @test slice_copies(assigned) == [:buf => "`buf = kept` assigns it without a copy, more often than it is written"]
    @test isempty(in_place(first(check(assigned))))

    # An input that is updated is copied once, on entry; in a `while` and in a
    # branch the writes are in place too.
    under_n = FunctionCallee(:under_n, (i, n) -> i < n)
    p = Procedure(:inputs; inputs = [:a => Vector{Float64}, :n => Int, :flag => Bool], outputs = (:a, :i),
        body = [Literal(:i, 0), Literal(:x, 2.0),
            While([Call(:go, under_n, (:i, :n))], :go,
                [Call(:i, plus, (:i, :n)), Literal(:i, 1), If(:flag, [ReplaceSlice(:a, :a, :i, :x; dimension = 1)])])])
    a = [1.0, 1.0, 1.0]
    q = update_in_place(p)
    @test in_place(q) == Set([:a]) && copied(q) == [:a] && q.body[1] == Copy(:a, :a)
    @test compiled(q)(a, 1, true) == interpret(p, a, 1, true) == (a = [2.0, 1.0, 1.0], i = 1)
    @test compiled(q)(a, 1, false) == interpret(p, a, 1, false) == (a = [1.0, 1.0, 1.0], i = 1)
    @test a == [1.0, 1.0, 1.0]
    # The transform changes nothing it has already decided.
    @test update_in_place(q).body == [Copy(:a, :a); q.body]
end

@testset "open calls and mapped callees" begin
    gradient = External(:gradient; inputs = (Vector{Float64},), outputs = (Float64, Vector{Float64}))
    kick = FunctionCallee(:kick, (p, g, h) -> p .+ (h / 2) .* g)
    drift = FunctionCallee(:drift, (q, p, h) -> q .+ h .* p)
    leapfrog = Procedure(:leapfrog;
        inputs = [:q => Vector{Float64}, :p => Vector{Float64}, :h => Float64, :steps => Int],
        outputs = (:q, :p, :value),
        body = [Call((:value, :g), gradient, :q),
            Repeat(:steps, [Call(:p, kick, (:p, :g, :h)), Call(:q, drift, (:q, :p, :h)),
                Call((:value, :g), gradient, :q), Call(:p, kick, (:p, :g, :h))])])
    @test externals(leapfrog) == [gradient]
    normal(q) = (-sum(abs2, q) / 2, -q)
    function by_hand(q, p, h, steps)
        value, g = normal(q)
        for _ in 1:steps
            p = p .+ (h / 2) .* g
            q = q .+ h .* p
            value, g = normal(q)
            p = p .+ (h / 2) .* g
        end
        (; q, p, value)
    end
    q, p = [0.3, -1.2, 0.7], [1.0, 0.5, -0.25]
    f = compiled(leapfrog; externals = (; gradient = normal))
    for steps in (0, 1, 7)
        @test f(q, p, 0.1, steps) == interpret(leapfrog, q, p, 0.1, steps; externals = (; gradient = normal)) ==
            by_hand(q, p, 0.1, steps)
    end
    @test_throws ProcedureError interpret(leapfrog, q, p, 0.1, 1)
    @test_throws ProcedureError callables(leapfrog)
    @test inferred(leapfrog, Vector{Float64}, Vector{Float64}, Float64, Int; externals = (; gradient = normal)) ===
        NamedTuple{(:q, :p, :value),Tuple{Vector{Float64},Vector{Float64},Float64}}

    # One call per slice along the last axis, results stacked along a new last axis.
    shift = Mapped(FunctionCallee(:shift, (column, delta) -> column .+ delta); mapped = (true, false))
    sums = Mapped(total; mapped = (true,))
    both = Mapped(FunctionCallee(:both, (a, b) -> (a + b, [a, b]); outputs = 2); mapped = (true, true))
    p = Procedure(:columns; inputs = [:m => Matrix{Float64}, :delta => Float64, :u => Vector{Float64}],
        outputs = (:shifted, :sums, :plus, :pairs),
        body = [Call(:shifted, shift, (:m, :delta)), Call(:sums, sums, :shifted),
            Call((:plus, :pairs), both, (:sums, :u))])
    m, u = [1.0 2 3; 4 5 6], [10.0, 20.0, 30.0]
    result = compiled(p)(m, 0.5, u)
    @test result == interpret(p, m, 0.5, u)
    @test result.shifted == m .+ 0.5 && result.sums == [6.0, 8.0, 10.0]
    @test result.plus == [16.0, 28.0, 40.0] && result.pairs == [6.0 8 10; 10 20 30]
    @test_throws DimensionMismatch compiled(p)(m, 0.5, [1.0, 2.0])
    @test_throws ArgumentError compiled(p)(zeros(2, 0), 0.5, Float64[])
    @test_throws ProcedureError Mapped(total; mapped = (false,))
end

@testset "a mapped callee with results of several kinds" begin
    both(x, k) = (x .* k, sum(x))
    ragged(x, k) = x[1:k]
    m = [1.0 2.0; 3.0 4.0]
    p = Procedure(:each; inputs = [:m => Matrix{Float64}, :k => Vector{Int}], outputs = :pairs,
        body = [Call(:pairs, Mapped(FunctionCallee(:both, both); mapped = (true, true)), (:m, :k))])
    @test type_of(p, :pairs) === Tuple{Matrix{Float64},Vector{Float64}}
    @test interpret(p, m, [1, 10]) == ([1.0 20.0; 3.0 40.0], [4.0, 6.0]) == compiled(p)(m, [1, 10])
    # Slices whose results differ in size have no stack.
    q = Procedure(:uneven; inputs = [:m => Matrix{Float64}, :k => Vector{Int}], outputs = :part,
        body = [Call(:part, Mapped(FunctionCallee(:ragged, ragged); mapped = (true, true)), (:m, :k))])
    @test interpret(q, m, [2, 2]) == m
    @test_throws DimensionMismatch interpret(q, m, [2, 1])
    @test_throws DimensionMismatch compiled(q)(m, [1, 2])
    @test error_sites(q)[1:3] == [MAPPED_EMPTY, MAPPED_LENGTHS, MAPPED_RESULTS]
end

@testset "a procedure that cannot run is refused when it is built" begin
    inputs = [:x => Float64, :n => Int, :flag => Bool]
    refused(body; outputs = :x, kwargs...) =
        @test_throws ProcedureError Procedure(:refused; inputs, outputs, body, kwargs...)
    refused([Call(:x, add, (:x, :y))])                                   # `y` is never assigned
    refused([If(:flag, [Literal(:y, 1.0)]), Call(:x, add, (:x, :y))])     # assigned in one arm only
    refused([Repeat(:n, [Literal(:y, 1.0)]), Call(:x, add, (:x, :y))])    # the loop may not run
    refused([Assign(:x, :n)])                                             # a name has one type
    refused([Literal(:n, true)])
    refused([Literal(:n, 1.5)])
    refused([If(:x, [Literal(:x, 0.0)])])                                 # a condition is a Bool
    refused([Repeat(:flag, Step[])])                                      # a count is an integer
    refused([Repeat(:x, Step[])])
    refused([ReadSlice(:y, :x, :n; dimension = 1)])                       # not an array
    refused([Reserve(:y)]; outputs = :y)                                  # neither `like` nor a type
    refused(Step[]; outputs = :y)                                         # the output is never assigned
    refused(Step[]; outputs = Symbol[])
    refused(Step[]; types = (; y = Float64))                              # declared and never assigned
    refused([Literal(:y, 1.0), Assign(:y, :x)]; types = (; y = Float32))     # declared Float32, assigned Float64
    refused([Repeat(:n, [Call(:x, add, (:x, :x))]; carried = (:n,))])     # the loop also carries `x`
    refused([Call((:x, :y), add, (:x, :x))])                              # one output, two names
    @test_throws ProcedureError Assign((:x, :x), (:n, :n))
    @test_throws ProcedureError Assign((:x, :y), (:n,))

    # A declared type is kept, and a reserved name can be carried.
    p = Procedure(:reserved; inputs, outputs = (:x, :y, :z),
        body = [Reserve(:y; like = :x), Reserve(:z), Literal(:h, 1.5),
            If(:flag, [Call(:y, add, (:x, :x)), Literal(:z, 0.1)])],
        types = (; z = Float32, h = Float32))
    @test [v.name => v.type for v in p.variables] ==
        [:x => Float64, :n => Int, :flag => Bool, :y => Float64, :z => Float32, :h => Float32]
    # A literal takes the type of its name: 0.1 is rounded to Float32.
    @test compiled(p)(1.0, 0, true) === interpret(p, 1.0, 0, true) === (x = 1.0, y = 2.0, z = 0.1f0)
    @test compiled(p)(1.0, 0, false) === (x = 1.0, y = 0.0, z = 0.0f0)
    @test interpret(p, 1.0, 0, false).y isa P.Reserved
    reading = Procedure(:reading; inputs, outputs = :x, body = [Reserve(:y; like = :x), Call(:x, add, (:x, :y))])
    @test_throws ProcedureError interpret(reading, 1.0, 0, true)

    # The sizes of a reserved array, for a target whose shapes are fixed: a
    # length, the name of an integer, or an axis of another array.
    stack = FunctionCallee(:stack, (a, n) -> zeros(n, size(a, 2), 3))
    sized = Reserve(:w; size = (:n, :a => 2, 3))
    p = Procedure(:sized; inputs = [:a => Matrix{Float64}, :n => Int, :flag => Bool], outputs = :w,
        body = [sized, If(:flag, [Call(:w, stack, (:a, :n))])], types = (; w = Array{Float64,3}))
    @test P.reads(sized) == [:n, :a] && liveness(p)[1].before == Set([:a, :n, :flag])
    @test size(compiled(p)(zeros(2, 5), 4, true)) == (4, 5, 3)
    @test size(compiled(p)(zeros(2, 5), 4, false)) == (0, 0, 0)
    @test occursin("w = reserve of size (n, a[axis 2], 3)", sprint(show, MIME"text/plain"(), p))
    sizes(entries...; T = Array{Float64,3}) = @test_throws ProcedureError Procedure(:sized;
        inputs = [:a => Matrix{Float64}, :n => Int, :flag => Bool], outputs = :w,
        body = [Reserve(:w; size = entries)], types = (; w = T))
    sizes(:n, 3)                                # two sizes for three axes
    sizes(:n, :flag, 3)                         # a size is an integer
    sizes(:n, :a => 3, 3)                       # `a` has two axes
    sizes(:n, :n => 1, 3)                       # `n` is not an array
    sizes(:n, :m, 3)                            # `m` is never assigned
    sizes(-1, 1, 1)
    sizes(1; T = Float64)                       # a number has no sizes
    @test_throws ProcedureError Reserve(:w; like = :a, size = (1, 2))
end

@testset "names that are not Julia identifiers, and the printed form" begin
    p = Procedure(Symbol("update!"); inputs = [Symbol("#state") => Float64, :size => Float64, :end => Float64],
        outputs = (Symbol("#state"), :size), output_names = (:state, :size),
        body = [Call(Symbol("#state"), add, (Symbol("#state"), :size)), Call(:size, add, (:size, :end)),
            Assign(:callees, :size), Call(:size, add, (:size, :callees))])
    @test compiled(p)(1.0, 2.0, 3.0) === interpret(p, 1.0, 2.0, 3.0) === (state = 3.0, size = 10.0)

    step = Call(:x, add, (:x, :delta))
    p = Procedure(:shown; inputs = [:x => Float64, :delta => Float64, :n => Int, :limit => Float64], outputs = :x,
        body = [Repeat(:n, [step]; index = :i, first = 2),
            While([Call(:go, under, (:x, :limit))], :go, [step])])
    @test sprint(show, MIME"text/plain"(), p) == """
        procedure shown(x::Float64, delta::Float64, n::$Int, limit::Float64)
          repeat n as i from 2
            x = add(x, delta)
          loop
            go = under(x, limit)
          while go
            x = add(x, delta)
          return x"""
    @test Call(:x, add, (:x, :delta)) == step && hash(Call(:x, add, (:x, :delta))) == hash(step)

    # A parallel assignment is printed as moves that read every source before
    # it is overwritten, with one saved value per cycle.
    @test P.sequential_moves([:a, :b, :c], [:b, :c, :a]) == [(1, :a), (:a, :b), (:b, :c), (:c, 1)]
    @test P.sequential_moves([:b, :a], [:c, :b]) == [(:a, :b), (:b, :c)]
    @test P.sequential_moves([:a, :b], [:a, :c]) == [(:b, :c)]
    p = Procedure(:rotate; inputs = [:a => Float64, :b => Float64, :c => Float64, :d => Float64],
        outputs = (:a, :b, :c, :d, :e),
        body = [Assign((:a, :b, :c), (:b, :c, :a)), Assign((:d, :e), (:c, :c)), Assign((:a, :d), (:d, :a))])
    @test compiled(p)(1.0, 2.0, 3.0, 4.0) === interpret(p, 1.0, 2.0, 3.0, 4.0) ===
        (a = 1.0, b = 3.0, c = 1.0, d = 2.0, e = 1.0)
    @test Call(:x, under, (:x, :delta)) != step
end

@testset "a switch, and a counted loop that is left and entered again" begin
    p = Procedure(:chosen; inputs = [:k => Int, :x => Float64], outputs = :x,
        body = [Switch(:k, [[Literal(:x, 1.0)], Step[], [Call(:x, add, (:x, :x))]])])
    for run in (compiled(p), (a...) -> interpret(p, a...))
        @test run(1, 5.0) === 1.0
        @test run(2, 5.0) === 5.0
        @test run(3, 5.0) === 10.0
        @test_throws ArgumentError("switch selector is out of range") run(0, 5.0)
        @test_throws ArgumentError("switch selector is out of range") run(4, 5.0)
    end
    @test only(liveness(p)).before == Set([:k, :x])
    # A name is assigned after a switch only if every case assigns it.
    @test_throws ProcedureError Procedure(:some; inputs = [:k => Int], outputs = :y,
        body = [Switch(:k, [[Literal(:y, 1.0)], Step[]])])
    @test_throws ProcedureError Procedure(:real; inputs = [:k => Float64, :x => Float64], outputs = :x,
        body = [Switch(:k, [Step[]])])
    @test_throws ProcedureError Procedure(:none; inputs = [:k => Int, :x => Float64], outputs = :x,
        body = [Switch(:k, Vector{Step}[])])

    # The loop stops in the pass where `stop` comes to hold, and `next` is
    # that pass; a loop that ran to its end gives the count plus one.
    reached = FunctionCallee(:reached, (i, limit) -> i >= limit)
    loop = Repeat(:n, [Call(:x, add, (:x, :x)), Call(:stop, reached, (:i, :limit))];
        index = :i, first = :from, until = :stop, next = :next)
    p = Procedure(:partial; inputs = [:x => Float64, :n => Int, :from => Int, :limit => Int, :stop => Bool],
        outputs = (:x, :next, :stop), body = [loop])
    for run in (compiled(p), (a...) -> interpret(p, a...))
        @test run(1.0, 5, 1, 3, false) === (x = 8.0, next = 3, stop = true)
        @test run(1.0, 5, 1, 9, false) === (x = 32.0, next = 6, stop = false)
        @test run(1.0, 5, 4, 9, false) === (x = 4.0, next = 6, stop = false)
        @test run(1.0, 5, 6, 9, false) === (x = 1.0, next = 6, stop = false)
        @test run(1.0, 5, 3, 2, false) === (x = 2.0, next = 3, stop = true)
        @test run(1.0, 5, 2, 9, true) === (x = 1.0, next = 2, stop = true)
        @test_throws ArgumentError("repeat count must be nonnegative") run(1.0, -1, 1, 3, false)
    end
    @test only(liveness(p)).before == Set([:x, :n, :from, :limit, :stop])
    @test joined(loop, only(liveness(p))) == [:stop, :x]
    @test occursin("repeat n as i from from until stop, then next = the next pass", sprint(show, MIME"text/plain"(), p))
    @test_throws ProcedureError Procedure(:start; inputs = [:x => Float64, :n => Int, :from => Float64],
        outputs = :x, body = [Repeat(:n, Step[]; first = :from)])
end

@testset "a cut inside a loop that is left early" begin
    ask = External(:ask; inputs = (Float64,), outputs = (Float64,))
    test = Call(:far, FunctionCallee(:above, (x, limit) -> x > limit), (:x, :limit))
    call = [Call(:y, ask, :x), Assign(:x, :y)]
    # The test before the call or after it in a pass, and once before the loop.
    for body in ([test; call], [call; test])
        p = Procedure(:grow; inputs = [:x => Float64, :limit => Float64, :n => Int], outputs = (:x, :k, :far), types = (; far = Bool, k = Int),
            body = [test; Repeat(:n, body; until = :far, next = :k)])
        c = cut_at(p, :ask)
        runs = ((a...) -> interpret(c.procedure, a...), compiled(c.procedure), compiled(update_in_place(c.procedure)))
        for x in (1.0, 50.0), limit in (0.5, 10.0, 1e9), n in (0, 1, 7)
            expected = interpret(p, x, limit, n; externals = (; ask = v -> 2v))
            @test all(enter -> run_cut(enter, c, v -> 2v, x, limit, n) == expected, runs)
        end
    end
end

@testset "a cut inside branches and loops, with names the steps overwrite" begin
    slope = External(:slope; inputs = (Float64,), outputs = (Float64,))
    less = FunctionCallee(:less, n -> n - 1)
    flip = FunctionCallee(:flip, !)
    p = Procedure(:tangled; inputs = [:x => Float64, :n => Int, :limit => Float64], outputs = (:total, :g, :n),
        body = [
            Call(:g, slope, :x),
            Call(:total, add, (:x, :g)),
            Repeat(:n, [
                Call(:n, less, :n),                         # the count changes inside its loop
                Call(:small, under, (:total, :limit)),
                If(:small, [
                    Call(:small, flip, :small),             # the condition changes inside its arm
                    Call(:g, slope, :total),
                    Call(:total, add, (:total, :g)),
                ], [Call(:total, add, (:total, :x))]),
                While([Call(:low, under, (:total, :limit))], :low, [
                    Call(:g, slope, :total),
                    Call(:total, add, (:total, :g)),
                ]),
            ]; index = :i),
        ])
    f = t -> 1 + abs(t) / 2
    c = cut_at(p, :slope)
    @test length(c.waits_for) == 3
    @test c.callee === slope
    @test c.request == [:slope_argument_1] && c.supplied == [:slope_result_1]
    @test c.procedure.inputs[1:2] == [:phase, :slope_result_1]
    @test c.procedure.outputs[1:5] == [:phase, :slope_argument_1, :total, :g, :n]
    # The saved count, the saved branch and the pass of the loop are kept between entries.
    @test issubset([:count, :taken, :pass, :slope_argument_1, :total, :g, :n], c.carried)
    runs = ((a...) -> interpret(c.procedure, a...), compiled(c.procedure), compiled(update_in_place(c.procedure)))
    for arguments in ((0.5, 3, 4.0), (0.5, 0, 4.0), (-3.0, 4, 10.0), (5.0, 2, 1.0), (0.0, 6, 40.0))
        asked = Ref(0)
        counted = t -> (asked[] += 1; f(t))
        expected = interpret(p, arguments...; externals = (; slope = counted))
        calls = asked[]
        @test calls >= 1
        for enter in runs
            asked[] = 0
            @test run_cut(enter, c, counted, arguments...) === expected
            @test asked[] == calls
        end
    end

    # Entered at a phase that is no call, and at a call it does not wait at.
    blank = Any[P.blank_value(type_of(c.procedure, n)) for n in c.procedure.inputs]
    for enter in runs
        @test_throws ArgumentError("switch selector is out of range") enter(6, blank[2:end]...)
        @test_throws ArgumentError("a cut procedure was entered at a call it does not wait at") enter(3, blank[2:end]...)
        # Entered when finished, it does nothing.
        @test c.finished == 5
        @test enter(5, blank[2:end]...) == NamedTuple{Tuple(c.procedure.outputs)}(
            Tuple(n === :phase ? 5 : blank[findfirst(==(n), c.procedure.inputs)] for n in c.procedure.outputs))
    end

    @test_throws ProcedureError cut_at(p, :gradient)
    @test_throws ProcedureError cut_at(p, :slope; phase = :total)
    @test_throws ProcedureError cut_at(update_in_place(c.procedure), :slope)
    filled = PROCEDURE_CASES[findfirst(k -> k.procedure.name === :filled, PROCEDURE_CASES)].procedure
    @test_throws ProcedureError cut_at(update_in_place(filled), :total)
    mapped = Procedure(:slopes; inputs = [:xs => Vector{Float64}], outputs = :gs,
        body = [Call(:gs, Mapped(slope; mapped = (true,)), :xs)])
    @test_throws ProcedureError cut_at(mapped, :slope)
    early = Procedure(:early; inputs = [:x => Float64, :n => Int, :stop => Bool], outputs = :x,
        body = [Repeat(:n, [Call(:x, slope, :x)]; until = :stop)])
    # A loop whose stop flag is an input: all passes or none.
    whole = cut_at(early, :slope)
    for stop in (false, true)
        @test run_cut((a...) -> interpret(whole.procedure, a...), whole, f, 1.0, 3, stop) == interpret(early, 1.0, 3, stop; externals = (; slope = f))
    end
end

# Methods nobody wrote by hand: what a cut one reads, writes and asks for is
# what the original does, also where a branch or loop around the call is entered
# again and its own names have changed.
@testset "random methods cut at one call or at two" begin
    same, cuts, both = 0, 0, 0
    calls = Tuple{Symbol,Float64}[]
    answers = map((name, f) -> (x -> (push!(calls, (name, x)); f(x))), (; ask = :ask, tell = :tell), RandomPrograms.ANSWERS)
    # What a run returns, and which calls it made with which arguments, in order.
    logged(run) = (empty!(calls); result = run(); (result, copy(calls)))
    for seed in 1:120
        p = RandomPrograms.program(seed)
        names = [c.name for c in externals(p)]
        isempty(names) && continue
        cuts, both = cuts + 1, both + (length(names) == 2)
        c, one = cut_at(p, names...), cut_at(p, first(names))
        @test isempty(externals(c.procedure)) && [e.name for e in externals(one.procedure)] == names[2:end]
        runs = Any[(c, (a...) -> interpret(c.procedure, a...), _ -> P.Reserved()),
            (one, (a...) -> interpret(one.procedure, a...; externals = answers), _ -> P.Reserved())]
        cuts <= 6 && push!(runs, (c, compiled(update_in_place(c.procedure)), P.blank_value))
        same += all(RandomPrograms.ARGUMENTS) do arguments
            expected = logged(() -> interpret(p, arguments...; externals = answers))
            all(((c, enter, blank),) -> isequal(logged(() -> run_cut(enter, c, answers, arguments...; blank)), expected), runs)
        end
    end
    @test cuts > 100 && both > 50 && same == cuts
end

@testset "a cut at two calls says which one it waits for" begin
    V = Vector{Float64}
    slope, scale = External(:slope; inputs = (V,), outputs = (Float64, V)), External(:scale; inputs = (Float64,), outputs = (Float64,))
    f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
    moved(x, g, h) = x .- h .* g
    beyond(value, limit) = value > limit
    p = Procedure(:scaled; inputs = [:x => V, :h => Float64, :limit => Float64, :n => Int], outputs = (:x, :value, :h), types = (; far = Bool),
        body = [Call((:value, :g), slope, :x), Repeat(:n, [Call(:far, f(beyond), (:value, :limit)),
            If(:far, [Call(:h, scale, :h)], Step[]), Call(:x, f(moved), (:x, :g, :h)), Call((:value, :g), slope, :x)])])
    given = (; scale = h -> h / 2, slope = x -> (sum(abs2, x) / 2, x))
    c = cut_at(p, :slope, :scale)
    @test c.procedure.name === :scaled_at_slope_and_scale
    @test [call.callee for call in c.calls] == [slope, scale] && c.waits_for == [1, 2, 1] && c.finished == 5
    @test c.calls[1].request == [:slope_argument_1] && c.calls[1].supplied == [:slope_result_1, :slope_result_2]
    @test c.calls[2].request == [:scale_argument_1] && c.calls[2].supplied == [:scale_result_1]
    arguments = ([3.0, -4.0], 0.5, 2.0, 4)
    expected = interpret(p, arguments...; externals = given)
    @test all(enter -> run_cut(enter, c, given, arguments...) == expected,
        ((a...) -> interpret(c.procedure, a...), compiled(c.procedure), compiled(update_in_place(c.procedure))))
    enter(a...) = interpret(c.procedure, a...)
    @test_throws "waits for `slope` and `scale`: pass one function for each" run_cut(enter, c, given.slope, arguments...)
    @test_throws "waits for `scale`, which no function was given for" run_cut(enter, c, (; given.slope), arguments...)
    @test_throws "has a `request` for each of them: read `calls`" c.request
    @test_throws "cannot be cut twice at one name" cut_at(p, :slope, :slope)
    @test_throws "has no open call `gradient`" cut_at(p, :slope, :gradient)
    # One name: its own request and results, and one function or a named one.
    alone = cut_at(p, :scale)
    @test alone.callee === scale && alone.request == [:scale_argument_1] && alone.supplied == [:scale_result_1]
    @test all(supply -> run_cut((a...) -> interpret(alone.procedure, a...; externals = given), alone, supply, arguments...) == expected,
        (given.scale, given))
end

@testset "a cut leaves alone what it does not run" begin
    ask = External(:ask; inputs = (Float64,), outputs = (Float64,))
    f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
    less(n) = n - 1
    positive(n) = n > 0
    first_column(m) = view(m, :, 1)
    agrees(p, arguments...) = (c = cut_at(p, :ask); e = interpret(p, arguments...; externals = (; ask = x -> x / 2));
        all(enter -> isequal(run_cut(enter, c, x -> x / 2, arguments...), e), ((a...) -> interpret(c.procedure, a...), compiled(c.procedure))))
    # The condition of a `while` that has ended is a result, and a call comes after it.
    @test agrees(Procedure(:after; inputs = [:x => Float64, :n => Int], outputs = (:x, :more), types = (; more = Bool),
        body = [While([Call(:more, f(positive), :n)], :more, [Call(:x, ask, :x), Call(:n, f(less), :n)]), Call(:x, ask, :x)]), 8.0, 3)
    # A `while` that asks in its test and in its body, and whose test is read after it.
    big(x) = x > 1
    asking = Procedure(:asking; inputs = [:x => Float64], outputs = (:x, :y, :more), types = (; more = Bool),
        body = [While([Call(:y, ask, :x), Call(:more, f(big), :y)], :more, [Call(:x, ask, :y)])])
    @test length(cut_at(asking, :ask).waits_for) == 2
    @test agrees(asking, 64.0) && agrees(asking, 1.0)
    # An index the body assigns after the call.
    @test agrees(Procedure(:index; inputs = [:x => Float64, :n => Int], outputs = (:x, :i, :last), types = (; i = Int, last = Int),
        body = [Literal(:i, 0), Literal(:last, 0), Repeat(:n, [Assign(:last, :i), Call(:x, ask, :x), Call(:i, f(less), :i)]; index = :i)]), 8.0, 3)
    # One value returned twice.
    @test agrees(Procedure(:twice; inputs = [:x => Float64], outputs = (:x, :x), output_names = (:a, :b), body = [Call(:x, ask, :x)]), 8.0)
    @test_throws "copy has the same type" Procedure(:viewed; inputs = [:m => Matrix{Float64}], outputs = :b,
        body = [Call(:a, f(first_column), :m), Copy(:b, :a)])
end

@testset "a loop whose passes are independent" begin
    M = Matrix{Float64}
    scaled(index) = [ReadSlice(:col, :m, index; dimension = 2), Call(:col, scale, (:col, :factor)),
        ReplaceSlice(:m, :m, index, :col; dimension = 2)]
    p = Procedure(:columns; inputs = [:m => M, :n => Int, :factor => Float64], outputs = :m,
        body = [Repeat(:n, scaled(:j); index = :j, independent = true)])
    m = [1.0 2 3; 4 5 6]
    @test interpret(p, m, 3, 2.0) == compiled(p)(m, 3, 2.0) == compiled(update_in_place(p))(m, 3, 2.0) == 2 .* m
    @test m == [1.0 2 3; 4 5 6]
    @test occursin("repeat n as j, passes independent", sprint(show, MIME"text/plain"(), p))

    # The slices are chosen by data. That they are distinct is a promise,
    # which only the step-by-step run checks.
    q = Procedure(:chosen_columns; inputs = [:m => M, :where => Vector{Int}, :n => Int, :factor => Float64],
        outputs = :m,
        body = [Repeat(:n, [ReadSlice(:k, :where, :j; dimension = 1); scaled(:k)]; index = :j, independent = true)])
    @test interpret(q, m, [3, 1], 2, 2.0) == compiled(q)(m, [3, 1], 2, 2.0) == [2.0 2 6; 8 5 12]
    broken = ArgumentError("two passes of an independent loop touch the same slice")
    @test_throws broken interpret(q, m, [2, 2], 2, 2.0)
    @test compiled(q)(m, [2, 2], 2, 2.0) == [1.0 8 3; 4 20 6]
    # A pass may not read a slice that another pass replaces, whichever runs first.
    r = Procedure(:moved; inputs = [:m => M, :where => Vector{Int}, :n => Int], outputs = :m,
        body = [Repeat(:n, [ReadSlice(:k, :where, :j; dimension = 1), ReadSlice(:col, :m, :k; dimension = 2),
            ReplaceSlice(:m, :m, :j, :col; dimension = 2)]; index = :j, independent = true)])
    @test interpret(r, m, [1, 2, 3], 3) == m
    @test interpret(r, m, [3, 3, 3], 2) == [3.0 3 3; 6 6 6]
    @test_throws broken interpret(r, m, [2, 1, 3], 3)
    @test_throws broken interpret(r, m, [3, 3, 3], 3)
    @test_throws broken interpret(r, m, [1, 1, 3], 3)

    # Any number of passes may add to one slice. None may also read or replace it.
    adding(extra...; add = true) = Procedure(:adding; inputs = [:m => M, :where => Vector{Int}, :v => M, :n => Int],
        outputs = :m,
        body = [Repeat(:n, Step[ReadSlice(:k, :where, :j; dimension = 1), ReadSlice(:col, :v, :j; dimension = 2),
            ReplaceSlice(:m, :m, :k, :col; dimension = 2, add), extra...]; index = :j, independent = true)])
    v = [10.0 20 30; 1 2 3]
    @test interpret(adding(), m, [2, 2, 1], v, 3) == compiled(adding())(m, [2, 2, 1], v, 3) ==
        compiled(update_in_place(adding()))(m, [2, 2, 1], v, 3) == [31.0 32 3; 7 8 6]
    @test m == [1.0 2 3; 4 5 6]
    @test_throws broken interpret(adding(; add = false), m, [2, 2, 1], v, 3)
    read_own, replace_own = ReadSlice(:seen, :m, :k; dimension = 2), ReplaceSlice(:m, :m, :k, :col; dimension = 2)
    @test_throws broken interpret(adding(read_own), m, [2, 2, 1], v, 3)
    @test_throws broken interpret(adding(replace_own), m, [2, 2, 1], v, 3)
    @test interpret(adding(read_own), m, [2, 3, 1], v, 3) == [31.0 12 23; 7 6 8]
    @test_throws broken interpret(adding(ReadSlice(:seen, :m, :j; dimension = 2)), m, [2, 3, 3], v, 3)
    @test occursin("m = m with m[k; dimension 2] += col", sprint(show, MIME"text/plain"(), adding()))
    @test_throws ProcedureError Procedure(:flags; inputs = [:a => Vector{Bool}, :i => Int, :x => Bool], outputs = :a,
        body = [ReplaceSlice(:a, :a, :i, :x; dimension = 1, add = true)])

    refused(body; outputs = :m, inputs = [:m => M, :v => Vector{Float64}, :x => Float64, :n => Int, :factor => Float64,
            :stop => Bool]) =
        @test_throws ProcedureError Procedure(:refused; inputs, outputs, body)
    # A number handed from pass to pass.
    refused([Repeat(:n, [Call(:x, add, (:x, :x))]; independent = true)]; outputs = :x)
    # An array assigned whole, and one read whole.
    refused([Repeat(:n, [Call(:v, scale, (:v, :factor))]; independent = true)]; outputs = :v)
    refused([Repeat(:n, [scaled(:j); Call(:x, total, :m)]; index = :j, independent = true)])
    # The index after the loop, an index the body assigns, a loop that is left early.
    refused([Repeat(:n, scaled(:j); index = :j, independent = true)]; outputs = (:m, :j))
    refused([Repeat(:n, [Literal(:j, 1); scaled(:j)]; index = :j, independent = true)])
    refused([Repeat(:n, scaled(:j); index = :j, independent = true, until = :stop)])
end

# Every shared case for a batch of its argument lists: the steps run once per
# item, and the results are those of the single runs, stacked.
@testset "a batched procedure gives the stacked results of its items" begin
    for case in PROCEDURE_CASES
        p = case.procedure
        single = [interpret(p, list...; externals = CASE_FUNCTIONS) for list in case.arguments]
        # One batch holds the lists whose values have the sizes of the first.
        same = [k for k in eachindex(single) if sizes_of(case.arguments[k]) == sizes_of(case.arguments[1]) &&
            sizes_of(results_of(single[k])) == sizes_of(results_of(single[1]))]
        arguments, expected = batch_arguments(p, case.arguments[same], single[same])
        b = batched(p)
        @test b.inputs[1] === :items && b.output_names == p.output_names
        runs = ((a...) -> interpret(b, a...; externals = CASE_FUNCTIONS), compiled(b; externals = CASE_FUNCTIONS),
            compiled(update_in_place(b); externals = CASE_FUNCTIONS))
        for enter in runs
            kept = deepcopy(arguments)
            result = enter(arguments...)
            @test result == expected
            @test typeof(result) == typeof(expected)
            @test arguments == kept
        end
        for (list, site) in case.failures, enter in runs
            failing = Any[1; [stacked_items([v]) for v in list]; arguments[length(p.inputs)+2:end]]
            @test_throws P.exception(site) enter(failing...)
        end
    end
end

@testset "many items of a cut procedure, each at its own phase" begin
    leapfrog = PROCEDURE_CASES[findfirst(k -> k.procedure.name === :leapfrog, PROCEDURE_CASES)].procedure
    filled = PROCEDURE_CASES[findfirst(k -> k.procedure.name === :filled, PROCEDURE_CASES)].procedure
    c = cut_at(leapfrog, :gradient)
    b = batched(c.procedure; whole = :h)
    @test b.inputs == [:items, :phase_all, :gradient_result_1_all, :gradient_result_2_all, :q_all, :p_all, :h,
        :steps_all, :value_all, :g_all, :gradient_argument_1_all, :pass_all]
    @test b.outputs == [:phase_all, :gradient_argument_1_all, :q_all, :p_all, :value_all, :g_all, :pass_all]
    steps = [0, 1, 7, 3]
    qs = [[0.3, -1.2, 0.7] .* i for i in eachindex(steps)]
    ps = [[1.0, 0.5, -0.25] ./ i for i in eachindex(steps)]
    expected = [interpret(leapfrog, qs[i], ps[i], 0.1, steps[i]; externals = CASE_FUNCTIONS) for i in eachindex(steps)]
    for enter in ((a...) -> interpret(b, a...; externals = CASE_FUNCTIONS), compiled(b; externals = CASE_FUNCTIONS),
            compiled(update_in_place(b); externals = CASE_FUNCTIONS))
        n = length(steps)
        values = Dict{Symbol,Any}(:items => n, :h => 0.1, :phase_all => ones(Int, n), :q_all => stacked_items(qs),
            :p_all => stacked_items(ps), :steps_all => steps, :value_all => zeros(n), :g_all => zeros(3, n),
            :gradient_argument_1_all => zeros(3, n), :pass_all => zeros(Int, n),
            :gradient_result_1_all => zeros(n), :gradient_result_2_all => zeros(3, n))
        rounds = 0
        while true
            returned = enter((values[name] for name in b.inputs)...)
            foreach((name, field) -> values[name] = returned[field], b.outputs, b.output_names)
            all(==(c.finished), values[:phase_all]) && break
            # Between two entries the driver makes the calls of every item that waits.
            value, g = zeros(n), zeros(3, n)
            for i in 1:n
                values[:phase_all][i] == c.finished && continue
                value[i], g[:, i] = CASE_FUNCTIONS.gradient(values[:gradient_argument_1_all][:, i])
            end
            values[:gradient_result_1_all], values[:gradient_result_2_all] = value, g
            rounds += 1
        end
        @test rounds == maximum(steps) + 1
        for i in 1:n
            @test values[:q_all][:, i] == expected[i].q
            @test values[:p_all][:, i] == expected[i].p
            @test values[:value_all][i] == expected[i].value
        end
        @test values[:steps_all] == [0, 1, 7, 3]
    end

    # One order: cut, then batch, then say where storage is reused.
    @test_throws ProcedureError cut_at(batched(leapfrog; whole = :h), :gradient)
    @test_throws ProcedureError batched(update_in_place(filled))
    @test_throws ProcedureError batched(leapfrog; whole = :q)
    @test_throws ProcedureError batched(leapfrog; whole = :missing)
    @test_throws ProcedureError batched(leapfrog; whole = (:q, :p, :h, :steps))
    @test_throws ProcedureError batched(leapfrog; count = :q)
end

@testset "what a target with fixed shapes and status codes reads" begin
    case(name) = PROCEDURE_CASES[findfirst(k -> k.procedure.name === name, PROCEDURE_CASES)].procedure
    # Every failure a procedure can report, numbered in the order of its text.
    failed(name) = ErrorSite(:failure, "the call of `$name` failed")
    @test error_sites(case(:filled)) == [failed(:zero_columns), P.REPEAT_COUNT, failed(:scale_index),
        P.SLICE_RANGE, P.SLICE_AXES, failed(:total), failed(:add)]
    @test error_sites(case(:chosen)) == [P.SWITCH_RANGE, failed(:add), failed(:add)]
    @test error_sites(case(:checked)) == [ErrorSite(:failure, "the step size must be positive")]
    @test sites(Call(:ys, Mapped(External(:f; inputs = (Float64,), outputs = (Float64,)); mapped = (true,)), :xs)) ==
        [P.MAPPED_EMPTY, P.MAPPED_LENGTHS, P.MAPPED_RESULTS, failed(:f)]
    @test isempty(sites(Call(:x, add, (:x, :x))))

    # The state of a `while`: the test assigns `next` and `running` for the body only.
    loop = While([Call(:next, add, (:x, :delta)), Call(:running, under, (:next, :limit))], :running, [Assign(:x, :next)])
    p = Procedure(:stepped; inputs = [:x => Float64, :delta => Float64, :limit => Float64], outputs = :x, body = [loop])
    @test joined(loop, only(liveness(p))) == [:x]
    @test while_state(loop, only(liveness(p))) == ([:x], [:next, :running, :x])

    # Integer names known before the procedure runs.
    p = Procedure(:sized; inputs = [:n => Int, :m => Int, :x => Float64], outputs = (:a, :k),
        types = (; k = Int, a = Matrix{Float64}, b = Vector{Float64}),
        body = [Literal(:k, 3), Reserve(:a; size = (:n, :k)), Repeat(:m, [Assign(:k, :m)]), Reserve(:b; size = (:k,))])
    known = static_names(p, :n)
    @test [k.before for k in known] == [Set([:n]), Set([:n, :k]), Set([:n, :k]), Set([:n])]
    @test only(only(known[3].inner)).before == Set([:n])
    @test last.(unknown_sizes(p, :n)) == [:k]
    @test last.(unknown_sizes(p, ())) == [:n, :k]
    @test_throws ProcedureError static_names(p, :x)
    @test_throws ProcedureError static_names(p, :missing)
    # A target says which results of a call it knows, here those of `twice` for a known argument.
    # A result that is no integer is never one.
    twice, drawn = External(:twice; inputs = (Int,), outputs = (Int, Float64)), External(:drawn; inputs = (Int,), outputs = (Int,))
    p = Procedure(:doubled; inputs = [:n => Int], outputs = (:a, :x), types = (; a = Vector{Float64}),
        body = [Call((:m, :x), twice, :n), Reserve(:a; size = (:m,)), Call(:m, drawn, :m), Call((:m, :x), twice, :m), Reserve(:a; size = (:m,))])
    results(callee, known) = callee === twice ? [only(known), only(known)] : ()
    @test last.(unknown_sizes(p, :n)) == [:m, :m]
    @test last.(unknown_sizes(p, :n; results)) == [:m] && last.(unknown_sizes(p, (); results)) == [:m, :m]
    @test [k.before for k in static_names(p, :n; results)] == [Set([:n]), Set([:n, :m]), Set([:n, :m]), Set([:n]), Set([:n])]
    @test_throws "answers for 3 results of `twice`" static_names(p, :n; results = (callee, known) -> trues(3))
    # A size that an open call takes.
    @test last.(unknown_sizes(case(:filled), ())) == [:n]
    @test isempty(unknown_sizes(case(:filled), :n))
    @test_throws ProcedureError External(:f; inputs = (Float64,), outputs = (Float64,), sizes = 1)
    @test_throws ProcedureError External(:f; inputs = (Int,), outputs = (Float64,), sizes = 2)
end

# The Julia target, with a record of the number each fragment got.
struct Numbered{T} <: StatementTarget
    inner::T
    failures::Vector{Pair{Int,ErrorSite}}
    calls::Vector{Pair{Int,Callee}}
end
for f in (:spelling, :reserved_names, :variable, :temporary, :literal, :shifted, :extent, :within, :at_least,
          :more_than, :at_most, :negated, :successor, :fits, :slice_of, :copied, :placeholder, :block, :assign!,
          :assign_all!, :store!, :branch!, :counted!, :forever!, :leave_unless!)
    @eval P.$f(t::Numbered, arguments...) = P.$f(t.inner, arguments...)
end
P.call_of(t::Numbered, position, callee, arguments, number) =
    (push!(t.calls, number => callee); P.call_of(t.inner, position, callee, arguments, number))
P.check!(t::Numbered, out, condition, site, number) =
    (push!(t.failures, number => site); P.check!(t.inner, out, condition, site, number))
P.choose!(t::Numbered, out, selector, cases, site, number) =
    (push!(t.failures, number => site); P.choose!(t.inner, out, selector, cases, site, number))

@testset "a target gets the number of every failure, and can return it" begin
    status(site, number) = Expr(:return, number)
    for case in PROCEDURE_CASES
        p = case.procedure
        for q in (p, update_in_place(p), batched(p), (cut_at(p, c.name).procedure for c in externals(p)
                if p.name !== :partial)...)
            t = Numbered(P.JuliaTarget(), Pair{Int,ErrorSite}[], Pair{Int,Callee}[])
            statements(t, q)
            all_sites = error_sites(q)
            @test all(((number, site),) -> all_sites[number] == site, t.failures)
            @test all(((number, c),) -> all_sites[number:number+length(sites(c))-1] == sites(c), t.calls)
            # Every number is given once: by a check, or as one of a call's.
            # Only the size of what replaces one entry of a vector needs no check.
            given = [first.(t.failures); [number + k - 1 for (number, c) in t.calls for k in eachindex(sites(c))]]
            @test allunique(given)
            @test all(==(P.SLICE_AXES), all_sites[setdiff(eachindex(all_sites), given)])
        end
        # The same function with a status in place of each exception.
        arguments, body, _ = P.julia_parts(P.JuliaTarget(; fail = status), p)
        f = Core.eval(Module(:ProcedureStatusScope),
            Expr(:function, Expr(:tuple, :callees, arguments...), Expr(:block, body..., Expr(:return, 0))))
        run(a...) = Base.invokelatest(f, callables(p; externals = CASE_FUNCTIONS), a...)
        @test all(a -> run(a...) === 0, case.arguments)
        @test all(((a, site),) -> error_sites(p)[run(a...)] == site, case.failures)
    end
end

@testset "a counted loop up to the largest number of its type" begin
    p = Procedure(:late; inputs = [:x => Float64, :delta => Float64, :n => Int, :from => Int], outputs = :x,
        body = [Repeat(:n, [Call(:x, add, (:x, :delta))]; first = :from)])
    arguments = (0.0, 1.0, typemax(Int), typemax(Int) - 2)
    @test interpret(p, arguments...; externals = CASE_FUNCTIONS) === 3.0
    @test compiled(p; externals = CASE_FUNCTIONS)(arguments...) === 3.0
end

end
