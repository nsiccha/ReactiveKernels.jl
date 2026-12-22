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

    # Another name for the array, read after a write: one copy cannot separate
    # the two, so the array keeps its copy per write, and the reason is given.
    renamed = program((:buf, :other), start, Assign(:other, :buf), repeat_i(fill...))
    q, _ = check(renamed)
    @test isempty(in_place(q)) && isempty(copied(q))
    @test slice_copies(renamed) == slice_copies(q) ==
        [:buf => "`other` is another name for it (`other = buf`) and is read after a write"]
    # Read before the next write, the second name changes nothing.
    q, cost = check(program((:buf, :total), start, repeat_i(fill...), Assign(:other, :buf), Call(:total, total, :other)))
    @test in_place(q) == Set([:buf]) && linear(cost)
    # An updated copy under another name leaves the array it came from alone.
    q, _ = check(program((:buf, :other), start, repeat_i(fill...), Call(:tmp, scaled, (:col, :n)),
        ReplaceSlice(:other, :buf, :n, :col; dimension = 2), write_column(:other, :n, :tmp),
        write_column(:buf, :n, :tmp)))
    @test in_place(q) == Set([:buf, :other]) && copied(q) == [:buf]
    # An array assigned by a plain assignment keeps its copies.
    assigned = program(:buf, start, Assign(:kept, :buf), Assign(:buf, :kept), repeat_i(fill...))
    @test slice_copies(assigned) == [:buf => "`buf = kept` assigns it without a copy"]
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

end
