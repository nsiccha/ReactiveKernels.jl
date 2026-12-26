# Small method forms that the test of every target reads. Include this file
# in a test module that has `using ReactiveKernels.Procedures`.
#
# A case is a procedure, argument lists it runs with, and argument lists it
# fails with. Expected results are not written down: they are what
# `interpret` gives, so a target's test only prints and runs the procedure.
#
# Every callee is an open call. `CASE_FUNCTIONS` holds the Julia function of
# each; another target defines the same few functions in its own language.

const CASE_FUNCTIONS = (;
    add = (x, delta) -> x + delta,
    under = (x, limit) -> x < limit,
    pair = (x, y) -> 10 * x + y,
    scale = (row, factor) -> row .* factor,
    total = row -> sum(row),
    gradient = q -> (-sum(abs2, q) / 2, -q),
    kick = (p, g, h) -> p .+ (h / 2) .* g,
    drift = (q, p, h) -> q .+ h .* p,
    zero_columns = (col, n) -> zeros(length(col), n),
    scale_index = (col, i) -> col .* i,
)

struct ProcedureCase
    procedure::Procedure
    arguments::Vector{Tuple}
    # Arguments => the failure they give.
    failures::Vector{Pair{Tuple,ErrorSite}}
end
ProcedureCase(procedure, arguments; failures = Pair{Tuple,ErrorSite}[]) =
    ProcedureCase(procedure, collect(Tuple, arguments), collect(Pair{Tuple,ErrorSite}, failures))

# The values of several items along a new last axis, as `batched` takes and
# returns them: numbers in a vector, arrays in an array of one more axis.
stacked_items(values) = first(values) isa AbstractArray ?
    cat(values...; dims = ndims(first(values)) + 1) : collect(values)

# The results of one run as a tuple, and the sizes of a tuple of values.
results_of(result) = result isa NamedTuple ? Tuple(result) : (result,)
sizes_of(values) = map(v -> v isa AbstractArray ? size(v) : (), values)

"""
    batch_arguments(procedure, lists, results) -> (arguments, expected)

What `batched(procedure)` takes for the argument lists `lists`, and what it
must return, given the results of the single runs. Arrays to be filled come
as zeros of the right size. So does an array that is returned with another
size than it came with: a batch has one array for both, and the one that came
was a blank that no step read.
"""
function batch_arguments(p::Procedure, lists, results)
    arguments = Any[length(lists)]
    expected = [stacked_items([results_of(r)[k] for r in results]) for k in eachindex(p.outputs)]
    for (k, n) in enumerate(p.inputs)
        stacked = stacked_items([list[k] for list in lists])
        j = findfirst(==(n), p.outputs)
        push!(arguments, j !== nothing && size(stacked) != size(expected[j]) ? zero(expected[j]) : stacked)
    end
    append!(arguments, (zero(e) for (n, e) in zip(p.outputs, expected) if !(n in p.inputs)))
    arguments, length(expected) == 1 ? only(expected) : NamedTuple{Tuple(p.output_names)}(Tuple(expected))
end

const PROCEDURE_CASES = let
    V, M = Vector{Float64}, Matrix{Float64}
    open_call(name, inputs, outputs...) = External(name; inputs, outputs)
    add = open_call(:add, (Float64, Float64), Float64)
    under = open_call(:under, (Float64, Float64), Bool)
    pair = open_call(:pair, (Float64, Float64), Float64)
    scale = open_call(:scale, (V, Float64), V)
    total = open_call(:total, (V,), Float64)
    gradient = open_call(:gradient, (V,), Float64, V)
    kick = open_call(:kick, (V, V, Float64), V)
    drift = open_call(:drift, (V, V, Float64), V)
    zero_columns = External(:zero_columns; inputs = (V, Int), outputs = (M,), sizes = 2)
    scale_index = open_call(:scale_index, (V, Int), V)

    negative = ErrorSite(:argument, "repeat count must be nonnegative")
    none = ErrorSite(:argument, "repeat count must be positive")
    out_of_range = ErrorSite(:argument, "indexed storage index is out of range")
    wrong_axes = ErrorSite(:dimension, "replacement slice axes")
    no_case = ErrorSite(:argument, "switch selector is out of range")
    step = Call(:x, add, (:x, :delta))
    q, p = [0.3, -1.2, 0.7], [1.0, 0.5, -0.25]
    bank = [1.0 2 3; 4 5 6]

    ProcedureCase[
        # A branch inside a counted loop, a parallel assignment, and a count
        # that the body overwrites without changing the number of passes.
        ProcedureCase(Procedure(:swaps; inputs = [:x => Float64, :y => Float64, :count => Int, :take => Bool],
                outputs = :result,
                body = [Repeat(:count, [If(:take, Assign((:x, :y), (:y, :x))), Literal(:count, 0)]; index = :i),
                    Call(:result, pair, (:x, :y))]),
            [(1.0, 2.0, count, take) for count in 0:3 for take in (false, true)];
            failures = [(1.0, 2.0, -1, true) => negative]),
        # A `while` whose test assigns a name that is read with zero passes.
        ProcedureCase(Procedure(:advance; inputs = [:x => Float64, :delta => Float64, :limit => Float64],
                outputs = (:x, :running),
                body = [While([Call(:running, under, (:x, :limit))], :running, [step])]),
            [(x, 0.5, 2.0) for x in (0.0, 2.0, 3.0)]),
        # A loop whose first pass differs, with an arm for no pass at all.
        ProcedureCase(Procedure(:peeled; inputs = [:x => Float64, :delta => Float64, :count => Int], outputs = :x,
                body = peeled_repeat(:count; index = :i, first = [Literal(:count, 0), step], body = [step],
                    finish = [step], empty = [Literal(:x, -1.0)], captured = :captured, positive = :any)),
            [(0.0, 0.5, count) for count in 0:4];
            failures = [(0.0, 0.5, -1) => negative]),
        # The same without a first pass of its own: a number and a vector that only
        # the passes make are read after the last one.
        ProcedureCase(Procedure(:rounds; inputs = [:q => V, :p => V, :h => Float64, :steps => Int], outputs = (:q, :p, :value),
                body = peeled_repeat(:steps; body = [Call(:q, drift, (:q, :p, :h)), Call((:value, :g), gradient, :q),
                        Call(:p, kick, (:p, :g, :h))],
                    finish = [Call(:p, kick, (:p, :g, :h))], empty = [Literal(:value, -1.0)], captured = :captured, positive = :any)),
            [(q, p, 0.1, steps) for steps in (0, 1, 7)];
            failures = [(q, p, 0.1, -1) => negative]),
        # A loop that runs at least once and hands on nothing but what a pass
        # makes, its index among it.
        ProcedureCase(Procedure(:last_pass; inputs = [:q => V, :n => Int], outputs = (:last, :i),
                body = [Repeat(:n, [Call(:last, scale_index, (:q, :i))]; index = :i, at_least_once = true)]),
            [(q, n) for n in (1, 3)];
            failures = [(q, 0) => none]),
        # A zero-based row read, scaled and written back; several results.
        ProcedureCase(Procedure(:rows; inputs = [:bank => M, :level => Int, :factor => Float64],
                outputs = (:bank, :total, :row), output_names = (:bank, :sum, :row),
                body = [ReadSlice(:row, :bank, :level; dimension = 1, origin = 0),
                    Call(:row, scale, (:row, :factor)),
                    ReplaceSlice(:bank, :bank, :level, :row; dimension = 1, origin = 0),
                    Call(:total, total, :row)]),
            [(bank, level, 2.0) for level in (0, 1)];
            failures = [(bank, level, 2.0) => out_of_range for level in (-1, 2)]),
        # A column replaced, and one of the wrong length.
        ProcedureCase(Procedure(:column; inputs = [:m => M, :j => Int, :v => V], outputs = :m,
                body = [ReplaceSlice(:m, :m, :j, :v; dimension = 2)]),
            [(zeros(2, 3), j, [1.0, 2.0]) for j in 1:3];
            failures = [(zeros(2, 3), 1, [1.0, 2.0, 3.0]) => wrong_axes, (zeros(2, 3), 4, [1.0, 2.0]) => out_of_range]),
        # Totals by bin: several passes add to one entry, one column and one
        # row, and to an integer count.
        ProcedureCase(Procedure(:binned;
                inputs = [:sums => V, :columns => M, :rows => M, :hits => Vector{Int}, :bin => Vector{Int}, :values => M,
                    :factor => Float64, :n => Int],
                outputs = (:sums, :columns, :rows, :hits),
                body = [Literal(:one, 1), Repeat(:n, [ReadSlice(:k, :bin, :j; dimension = 1),
                    ReadSlice(:v, :values, :j; dimension = 2), Call(:v, scale, (:v, :factor)), Call(:part, total, :v),
                    ReplaceSlice(:sums, :sums, :k, :part; dimension = 1, add = true),
                    ReplaceSlice(:columns, :columns, :k, :v; dimension = 2, add = true),
                    ReplaceSlice(:rows, :rows, :k, :v; dimension = 1, add = true),
                    ReplaceSlice(:hits, :hits, :k, :one; dimension = 1, add = true)]; index = :j)]),
            [([0.5, 0.0, 1.0], ones(2, 3), zeros(3, 2), [0, 0, 7], bin, [1.0 2 3 4; 5 6 7 8], 2.0, n)
                for bin in ([1, 3, 1, 1], [2, 2, 3, 1]) for n in (0, 1, 4)];
            failures = [(zeros(3), zeros(2, 3), zeros(3, 2), zeros(Int, 3), [1, k], [1.0 2; 3 4], 2.0, 2) => out_of_range
                for k in (0, 4)]),
        # Columns at positions that a vector gives, some of them several times,
        # with passes that count for nothing: two arrays at one position, and one
        # entry at the pass's own number.
        ProcedureCase(Procedure(:stations;
                inputs = [:level => M, :drift => M, :skipped => Vector{Int}, :index => Vector{Int}, :use => Vector{Bool},
                    :values => M, :h => Float64, :n => Int],
                outputs = (:level, :drift, :skipped),
                body = [Repeat(:n, [ReadSlice(:taken, :use, :k; dimension = 1), If(:taken,
                    [ReadSlice(:i, :index, :k; dimension = 1), ReadSlice(:x, :values, :k; dimension = 2),
                        ReadSlice(:l, :level, :i; dimension = 2), ReadSlice(:d, :drift, :i; dimension = 2),
                        Call(:l, kick, (:l, :x, :h)), Call(:l, scale, (:l, :h)), Call(:d, kick, (:d, :l, :h)),
                        ReplaceSlice(:level, :level, :i, :l; dimension = 2), ReplaceSlice(:drift, :drift, :i, :d; dimension = 2)],
                    [Literal(:one, 1), ReplaceSlice(:skipped, :skipped, :k, :one; dimension = 1)])]; index = :k)]),
            [([1.0 2 3; 4 5 6], zeros(2, 3), zeros(Int, 4), index, use, [1.0 2 3 4; 5 6 7 8], 0.5, n)
                for (index, use, n) in (([3, 1, 2, 9], [true, true, true, false], 4), ([2, 2, 1, 2], fill(true, 4), 4),
                    ([2, 2, 1, 2], [true, false, true, true], 4), ([1, 1, 1, 1], fill(false, 4), 4),
                    ([1, 1, 2, 2], fill(true, 4), 3), ([1, 1, 2, 2], fill(true, 4), 0))];
            failures = [([1.0 2 3; 4 5 6], zeros(2, 3), zeros(Int, 2), [1, 4], [true, true], [1.0 2; 3 4], 0.5, 2) => out_of_range]),
        # A column stored at one position from the column at another: a pass needs
        # the one before.
        ProcedureCase(Procedure(:crossed; inputs = [:m => M, :from => Vector{Int}, :to => Vector{Int}, :factor => Float64, :n => Int],
                outputs = :m,
                body = [Repeat(:n, [ReadSlice(:i, :from, :k; dimension = 1), ReadSlice(:j, :to, :k; dimension = 1),
                    ReadSlice(:v, :m, :i; dimension = 2), Call(:v, scale, (:v, :factor)),
                    ReplaceSlice(:m, :m, :j, :v; dimension = 2)]; index = :k)]),
            [(bank, [1, 2, 3], [2, 3, 1], 2.0, n) for n in (0, 3)]),
        # Positions that the loop itself writes.
        ProcedureCase(Procedure(:moving; inputs = [:m => M, :index => Vector{Int}, :factor => Float64, :n => Int],
                outputs = (:m, :index),
                body = [Repeat(:n, [ReadSlice(:i, :index, :k; dimension = 1), ReadSlice(:v, :m, :i; dimension = 2),
                    Call(:v, scale, (:v, :factor)), ReplaceSlice(:m, :m, :i, :v; dimension = 2),
                    ReplaceSlice(:index, :index, :i, :k; dimension = 1)]; index = :k)]),
            [(bank, index, 2.0, 3) for index in ([1, 2, 3], [3, 3, 1])]),
        # A leapfrog trajectory: an open value-and-gradient call inside a loop.
        ProcedureCase(Procedure(:leapfrog; inputs = [:q => V, :p => V, :h => Float64, :steps => Int],
                outputs = (:q, :p, :value),
                body = [Call((:value, :g), gradient, :q),
                    Repeat(:steps, [Call(:p, kick, (:p, :g, :h)), Call(:q, drift, (:q, :p, :h)),
                        Call((:value, :g), gradient, :q), Call(:p, kick, (:p, :g, :h))])]),
            [(q, p, 0.1, steps) for steps in (0, 1, 7)]),
        # A matrix filled column by column, and summed while it is filled.
        ProcedureCase(Procedure(:filled; inputs = [:col => V, :n => Int], outputs = (:buf, :sum),
                body = [Call(:buf, zero_columns, (:col, :n)), Literal(:sum, 0.0),
                    Repeat(:n, [Call(:tmp, scale_index, (:col, :i)),
                        ReplaceSlice(:buf, :buf, :i, :tmp; dimension = 2),
                        Call(:part, total, :tmp), Call(:sum, add, (:sum, :part))]; index = :i)]),
            [([1.0, 2.0, 3.0, 4.0], n) for n in (0, 1, 5)]),
        # A reserved name carried by a loop and read only where it was written.
        ProcedureCase(Procedure(:reserved; inputs = [:q => V, :h => Float64, :n => Int], outputs = :q,
                body = [Reserve(:last; like = :q), Literal(:found, false),
                    Repeat(:n, [Call(:last, scale, (:q, :h)), Literal(:found, true)]),
                    If(:found, Assign(:q, :last))]),
            [(q, 0.5, n) for n in (0, 1, 3)]),
        # One of three blocks chosen by number; the second is empty.
        ProcedureCase(Procedure(:chosen; inputs = [:k => Int, :x => Float64, :delta => Float64], outputs = :x,
                body = [Switch(:k, [[Literal(:x, 1.0)], Step[], [step, step]])]),
            [(k, 5.0, 0.5) for k in 1:3];
            failures = [(k, 5.0, 0.5) => no_case for k in (0, 4)]),
        # A counted loop that starts at a given pass, stops in the pass where
        # `stop` comes to hold, and says which pass to continue with.
        ProcedureCase(Procedure(:partial;
                inputs = [:x => Float64, :delta => Float64, :limit => Float64, :n => Int, :from => Int, :stop => Bool],
                outputs = (:x, :next, :stop),
                body = [Repeat(:n, [step, Call(:stop, under, (:limit, :x))]; first = :from, until = :stop, next = :next)]),
            [(0.0, 1.0, 2.5, 5, 1, false), (0.0, 1.0, 9.0, 5, 1, false), (0.0, 1.0, 9.0, 5, 4, false),
                (0.0, 1.0, 9.0, 5, 6, false), (0.0, 1.0, 9.0, 5, 2, true), (0.0, 1.0, 2.5, 0, 1, false)];
            failures = [(0.0, 1.0, 9.0, -1, 1, false) => negative]),
        # A value kept between passes and seldom made anew: an arm that JAX runs
        # only where some lane takes it, with an `else` and without one.
        ProcedureCase(Procedure(:refreshed;
                inputs = [:q => V, :p => V, :kept => V, :h => Float64, :changed => Vector{Bool}, :n => Int],
                outputs = (:q, :p, :kept),
                body = [Repeat(:n, [ReadSlice(:now, :changed, :k; dimension = 1),
                    If(:now, Call(:kept, scale, (:q, :h)); mark = :seldom), Call(:p, kick, (:p, :kept, :h)),
                    If(:now, Call(:q, drift, (:q, :p, :h)), Call(:q, scale, (:q, :h)); mark = :seldom)]; index = :k)]),
            [(q, p, zeros(3), 0.5, changed, n) for changed in ([false, true, false], [true, true, true], fill(false, 3))
                for n in (0, 3)]),
        # A branch that only saves work: nobody reads `joined` where `join` is
        # false, so a target may compute it always.
        ProcedureCase(Procedure(:joined; inputs = [:q => V, :p => V, :h => Float64, :joins => Vector{Bool}, :n => Int], outputs = (:q, :p),
                body = [Assign(:joined, :p), Repeat(:n, [ReadSlice(:join, :joins, :k; dimension = 1),
                    If(:join, Call(:joined, drift, (:q, :p, :h)); mark = :only_saves_work),
                    If(:join, Assign(:q, :joined)), Call(:p, kick, (:p, :q, :h))]; index = :k)]),
            [(q, p, 0.5, joins, n) for joins in ([false, true, false], fill(true, 3), fill(false, 3)) for n in (0, 3)]),
        # A check written by the author of the method.
        ProcedureCase(Procedure(:checked; inputs = [:ok => Bool, :x => Float64], outputs = :x,
                body = [Check(:ok, ErrorSite(:failure, "the step size must be positive"))]),
            [(true, 1.0)];
            failures = [(false, 1.0) => ErrorSite(:failure, "the step size must be positive")]),
    ]
end

# --- the shared cases under each order of transforms --------------------------------
#
# A transform takes a procedure and returns a procedure, so a transformed case
# is a case like any other: a procedure, argument lists, and the results that
# `interpret` gives. A target's test needs no driver of its own. For a cut
# procedure every entry of a driven run is one argument list; for a batched
# one, every group of lists of the same sizes is one.

struct Derived
    procedure::Procedure
    arguments::Vector{Tuple}
    expected::Vector{Any}
    # The call it was last cut at.
    cut::Union{Nothing,Symbol}
end
Derived(procedure, arguments, expected) = Derived(procedure, arguments, expected, nothing)

# A result that the reference holds as reserved and never written may be
# anything on a target.
same_value(result, expected) = expected isa Reserved || (result == expected && typeof(result) == typeof(expected))
same_results(result, expected) = (result isa NamedTuple) == (expected isa NamedTuple) &&
    length(results_of(result)) == length(results_of(expected)) &&
    all(map(same_value, results_of(result), results_of(expected)))

# Each returns the derived cases and how many procedures the transform refused.
# The results are held against the case before the transform as they are made.
function transformed(::Val{:in_place}, d::Derived)
    q = update_in_place(d.procedure)
    for (arguments, expected) in zip(d.arguments, d.expected)
        interpret(q, arguments...; externals = CASE_FUNCTIONS) == expected ||
            error("`$(q.name)` updated in place gives other results")
    end
    [Derived(q, d.arguments, d.expected)], 0
end

function transformed(::Val{:together}, d::Derived)
    q = try
        run_together(d.procedure)
    catch e
        e isa ProcedureError || rethrow()
        return Derived[], 1
    end
    for (arguments, expected) in zip(d.arguments, d.expected)
        interpret(q, arguments...; externals = CASE_FUNCTIONS) == expected ||
            error("`$(q.name)` with loops run together gives other results")
    end
    [Derived(q, d.arguments, d.expected)], 0
end

function transformed(::Val{:cut}, d::Derived)
    out, refused = Derived[], 0
    # A second cut has a phase of its own beside the first one's. Two calls are cut
    # in one order only.
    phase = d.cut === nothing ? :phase : :second_phase
    for callee in externals(d.procedure)
        d.cut === nothing || callee.name > d.cut || continue
        c = try
            cut_at(d.procedure, callee.name; phase)
        catch e
            e isa ProcedureError || rethrow()
            refused += 1
            continue
        end
        entries, returned = Tuple[], Any[]
        enter = function (given...)
            # A reserved value that comes back is passed on as a blank of its type.
            arguments = map((n, a) -> a isa Reserved ? blank_value(type_of(c.procedure, n)) : a,
                Tuple(c.procedure.inputs), given)
            result = interpret(c.procedure, arguments...; externals = CASE_FUNCTIONS)
            push!(entries, arguments)
            push!(returned, result)
            result
        end
        for (arguments, expected) in zip(d.arguments, d.expected)
            run_cut(enter, c, CASE_FUNCTIONS[callee.name], arguments...) == expected ||
                error("`$(c.procedure.name)` driven to its end gives other results")
        end
        push!(out, Derived(c.procedure, entries, returned, callee.name))
    end
    out, refused
end

function transformed(::Val{:batched}, d::Derived)
    b = try
        batched(d.procedure)
    catch e
        e isa ProcedureError || rethrow()
        return Derived[], 1
    end
    # Runs that return a reserved value have nothing to stack there.
    sizes = Any[any(v -> v isa Reserved, results_of(r)) ? nothing : (sizes_of(a), sizes_of(results_of(r)))
        for (a, r) in zip(d.arguments, d.expected)]
    lists, results = Tuple[], Any[]
    for group in unique(sizes)
        group === nothing && continue
        members = findall(==(group), sizes)
        arguments, expected = batch_arguments(d.procedure, d.arguments[members], d.expected[members])
        interpret(b, arguments...; externals = CASE_FUNCTIONS) == expected ||
            error("`$(b.name)` gives other results than its items")
        push!(lists, Tuple(arguments))
        push!(results, expected)
    end
    [Derived(b, lists, results)], 0
end

"""
    TRANSFORM_ORDERS

The orders of transforms that the table of every target has a row for. The
one order that is meant is cut, then together, then batched, then in place. Two
cuts stand for a method that is cut at one call and later at another; one
`cut_at` with both names does it at once. The last rows are orders that are
refused wherever they would matter.
"""
const TRANSFORM_ORDERS = [Symbol[], [:in_place], [:cut], [:cut, :in_place], [:cut, :cut], [:batched], [:batched, :in_place],
    [:cut, :batched], [:cut, :batched, :in_place], [:together], [:together, :in_place], [:cut, :together, :in_place],
    [:together, :batched, :in_place], [:cut, :together, :batched, :in_place],
    [:cut, :cut, :together, :batched, :in_place],
    [:in_place, :cut], [:in_place, :together], [:in_place, :batched], [:batched, :cut]]

"""
    derived_cases(order) -> (cases, refused)

The shared cases after the transforms of `order`, and how many procedures a
transform of the order refused.
"""
function derived_cases(order)
    cases = [Derived(c.procedure, c.arguments,
        Any[interpret(c.procedure, a...; externals = CASE_FUNCTIONS) for a in c.arguments]) for c in PROCEDURE_CASES]
    refused = 0
    for transform in order
        next = Derived[]
        for d in cases
            made, n = transformed(Val(transform), d)
            append!(next, made)
            refused += n
        end
        cases = next
    end
    cases, refused
end

"""
    checked_by(run) -> check

The check of a target that prints and runs one procedure at a time.
`run(procedure)` returns a function of the procedure's arguments, or throws a
`ProcedureError` when the target does not print the procedure.
"""
checked_by(run) = cases -> map(cases) do d
    f = try
        run(d.procedure)
    catch e
        e isa ProcedureError || rethrow()
        return nothing
    end
    count(k -> !same_results(f(d.arguments[k]...), d.expected[k]), eachindex(d.arguments))
end

order_name(order) = isempty(order) ? "none" : join(replace.(string.(order), "_" => " "), ", ")

"""
    transform_table(targets; orders = TRANSFORM_ORDERS) -> rows

The table of transform orders by target, as rows of cells. `targets` are
`name => check` pairs. `check(cases)` is called once, with the derived cases
of all orders, so that a target can print and build them together. It returns
one entry per case: the number of its runs that do not give the reference
results (compare with `same_results`), or `nothing` when the target does not
print the procedure. `orders` names the rows to make.
"""
function transform_table(targets; orders = TRANSFORM_ORDERS)
    derived = [derived_cases(order) for order in orders]
    cases = reduce(vcat, first.(derived))
    verdicts = [check(cases) for (_, check) in targets]
    rows = [["order of transforms", "procedures", "refused", "runs", first.(targets)...]]
    offset = 0
    for (order, (made, refused)) in zip(orders, derived)
        range = offset+1:offset+length(made)
        offset += length(made)
        cells = map(verdicts) do verdict
            differing = sum(v -> something(v, 0), verdict[range]; init = 0)
            unprinted = count(isnothing, verdict[range])
            isempty(made) ? "-" : differing > 0 ? "$differing runs differ" :
                unprinted > 0 ? "same, $unprinted not printed" : "same"
        end
        push!(rows, [order_name(order),
            string(length(made)), string(refused), string(sum(d -> length(d.arguments), made; init = 0)), cells...])
    end
    rows
end

# The table as text, and back: at least two spaces stand between two cells.
function table_text(rows)
    widths = [maximum(length(row[k]) for row in rows) for k in eachindex(rows[1])]
    join((rstrip(join((rpad(cell, w) for (cell, w) in zip(row, widths)), "  ")) for row in rows), "\n") * "\n"
end
table_rows(text) = [String.(split(line, r"  +")) for line in split(chomp(text), "\n")]

"""
    table_columns(names) -> rows

The rows of the committed `procedure_table.txt` with the columns of the
targets `names` only. The test of a target compares its own columns with what
`transform_table` gives, so each target is built and run in one place.
"""
function table_columns(names)
    rows = table_rows(read(joinpath(@__DIR__, "procedure_table.txt"), String))
    # A name without a column gives an empty one, which no table equals.
    kept = Any[1:4; [findfirst(==(name), rows[1]) for name in names]]
    [[k === nothing ? "" : row[k] for k in kept] for row in rows]
end

"""
    same_table(targets; orders = TRANSFORM_ORDERS) -> Bool

Whether the table of `targets` is the committed one. Prints the new one if it
is not. A target that is slow to build runs some `orders` only; the table says
`not run` for its others.
"""
function same_table(targets; orders = TRANSFORM_ORDERS)
    rows = transform_table(targets; orders)
    head, committed... = table_columns(first.(targets))
    run = order_name.(orders)
    same = rows == [[head]; filter(row -> row[1] in run, committed)] &&
        all(row -> row[1] in run || all(==("not run"), row[5:end]), committed)
    same || print("These columns of the table are now:\n", table_text(rows))
    same
end
