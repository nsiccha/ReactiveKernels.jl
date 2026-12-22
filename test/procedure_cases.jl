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
as zeros of the right size.
"""
function batch_arguments(p::Procedure, lists, results)
    arguments = Any[length(lists)]
    append!(arguments, (stacked_items([list[k] for list in lists]) for k in eachindex(p.inputs)))
    expected = [stacked_items([results_of(r)[k] for r in results]) for k in eachindex(p.outputs)]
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
    zero_columns = open_call(:zero_columns, (V, Int), M)
    scale_index = open_call(:scale_index, (V, Int), V)

    negative = ErrorSite(:argument, "repeat count must be nonnegative")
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
        # A check written by the author of the method.
        ProcedureCase(Procedure(:checked; inputs = [:ok => Bool, :x => Float64], outputs = :x,
                body = [Check(:ok, ErrorSite(:failure, "the step size must be positive"))]),
            [(true, 1.0)];
            failures = [(false, 1.0) => ErrorSite(:failure, "the step size must be positive")]),
    ]
end
