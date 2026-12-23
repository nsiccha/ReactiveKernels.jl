module ProcedureTableTests

# Every function made here runs a few times on tiny values, so building it is the cost.
Base.Experimental.@optlevel 0

# One table: each order of transforms against each target. The text in
# `procedure_table.txt` is what holds today, and this test fails when a cell
# changes. A cell is `same` when the target, for every shared case under that
# order, gives the results of the step-by-step reference.
#
# The column `jax` needs a Python with JAX (`RK_JAX_PYTHON`). Without one the
# other columns are compared.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresJAX
using Test

include("procedure_cases.jl")
include("procedure_jax_runs.jl")

function julia_run(p)
    f = Core.eval(Module(:ProcedureTableScope), julia_function(p))
    fs = callables(p; externals = CASE_FUNCTIONS)
    (arguments...) -> Base.invokelatest(f, fs, arguments...)
end

# JAX has one shape for a value on every path, so an array that a cut
# procedure hands on has its size from the first entry on, where the shared
# cases pass an array of size zero until something writes it. `sized_runs` gives an
# axis without entries the length that the same name has where the counts are
# the same, or anywhere if nothing writes it there. The counts are the integer
# inputs that the procedure does not return, in a batch those of all items; the
# number of items is not one of them, since every array has an axis of that length.
function sized_runs(d::Derived)
    p = d.procedure
    counts = [n for n in p.inputs if type_of(p, n) <: Union{Integer,Vector{<:Integer}} && !(n in p.outputs) && n !== :items]
    keys = [[a for (n, a) in zip(p.inputs, list) if n in counts] for list in d.arguments]
    seen(name, runs) = mapreduce((a, b) -> max.(a, b), runs) do k
        found = [size(v) for (n, v) in [collect(zip(p.inputs, d.arguments[k])); collect(zip(p.outputs, results_of(d.expected[k])))]
            if n === name && v isa Array]
        isempty(found) ? ntuple(_ -> 0, ndims(type_of(p, name))) : reduce((a, b) -> max.(a, b), found)
    end
    function sized(name, value, k)
        value isa Array && 0 in size(value) || return value
        lengths = seen(name, findall(==(keys[k]), keys))
        # The last axis of a batch has its length also where nothing is written.
        own = :items in p.inputs ? lengths[1:end-1] : lengths
        all(iszero, own) && (lengths = seen(name, eachindex(keys)))
        zeros(eltype(value), map((have, want) -> have == 0 ? want : have, size(value), lengths))
    end
    arguments = [Tuple(sized(n, v, k) for (n, v) in zip(p.inputs, list)) for (k, list) in enumerate(d.arguments)]
    arguments, [[sized(n, v, k) for (n, v) in zip(p.outputs, results_of(r))] for (k, r) in enumerate(d.expected)]
end

# Every run under `jax.jit`, compiled once for each function,
# choice of static inputs and shapes. A run is the same when no check fails and
# every result has the element type, the shape and, to 1e-12, the entries of the
# reference; `None` stands for a result that may be anything. Prints the numbers
# of the runs that are not.
const TABLE_DRIVER = raw"""
import sys

compiled = {}


def checked(function, callees, static, args):
    fixed = {i: int(args[i]) for i in static}
    key = (function, tuple(fixed.items()))
    if key not in compiled:
        def traced(*moving):
            moving = iter(moving)
            return function(callees, *(fixed[i] if i in fixed else next(moving) for i in range(len(args))))
        # What `batched` makes returns its error value itself.
        compiled[key] = jax.jit(traced if function in RETURNS_ERROR else checkify.checkify(traced))
    return compiled[key](*(a for i, a in enumerate(args) if i not in fixed))


def difference(got, expected):
    got = got if isinstance(got, tuple) else (got,)
    for k, (g, e) in enumerate(zip(got, expected, strict=True)):
        if e is not None:
            g = np.asarray(g)
            if g.dtype != e.dtype or g.shape != e.shape or not np.allclose(g, e, rtol=1e-12, atol=0, equal_nan=True):
                return f"result {k} is {g.dtype}{g.shape} {g.tolist()}, not {e.dtype}{e.shape} {e.tolist()}"


differing = []
for number, (function, callees, static, args, expected) in enumerate(RUNS):
    try:
        error, got = checked(function, callees, static, args)
        found = error.get() or difference(got, expected)
    except Exception as e:
        found = type(e).__name__ + ": " + str(e)
    if found:
        differing.append(number + 1)
        print(function.__name__, "run", number + 1, found[:400], file=sys.stderr)
print(*differing)
"""

# The check of JAX. Transforms that JAX does not see (where storage is
# reused) give the same text, and a text runs once with the same arguments.
function jax_check(cases)
    functions, runs, returning = Dict{String,Int}(), Dict{String,Int}(), Set{String}()
    source, calls = IOBuffer(), String[]
    numbers = map(cases) do d
        p = d.procedure
        text, _, returns_error = try
            ReactiveKernels.ProceduresJAX.printed_function(p; name = :procedure)
        catch e
            e isa ProcedureError || rethrow()
            return nothing
        end
        k = get!(functions, text) do
            print(source, replace(text, "def procedure(" => "def procedure_$(length(functions) + 1)("; count = 1), "\n\n")
            length(functions) + 1
        end
        returns_error && push!(returning, "procedure_$k")
        static = jax_static(p)
        map(sized_runs(d)...) do arguments, expected
            call = string("(procedure_", k, ", ", py_tuple(passed.(callees(p))), ", ",
                py_tuple([i - 1 for (i, n) in enumerate(p.inputs) if n in static]), ", ", py_tuple(py.(arguments)), ", ",
                py_tuple([v isa Reserved ? "None" : py(v) for v in expected]), ")")
            get!(() -> (push!(calls, call); length(calls)), runs, call)
        end
    end
    differing = Set(parse.(Int, split(run_python(String(take!(source)),
        "RETURNS_ERROR = {", join(sort!(collect(returning)), ", "), "}\nRUNS = [\n    ", join(calls, ",\n    "), "]\n", TABLE_DRIVER))))
    map(k -> k === nothing ? nothing : count(in(differing), k), numbers)
end

# The table without its last column.
function without_last(table)
    lines = split(chomp(table), "\n")
    from = findlast(" ", lines[1])[1]
    join((rstrip(first(line, from)) for line in lines), "\n") * "\n"
end

@testset "the table of transform orders by target" begin
    targets = Pair["julia" => checked_by(julia_run)]
    python_available() ? push!(targets, "jax" => jax_check) :
        @info "RK_JAX_PYTHON names no Python with JAX: the table is compared without its column `jax`"
    table = transform_table(targets)
    path = joinpath(@__DIR__, "procedure_table.txt")
    expected = isfile(path) ? read(path, String) : ""
    python_available() || (expected = without_last(expected))
    table == expected || print("The table is now:\n", table)
    @test table == expected
end

end
