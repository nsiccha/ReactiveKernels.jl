# Where a prepared program's time goes: statement scopes in compiled programs
# and a profile of the value and its gradient that attributes time to them.
#
# Every program RK compiles (`_compile`, codegen.jl) runs each statement that
# assigns a value inside a source scope named `rk:<name>`, `<name>` being the
# assigned local without its generated numbering (`mu`, `_ppl_lik_y_resp`,
# `plate_heavy` for a plate cell's `heavy`). A scope is the lowered form Julia
# gives a macro expansion: `Expr(:meta, :push_loc, file)` before the statement
# and `Expr(:meta, :pop_loc)` after it. It is debug information only, so the
# compiled code is the same. Julia 1.14 reads the name from the generated
# line node instead (see `_generated_scope_lines` below). The whole body runs
# in a scope `rk:(other statements)`, so code between statements (loop control,
# branch conditions, calls whose result is not assigned) has a name too.
# A plate loop compiled as a function of its own names the values its cells
# compute, and its call names the array it fills (`_shared_names`).
# Julia keeps scopes through inlining, so the frames of a sample in a plate
# loop, a cell kernel or an inlined record name the statement the sample ran.
# When the profiler resolves Enzyme's reverse code to those locations,
# `ad_cost_profile` can split the fused gradient by statement.
#
# Every scope opens at line 1 (`_SOURCE_SCOPE_LINE`). Through Julia 1.13
# this uses a fileless line node
# right after `push_loc`, which Julia's lowering reads as the line of the scope
# itself ("(line n) after push_loc just updates the line for the new file",
# `julia-syntax.scm`), and the same node right after `pop_loc`, which gives the
# enclosing scope's code its line back. Without them a scope had line 0 (-1
# from Julia 1.12), and two readers lost it (snag `ad-derivative-re-ad950539`):
#
# - Enzyme's report of a derivative keeps only frames with `line > 0`
#   (`source_frames` of `Enzyme.derivative_report`), so its findings in RK's
#   generated code named no statement, only the RuntimeGeneratedFunctions body
#   around them, and Enzyme merged the calls of one function in different
#   statements into one finding.
# - Native debug info keeps the previous location for a location of line 0:
#   on Julia 1.10, code of the body (not of an inlined call) after a block's
#   first statement read as that statement's; from Julia 1.12, code between
#   two statements read as the first's.
#
# With the line nodes, the frames of a call in statement `mu` read
# `macro expansion @ rk:mu:1` within `macro expansion @ rk:(other statements):1`,
# one frame per scope, on Julia 1.10, 1.12 and 1.13 (a line node with a file
# would instead nest a frame inside the scope's own, and leave its line-0 frame
# around the statements after it). They are debug information only: the
# compiled code, its derivative and their values are the same.
#
# Readers of a compiled program's source (`_program_expression`) get it without
# the scopes: displays, the JAX emitter and the AD slot analysis see what they
# saw before the scopes existed.

# A label only says which statement a sample or a message belongs to, so it stays
# short. Julia stores it as a file name, and registered GPUCompiler 2.33.0 to 2.33.3
# cannot compile code with a file name of 256 bytes or more (`isfile` throws
# ENAMETOOLONG; repaired on Enzyme's dogfood line). Cut only at a UTF-8 character
# boundary.
const _SOURCE_SCOPE_BYTES = 240
function _source_scope(name::AbstractString)
    budget = _SOURCE_SCOPE_BYTES - ncodeunits(_SOURCE_MARKER_PREFIX)
    if ncodeunits(name) > budget
        # Profiles group samples by name. Distinguish long labels that start alike.
        suffix = "…#" * bytes2hex(SHA.sha256(name)[1:8])
        stop = thisind(name, budget - ncodeunits(suffix) + 1)
        name = SubString(name, 1, prevind(name, stop)) * suffix
    end
    Expr(:meta, :push_loc, Symbol(_SOURCE_MARKER_PREFIX, name))
end

const _SOURCE_SCOPE_END = Expr(:meta, :pop_loc)
# The line node after a scope's `push_loc` and after its `pop_loc` (see above).
const _SOURCE_SCOPE_LINE_NODE = LineNumberNode(_SOURCE_SCOPE_LINE, nothing)

_is_source_scope(x) = x isa Expr && x.head === :meta && length(x.args) == 2 &&
    x.args[1] === :push_loc && x.args[2] isa Symbol &&
    startswith(String(x.args[2]), _SOURCE_MARKER_PREFIX)
_is_named_scope_line(x) = VERSION >= v"1.14-" && x isa LineNumberNode && x.line == _SOURCE_SCOPE_LINE &&
    x.file isa Symbol && startswith(String(x.file), _SOURCE_MARKER_PREFIX)
_is_scope_line(x) = x == _SOURCE_SCOPE_LINE_NODE || _is_named_scope_line(x)
_is_scope_end(x) = x isa Expr && x.head === :meta && length(x.args) == 1 &&
    x.args[1] === :pop_loc

# The items that open a scope named `name`, and those that close it.
_source_scope_open(name::AbstractString) = (_source_scope(name), _SOURCE_SCOPE_LINE_NODE)
const _SOURCE_SCOPE_CLOSE = (_SOURCE_SCOPE_END, _SOURCE_SCOPE_LINE_NODE)

# The statement a scope opened at `args[index]` wraps and the index after the
# scope's close, or `nothing` when no scope opens there. A scope written before
# its line nodes existed (`push_loc`, statement, `pop_loc`) is read as well.
function _scoped_statement(args, index::Int)
    _is_source_scope(args[index]) || return nothing
    statement = index + 1
    statement <= length(args) && _is_scope_line(args[statement]) && (statement += 1)
    statement + 1 <= length(args) && _is_scope_end(args[statement + 1]) || return nothing
    after = statement + 2
    after <= length(args) && _is_scope_line(args[after]) && (after += 1)
    (args[statement], after)
end

# The name a scope shows for an assigned local: generated numbering and the
# leading `#`s of a generated name dropped. The array a plate loop fills shows
# none in the loop (`_shared_names`): the statement that calls the loop names it.
const _UNSCOPED_RESULT = "(result)"
function _source_marker_label(name::Symbol)
    text = lstrip(replace(String(name), r"#\d+" => ""), '#')
    isempty(text) || text == _UNSCOPED_RESULT ? nothing : String(text)
end

# Heads of statements that assign: `=` and Julia's updating forms.
const _SOURCE_MARKER_ASSIGNMENTS = (:(=), :.=, :+=, :-=, :*=, :/=, :.+=, :.-=,
    :.*=, :./=, :^=, :÷=, :%=, :|=, :&=, :⊻=, :<<=, :>>=, :>>>=, :\=)

function _source_marker_name(lhs)
    lhs isa Symbol && return _source_marker_label(lhs)
    lhs isa Expr || return nothing
    lhs.head in (:(::), :ref, :.) && return _source_marker_name(lhs.args[1])
    if lhs.head === :tuple
        names = String[]
        for arg in lhs.args
            name = _source_marker_name(arg)
            name === nothing || push!(names, name)
        end
        return isempty(names) ? nothing : join(names, ", ")
    end
    nothing
end

# The scope name of a block statement, or `nothing` for a statement that
# assigns nothing (it runs in the enclosing scope). A call of a plate loop that
# fills an array assigns that array.
function _statement_marker_name(statement)
    statement isa Expr || return nothing
    head = statement.head
    head === :call && first(statement.args) isa _PlateCall &&
        return _plate_call_label(first(statement.args), @view statement.args[2:end])
    head in (:local, :global) && length(statement.args) == 1 &&
        return _statement_marker_name(statement.args[1])
    head in _SOURCE_MARKER_ASSIGNMENTS && length(statement.args) == 2 &&
        return _source_marker_name(statement.args[1])
    nothing
end

# The program with statement scopes. Idempotent: scopes already present are
# removed first.
function _source_markers(ast::Expr)
    ast = _strip_source_markers(ast)
    ast.head in (:function, :->) && length(ast.args) == 2 || return ast
    body = _insert_source_markers(ast.args[2], true)
    # Julia's own generated-function body has this shape: the scope, then a
    # return of the body, so the body's value is unchanged.
    Expr(ast.head, ast.args[1], Expr(:block, _source_scope_open(_SOURCE_MARKER_PROGRAM)...,
        Expr(:return, body), _SOURCE_SCOPE_END))
end

# `value` says whether the expression's value is used. A block whose value is
# used keeps its last statement unwrapped (a scope's end would replace the
# block's value); a statement before the last, a loop body and the branches of
# an `if` whose value is not used are statements whose value is discarded.
_insert_source_markers(x, value::Bool = true) = x
function _insert_source_markers(ex::Expr, value::Bool = true)
    head = ex.head
    head in (:quote, :inert, :meta, :line) && return ex
    mark(x) = _insert_source_markers(x, true)
    # Binding lists, iteration specifications and signatures are not
    # statement blocks.
    if head === :let && length(ex.args) == 2
        return Expr(:let, ex.args[1], _insert_source_markers(ex.args[2], value))
    elseif head in (:for, :while) && length(ex.args) == 2
        # A loop's body has no value; a `for` loop's iteration specification
        # is a block of assignments that must stay as it is.
        return Expr(head, head === :for ? ex.args[1] : mark(ex.args[1]),
                    _insert_source_markers(ex.args[2], false))
    elseif head in (:if, :elseif) && length(ex.args) in (2, 3)
        # An arm can be the statement itself, such as a guarded plate loop's call.
        bare(arm) = !value && !Meta.isexpr(arm, :block) && _statement_marker_name(arm) !== nothing
        return Expr(head, mark(ex.args[1]),
                    Any[_insert_source_markers(bare(arm) ? Expr(:block, arm) : arm, value)
                        for arm in ex.args[2:end]]...)
    elseif head in (:function, :->) && length(ex.args) == 2
        return Expr(head, ex.args[1], mark(ex.args[2]))
    elseif head === :macrocall
        return Expr(:macrocall, ex.args[1:min(end, 2)]...,
                    Any[_insert_source_markers(arg, value) for arg in ex.args[3:end]]...)
    elseif head in _SOURCE_MARKER_ASSIGNMENTS && length(ex.args) == 2
        return Expr(head, ex.args[1], mark(ex.args[2]))
    elseif head === :block
        last_value = findlast(arg -> !(arg isa LineNumberNode), ex.args)
        args = Any[]
        for (index, statement) in enumerate(ex.args)
            used = value && index === last_value
            marked = _insert_source_markers(statement, used)
            name = used ? nothing : _statement_marker_name(statement)
            if name === nothing
                push!(args, marked)
            else
                push!(args, _source_scope_open(name)..., marked, _SOURCE_SCOPE_CLOSE...)
            end
        end
        return Expr(:block, args...)
    end
    Expr(head, Any[mark(arg) for arg in ex.args]...)
end

# JuliaLowering ignores push_loc and pop_loc on 1.14. In the Expr returned by
# RuntimeGeneratedFunctions, a line node with a file names the operation.
# Render the scopes while they still surround their exact statement. Keep
# the metas too: the generated function cache ignores line nodes when hashing
# a body, and _strip_source_markers needs the boundaries to recover the source.
@static if VERSION < v"1.14-"
    _generated_scope_lines(ast) = ast
else
    function _generated_scope_lines(ex, enclosing = _SOURCE_PROGRAM_LINE)
        ex isa Expr && !(ex.head in (:quote, :inert, :meta, :line)) || return ex
        if ex.head !== :block
            # Leave binding lists, iteration specifications and signatures alone.
            if ex.head in (:let, :for, :function, :->) && length(ex.args) == 2
                return Expr(ex.head, ex.args[1], _generated_scope_lines(ex.args[2], enclosing))
            end
            return Expr(ex.head, Any[_generated_scope_lines(a, enclosing) for a in ex.args]...)
        end
        args = Any[]
        index = 1
        while index <= length(ex.args)
            node = ex.args[index]
            scoped = _scoped_statement(ex.args, index)
            if scoped === nothing
                push!(args, _generated_scope_lines(node, enclosing))
                # Preserve an original source line for readers. Resume the
                # enclosing scope for e.g. loop control and the block value.
                node isa LineNumberNode && push!(args, enclosing)
                index += 1
            else
                location = LineNumberNode(_SOURCE_SCOPE_LINE, node.args[2])
                push!(args, node, location, _generated_scope_lines(first(scoped), location),
                      _SOURCE_SCOPE_END)
                # Only the program's outer return has no following line.
                _is_scope_line(ex.args[last(scoped) - 1]) && push!(args, enclosing)
                index = last(scoped)
            end
        end
        Expr(:block, args...)
    end
end

_strip_source_markers(x) = x
function _strip_source_markers(ex::Expr)
    ex.head === :quote && return ex
    _has_source_markers(ex) || return ex
    # The program scope `_source_markers` wraps a function body in.
    if ex.head in (:function, :->) && length(ex.args) == 2
        body = ex.args[2]
        scoped = body isa Expr && body.head === :block && !isempty(body.args) ?
            _scoped_statement(body.args, 1) : nothing
        if scoped !== nothing && last(scoped) == length(body.args) + 1
            returned = first(scoped)
            returned isa Expr && returned.head === :return && length(returned.args) == 1 &&
                return Expr(ex.head, ex.args[1], _strip_source_markers(returned.args[1]))
        end
    end
    if ex.head === :block
        args = Any[]
        index = 1
        while index <= length(ex.args)
            scoped = _scoped_statement(ex.args, index)
            if scoped === nothing
                push!(args, _strip_source_markers(ex.args[index]))
                if ex.args[index] isa LineNumberNode && index < length(ex.args) &&
                        _is_named_scope_line(ex.args[index + 1])
                    index += 1
                end
                index += 1
            else
                push!(args, _strip_source_markers(first(scoped)))
                index = last(scoped)
            end
        end
        return Expr(:block, args...)
    end
    Expr(ex.head, Any[_strip_source_markers(arg) for arg in ex.args]...)
end
_has_source_markers(x) = _is_named_scope_line(x)
_has_source_markers(ex::Expr) = _is_source_scope(ex) ||
    (ex.head !== :quote && _any_of(_has_source_markers, ex.args))

# --- profiling ---------------------------------------------------------------

"""
    ADCostPart

One row of an [`ADCostProfile`](@ref): a statement of the profiled program, or
the time spent outside RK's generated code. `name` is the statement's assigned
value (`mu`, `_ppl_lik_y_resp`, `plate_heavy` for the statement `heavy` of a
plate cell). Statements of one name are counted together. Long source labels
end in `…#` and a fingerprint of the full label. See [`code_expr`](@ref) for
the complete assignment. Names in
parentheses group the other samples: `(other statements)` (code of an RK
program between its assigning statements: loop control, branch conditions,
calls whose result is not assigned; code of a program RK compiled for a
recipe, such as a derivative rule's, counts towards the statement that calls
it instead; and samples of the program's derivative whose stack names no
statement), `(outside generated code)` (code outside the program
and its derivative: the AD driver of RK and DifferentiationInterface,
Enzyme's thunk that calls the derivative, and the caller, usually a few
microseconds of dispatch per call) and `(garbage collection)` (every sample
inside a collection, whichever statement allocated when it started).
`(outside generated code)` also holds every sample whose stack the profiler
could not follow into the program, so a large or mostly-`memory` share there
is time it could not place: its `callees` name where those samples were.

- `primal_seconds`, `gradient_seconds`: the part's estimated time per call,
  its share of the samples times the measured time per call.
- `primal_samples`, `gradient_samples`: the samples the estimate rests on.
- `primal_bytes`, `gradient_bytes`: Julia heap bytes it allocated per warm
  call (`NaN` when allocations were not profiled).
- `primal_memory_seconds`, `gradient_memory_seconds`: the part of that time
  spent allocating, freeing, zero-filling or copying memory in Julia's runtime
  or the C library: Julia heap allocation, and in the gradient also the shadows
  and the native `malloc`/`free` of the reverse pass's tape, which native
  Enzyme books on the statement whose value it stores or on the loop it
  stores it in.
- `callees`: the functions the part's time is spent in, when the statement
  calls a function that is neither Julia's nor RK's own (a model's helper, a
  package function), each as `(; name, primal_seconds, gradient_seconds)`,
  `name` being the function and its file, sorted by gradient time. The
  outermost such call counts, so a helper that calls further helpers is named
  itself. For `(outside generated code)` it is the innermost package function
  each sample ran in, RK's included (such as `ad_value_and_gradient (ad.jl)`,
  `value_and_gradient (reverse_onearg.jl)`, `enzyme_call (compiler.jl)` or the
  caller's own), so Base's work for it counts towards it; else a function of
  Julia's own; else a native one, when the stack has no Julia frame.
"""
struct ADCostPart
    name::String
    primal_seconds::Float64
    gradient_seconds::Float64
    primal_samples::Int
    gradient_samples::Int
    primal_bytes::Float64
    gradient_bytes::Float64
    primal_memory_seconds::Float64
    gradient_memory_seconds::Float64
    callees::Vector{NamedTuple{(:name, :primal_seconds, :gradient_seconds),
                               Tuple{String,Float64,Float64}}}
end

"""
    ADCostProfile

What [`ad_cost_profile`](@ref) measured: the whole program's warm time per
call of the value (`primal_seconds`) and of the value with its gradient
(`gradient_seconds`), their `ratio`, the Julia heap bytes of one warm call of
each (`primal_bytes`, `gradient_bytes`), and, when the program was profiled
(`profiled`), its `parts` sorted by gradient time. `threshold` is the ratio a
profile was conditional on (`nothing`: always profiled). `primal_samples` and
`gradient_samples` count the profile samples the parts' estimates rest on.
"""
struct ADCostProfile
    primal_seconds::Float64
    gradient_seconds::Float64
    ratio::Float64
    primal_bytes::Int
    gradient_bytes::Int
    threshold::Union{Nothing,Float64}
    profiled::Bool
    primal_samples::Int
    gradient_samples::Int
    parts::Vector{ADCostPart}
end

"""
    ad_cost_profile(value, value_and_gradient; seconds = 1.0, threshold = nothing,
                    allocations = true, min_samples = 0, max_sample_seconds = 10 * seconds) -> ADCostProfile
    ad_cost_profile(prepared::PreparedADKernel, args...; kernel = prepared.kernel, kwargs...)

Measure where a prepared program's value and gradient spend their time.
`value` and `value_and_gradient` are functions of no arguments that evaluate
the program once (a value, then a value with its gradient, as a sampler calls
them). The second form profiles `kernel(args...)` against
`ad_value_and_gradient(prepared, args...)`.

It first times warm calls of both and reports the ratio of the gradient's time
to the value's. With `threshold`, it stops there unless the ratio exceeds
`threshold` (`4.0` is a usual bound for a reverse gradient), so a benchmark
can call it on every program. Otherwise it runs each function for `seconds`
under Julia's sampling profiler. RK gives each assigning statement a source
scope named after its value. When Julia resolves a sample to that scope,
the statement gets the time, including time inside the fused reverse pass.
The parts add up to the whole. With
`allocations`, a few further calls run under `Profile.Allocs` to attribute
the Julia heap bytes of a warm call the same way.

The result lists parts by gradient time, each with its gradient ÷ value ratio.
Estimates rest on the sample counts shown. A part with few samples is
imprecise. A window collects far fewer samples in a process that has compiled
much code (a long test run, a session that built many models): each sample
stops the measured thread while Julia's profiler unwinds its stack, and on
Linux that unwinding looks each frame up in a list of every object the
process compiled (JuliaLang/julia#65482). A pass that ends with fewer than
`min_samples`, or fewer than 20 samples when no `min_samples` is given, warns
with its count. With `min_samples > 0`, each pass starts with the usual `seconds`
window. A pass with too few running samples from its calling thread continues
in windows until it reaches the target or its `max_sample_seconds` deadline.
For example, `seconds=0.2, min_samples=100, max_sample_seconds=2` gives each
pass up to two seconds to collect 100 samples. A call already running can
finish after the deadline. The result reports the samples actually collected.
Timing, resolving stack frames and allocation profiling take additional time.
Profiling clears Julia's profile buffer and restores the
profiler's settings afterwards. Measure on a quiet thread: the samples of
other threads are ignored, but their load slows the measured one.

Time spent managing memory is reported beside the statements, because a
gradient's excess over its value is often there rather than in arithmetic:
each part's `memory` share is its time allocating, freeing, zero-filling or
copying (Julia heap allocations and their shadows, and native Enzyme's tape,
which it allocates with `malloc` and frees after the reverse pass), and every
sample inside a garbage collection is counted as `(garbage collection)`
instead of on the statement whose allocation happened to start it, which
varies from run to run and host to host. The display's first lines give both
shares for the whole value and gradient.

`(outside generated code)` includes the caller, the RK and
DifferentiationInterface drivers and Enzyme's call into the derivative.
It also includes samples for which Julia could identify no frame in the
program or its derivative. For example, if the only frames inside
`enzyme_call` are unnamed native frames, `mostly in` can show `enzyme_call`
even while the derivative runs. The profile cannot tell which statement
ran then. Compare total times and the statements' `memory` shares before
attributing a large outside share to the driver.

Statements in a function Julia does not inline and RK did not compile (a
package function a recipe calls) count towards the RK statement that calls it,
and that part's `callees` names the function (the display's `mostly in`
column shows the largest when it holds at least half of the part's gradient
time). Native Enzyme tapes are not Julia heap bytes; their
`malloc` time is in `memory`, and `Enzyme.API.printperf!(true)` on the part
this profile names shows what is stored.
"""
function ad_cost_profile(value, value_and_gradient; seconds::Real = 1.0,
                         threshold::Union{Nothing,Real} = nothing,
                         allocations::Bool = true, min_samples::Integer = 0,
                         max_sample_seconds::Real = 10.0 * seconds)
    isfinite(seconds) && seconds > 0 ||
        throw(ArgumentError("`seconds` must be finite and positive; got $seconds"))
    min_samples >= 0 || throw(ArgumentError("`min_samples` must be nonnegative; got $min_samples"))
    isfinite(max_sample_seconds) && max_sample_seconds >= seconds ||
        throw(ArgumentError("`max_sample_seconds` must be finite and at least `seconds`; got $max_sample_seconds"))
    # Warm: compile both, then run each once more.
    value(); value_and_gradient()
    value(); value_and_gradient()
    budget = max(seconds / 4, 0.05)
    primal = _seconds_per_call(value, budget)
    gradient = _seconds_per_call(value_and_gradient, budget)
    primal_bytes = _allocated_per_call(value)
    gradient_bytes = _allocated_per_call(value_and_gradient)
    ratio = gradient / primal
    limit = threshold === nothing ? nothing : Float64(threshold)
    if limit !== nothing && !(ratio > limit)
        return ADCostProfile(primal, gradient, ratio, primal_bytes, gradient_bytes,
                             limit, false, 0, 0, ADCostPart[])
    end
    primal_samples = _marker_samples(value, seconds, min_samples, max_sample_seconds)
    gradient_samples = _marker_samples(value_and_gradient, seconds, min_samples, max_sample_seconds)
    _warn_few_samples("value", primal_samples, min_samples)
    _warn_few_samples("gradient", gradient_samples, min_samples)
    primal_total, gradient_total = primal_samples.total, gradient_samples.total
    primal_allocated = allocations ? _marker_allocations(value) : Dict{String,Float64}()
    gradient_allocated = allocations ? _marker_allocations(value_and_gradient) :
        Dict{String,Float64}()
    names = union(keys(primal_samples.counts), keys(gradient_samples.counts),
                  keys(primal_allocated), keys(gradient_allocated))
    share(counts, total, key) = total == 0 ? 0.0 : get(counts, key, 0) / total
    bytes(allocated, name) = allocations ? get(allocated, name, 0.0) : NaN
    function callees(name)
        called = union((callee for (label, callee) in keys(primal_samples.callees) if label == name),
                       (callee for (label, callee) in keys(gradient_samples.callees) if label == name))
        rows = [(; name = callee,
                   primal_seconds = primal * share(primal_samples.callees, primal_total, (name, callee)),
                   gradient_seconds = gradient * share(gradient_samples.callees, gradient_total, (name, callee)))
                for callee in called]
        sort!(rows; by = row -> (-row.gradient_seconds, -row.primal_seconds, row.name))
    end
    parts = ADCostPart[ADCostPart(name,
        primal * share(primal_samples.counts, primal_total, name),
        gradient * share(gradient_samples.counts, gradient_total, name),
        get(primal_samples.counts, name, 0), get(gradient_samples.counts, name, 0),
        bytes(primal_allocated, name), bytes(gradient_allocated, name),
        primal * share(primal_samples.memory, primal_total, name),
        gradient * share(gradient_samples.memory, gradient_total, name),
        callees(name))
        for name in names]
    sort!(parts; by = part -> (-part.gradient_seconds, -part.primal_seconds, part.name))
    ADCostProfile(primal, gradient, ratio, primal_bytes, gradient_bytes, limit, true,
                  primal_total, gradient_total, parts)
end

function ad_cost_profile(prepared::PreparedADKernel, args...;
                         kernel = prepared.kernel, kwargs...)
    ad_cost_profile(() -> kernel(args...),
                    () -> ad_value_and_gradient(prepared, args...); kwargs...)
end

# Median seconds per call over five batches of about `budget / 5` seconds each.
function _seconds_per_call(f::F, budget::Real) where {F}
    n = 1
    while true
        elapsed = _batch_seconds(f, n)
        elapsed >= budget / 5 && break
        n = elapsed <= 0 ? 10n : max(n + 1, ceil(Int, n * budget / 5 / elapsed))
    end
    per_call = sort!([_batch_seconds(f, n) / n for _ in 1:5])
    per_call[3]
end
function _batch_seconds(f::F, n::Int) where {F}
    start = time_ns()
    for _ in 1:n
        f()
    end
    (time_ns() - start) / 1e9
end
_allocated_per_call(f::F) where {F} = (f(); @allocated f())

# The label of a profile sample: `(garbage collection)` for a sample inside a
# collection, else its innermost RK statement marker, else the innermost
# program scope `(other statements)`, else `(other statements)` for code of a
# derivative whose location names no scope, else `(outside generated code)`.
# `frames` run from the innermost frame outwards.
_sample_label(frames) = first(_sample_info(collect(frames)))

# A sample's label, whether it was spent managing memory, and the function it
# was spent in (`nothing` when none is named). Inside a statement that is the
# function the statement called when it is neither Julia's nor RK's. A
# program's own scope `(other statements)` takes a sample only when no
# statement encloses it: a program RK compiles for a recipe's expression (a
# rule's `q = exp(-abs(x))`) runs inside the statement that calls the rule, so
# its time is that statement's.
#
# A derivative's sample does not always resolve to a statement's scope: in a
# gradient whose helpers RK buffers, Linux resolved the derivative's `log`
# calls to `_log @ log.jl` directly inside Enzyme's `enzyme_call`, with no
# frame of the program between them (snag `ad-memory-outsid-4cc28d28`). Such
# a sample ran in the program's derivative, so it is the program's
# `(other statements)`, not the driver's. A sample outside every program and
# derivative names the innermost function it ran in (the RK or
# DifferentiationInterface driver, Enzyme's thunk, the caller), which says
# what the part is on every host.
function _sample_info(frames::AbstractVector)
    any(_collection_frame, frames) && return ("(garbage collection)", false, nothing)
    memory = _memory_sample(frames)
    program = 0
    for (index, frame) in enumerate(frames)
        label = _marker_label(frame)
        label === nothing && continue
        if label == _SOURCE_MARKER_PROGRAM
            program == 0 && (program = index)
            continue
        end
        return (label, memory, _sample_callee(frames, index))
    end
    program == 0 || return (_SOURCE_MARKER_PROGRAM, memory, _sample_callee(frames, program))
    call = _derivative_call(frames)
    call == 0 || return (_SOURCE_MARKER_PROGRAM, memory, _sample_callee(frames, call))
    ("(outside generated code)", memory, _outside_callee(frames))
end

# Enzyme calls a derivative it compiled from its generated function
# `enzyme_call`, whose own code reads as `macro expansion` frames of the same
# file. When a sample ran inside the derivative, the index of the innermost of
# those frames, where the derivative's frames begin; else 0. A frame inside
# them must be one Julia resolved to code: native frames alone are also what
# the thunk's own allocations show.
function _derivative_call(frames::AbstractVector)
    call = findfirst(frame -> frame.func === :enzyme_call, frames)
    call === nothing && return 0
    file = frames[call].file
    inner = call
    while inner > 1 && frames[inner - 1].func === Symbol("macro expansion") &&
            frames[inner - 1].file === file
        inner -= 1
    end
    any(index -> !_native_frame(frames[index]), 1:(inner - 1)) ? inner : 0
end

# The innermost function a sample outside every program ran in, as
# `name (file)`: its first named frame (not a `macro expansion`) of a package,
# RK included, so the time Base spends for the driver (`Array`, `getproperty`)
# names the driver's function; else its first frame of Julia's own code; else
# its first native one. A keyword method's body `#f#12` reads as `f`, as does
# `#f#kw_body#12` of Julia 1.14.
function _outside_callee(frames::AbstractVector)
    named = filter(frame -> !isempty(String(frame.func)) &&
                            frame.func !== Symbol("macro expansion"), frames)
    isempty(named) && return nothing
    julia = filter(!_native_frame, named)
    index = findfirst(frame -> !_julia_own_file(String(frame.file)), julia)
    frame = index !== nothing ? julia[index] : !isempty(julia) ? julia[1] : named[1]
    name = replace(String(frame.func), r"^#(.+?)(#kw_body)?#\d+$" => s"\1")
    string(name, " (", basename(String(frame.file)), ")")
end

function _marker_label(frame)
    file = String(frame.file)
    startswith(file, "./") && (file = file[3:end])
    startswith(file, _SOURCE_MARKER_PREFIX) || return nothing
    file[(ncodeunits(_SOURCE_MARKER_PREFIX) + 1):end]
end

# Julia's collector: its entry points and the mark and sweep phases they run.
function _collection_frame(frame)
    name = String(frame.func)
    name in ("_jl_gc_collect", "jl_gc_collect", "ijl_gc_collect", "gc") &&
        (name != "gc" || endswith(String(frame.file), "gcutils.jl")) && return true
    startswith(name, "gc_mark") || startswith(name, "gc_sweep")
end

# A sample is memory management when the native code it ran (the frames
# before the first Julia frame) allocates, frees, zero-fills or copies: Julia's
# allocator, or the C library's (`malloc`, `free` and their internals,
# `memset`, `memcpy`; macOS's `_platform_memset` and `_platform_bzero`), whose
# internal functions often have no symbol name.
const _MEMORY_FUNCTION = r"^(i?jl_(gc_(pool_|big_|small_|managed_)?(alloc|malloc|realloc)|alloc_|malloc|realloc|calloc|free|array_grow|array_del)|_new_array|_new_genericmemory|gc_(alloc|add_page|page_data)|set_page_metadata|_?_?(libc_)?(malloc|calloc|realloc|free|memalign|posix_memalign|aligned_alloc)|_int_|tcache|mem(set|cpy|move)|__mem(set|cpy|move)|_platform_(mem|bzero)|bzero|__bzero|szone_|tiny_|small_|medium_|nanov2_|_malloc_|_free)"
const _MEMORY_LIBRARY = r"(^|/)(libc\.so|libc-|libsystem_malloc|libsystem_platform)"
function _memory_sample(frames)
    for frame in frames
        _native_frame(frame) || return false
        name = String(frame.func)
        occursin(_MEMORY_FUNCTION, name) && return true
        isempty(name) && occursin(_MEMORY_LIBRARY, String(frame.file)) && return true
    end
    false
end
function _native_frame(frame)
    frame.from_c && return true
    file = String(frame.file)
    endswith(file, ".c") || endswith(file, ".h") || endswith(file, ".cpp") ||
        occursin(".so", file) || occursin(".dylib", file)
end

# The outermost function, inside the statement at `frames[marker]`, that is
# neither Julia's (Base, Core, a standard library) nor RK's own source.
function _sample_callee(frames, marker::Int)
    for index in (marker - 1):-1:1
        frame = frames[index]
        _native_frame(frame) && continue
        _marker_label(frame) === nothing || continue
        name = String(frame.func)
        (isempty(name) || name == "macro expansion") && continue
        file = String(frame.file)
        _language_file(file) && continue
        # A child program's unassigned work belongs to the calling statement.
        # On Julia 1.14 the generated entry between them has its own absolute
        # filename. Keep looking for the function the child actually called.
        frame.func === :generated_callfunc && file == pathof(RuntimeGeneratedFunctions) && continue
        return string(name, " (", basename(file), ")")
    end
    nothing
end
# RK's own source: the package and its extensions. A frame names the folder that its code was
# compiled in, which these directories are for the package's own image. Another folder with
# the same source can use that image again. Then code that is evaluated later names the
# session's folder, and an extension, which has an image of its own, can name a third one.
const _RK_SOURCE = dirname(@__FILE__)
const _RK_OWN_DIRECTORIES = (joinpath(_RK_SOURCE, ""), joinpath(dirname(_RK_SOURCE), "ext", ""))
const _RK_EXTENSION_FILE = r"[/\\]ReactiveKernels([/\\]\w+)?[/\\]ext[/\\]ReactiveKernels\w+Ext\.jl$"
_rk_own_file(file) = any(directory -> startswith(file, directory), _RK_OWN_DIRECTORIES) ||
    occursin(_RK_EXTENSION_FILE, file) || startswith(file, joinpath(pkgdir(@__MODULE__), "src", ""))
_language_file(file) = _julia_own_file(file) || _rk_own_file(file)
# Base's files are recorded relative to its source directory (`./array.jl`),
# generated code as `none`.
_julia_own_file(file) =
    !isabspath(file) || occursin("/share/julia/base/", file) || occursin("/share/julia/stdlib/", file)

# Keep complete blocks so Profile can resolve the retained stacks once across
# all windows. Each block ends in thread, task, clock and sleep metadata.
function _append_running_samples!(kept, data, thread)
    start = 1
    count = 0
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        if data[i - Profile.META_OFFSET_THREADID] == thread &&
                data[i - Profile.META_OFFSET_SLEEPSTATE] == 1
            append!(kept, @view data[start:i])
            count += 1
        end
        start = i + 1
    end
    count
end

function _running_profile_data(f::F, seconds, min_samples, max_sample_seconds) where {F}
    previous = Profile.init()
    kept = UInt[]
    total = 0
    try
        Profile.init(; n = max(first(previous), 10^7), delay = 1e-4)
        started = time_ns()
        elapsed() = (time_ns() - started) / 1e9
        window_start = 0.0
        deadline = seconds
        now = 0.0
        while true
            Profile.clear()
            thread = Threads.threadid()
            Profile.@profile while elapsed() < deadline
                f()
            end
            added = _append_running_samples!(kept, Profile.fetch(), thread)
            total += added
            now = elapsed()
            (total >= min_samples || now >= max_sample_seconds) && break
            # Use the measured window, including profiler overhead, so even
            # an empty, very short first pass makes progress on the next one.
            window = now - window_start
            growth = added == 0 ? 2.0 : min(2.0, (min_samples - total) / added)
            window_start = now
            deadline = min(now + window * growth, max_sample_seconds)
        end
        # Resolve instruction pointers while this pass's profiler buffer is installed.
        return kept, Profile.getdict(kept), total, now
    finally
        Profile.clear()
        Profile.init(first(previous), last(previous))
    end
end

function _marker_samples(f::F, seconds, min_samples, max_sample_seconds) where {F}
    data, frames, total, sampled = _running_profile_data(f, seconds, min_samples, max_sample_seconds)
    counts = Dict{String,Int}()
    memory = Dict{String,Int}()
    callees = Dict{Tuple{String,String},Int}()
    start = 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        ips = view(data, start:(i - Profile.nmeta - 2))
        start = i + 1
        label, managing, callee = _sample_info(collect(Iterators.flatten(
            get(frames, ip, Base.StackTraces.StackFrame[]) for ip in ips)))
        counts[label] = get(counts, label, 0) + 1
        managing && (memory[label] = get(memory, label, 0) + 1)
        callee === nothing ||
            (callees[(label, callee)] = get(callees, (label, callee), 0) + 1)
    end
    (; counts, memory, callees, total, seconds = sampled)
end

# The running samples a pass needs before its split by statement means
# something, when the caller set no `min_samples`: at 20, one sample is five
# points of a part's share.
const _AD_COST_SAMPLE_FLOOR = 20

# Julia's profiler stops the thread it samples while it unwinds that thread's
# stack. On Linux, libunwind looks up every frame it does not have cached in a
# list with an entry per object Julia's JIT compiled, so the stop grows with
# the code the process has compiled (JuliaLang/julia#65482): in a long test run
# a 0.5 s window collected 52, then 1 gradient sample (snag
# `rkppl-ad-cost-pr-4c848dd0`), where the same window in a fresh process
# collects over 500. Such a pass's parts are mostly zero, so it says so instead
# of passing for a profile.
function _warn_few_samples(pass::AbstractString, samples, min_samples::Integer)
    target = min_samples > 0 ? min_samples : _AD_COST_SAMPLE_FLOOR
    samples.total >= target && return nothing
    @warn string("ad_cost_profile: the ", pass, " pass collected ", samples.total,
                 " running sample", samples.total == 1 ? "" : "s", " of its thread in ",
                 round(samples.seconds; digits = 2), " s, fewer than ", target,
                 ", too few to split its time by statement. Each sample stops the thread ",
                 "while Julia's profiler unwinds its stack, which takes longer the more code ",
                 "the process has compiled (JuliaLang/julia#65482). ",
                 min_samples > 0 ? "Raise `max_sample_seconds` to sample longer" :
                     "Pass `min_samples` and `max_sample_seconds` to keep sampling",
                 ", or profile in a fresh process.")
    nothing
end

# Julia heap bytes per warm call of `f`, by label, from three calls under
# `Profile.Allocs` with every allocation recorded.
function _marker_allocations(f::F; calls::Int = 3) where {F}
    f()
    Profile.Allocs.clear()
    bytes = Dict{String,Float64}()
    try
        Profile.Allocs.@profile sample_rate = 1.0 for _ in 1:calls
            f()
        end
        for allocation in Profile.Allocs.fetch().allocs
            label = _sample_label(allocation.stacktrace)
            bytes[label] = get(bytes, label, 0.0) + allocation.size / calls
        end
    finally
        Profile.Allocs.clear()
    end
    bytes
end

# --- display -----------------------------------------------------------------

function _cost_time(seconds::Real)
    seconds >= 1 && return string(round(seconds; digits = 3), " s")
    seconds >= 1e-3 && return string(round(seconds * 1e3; digits = 3), " ms")
    string(round(seconds * 1e6; digits = 2), " µs")
end
function _cost_bytes(bytes::Real)
    isnan(bytes) && return "—"
    bytes < 1024 && return string(round(Int, bytes), " B")
    bytes < 1024^2 && return string(round(bytes / 1024; digits = 1), " KiB")
    string(round(bytes / 1024^2; digits = 1), " MiB")
end
_cost_ratio(gradient, primal) = primal > 0 ? string(round(gradient / primal; digits = 2), "×") : "—"
_cost_share(part, whole) = whole > 0 ? string(round(Int, 100 * part / whole), "%") : "—"
# The function a part's gradient time is mostly spent in, with its share: shown
# only when it holds at least half of that time (`callees` lists every one).
function _cost_callee(part::ADCostPart)
    isempty(part.callees) && return ""
    top = first(part.callees)
    top.gradient_seconds >= 0.5 * part.gradient_seconds > 0 || return ""
    string(top.name, " ", _cost_share(top.gradient_seconds, part.gradient_seconds))
end
# A pass's share of time managing memory, then its share in garbage collection.
function _cost_memory_summary(p::ADCostProfile, pass::Symbol)
    total = getfield(p, Symbol(pass, :_seconds))
    memory = sum(part -> getfield(part, Symbol(pass, :_memory_seconds)), p.parts; init = 0.0)
    collection = sum(part -> part.name == "(garbage collection)" ?
                     getfield(part, Symbol(pass, :_seconds)) : 0.0, p.parts; init = 0.0)
    string(_cost_share(memory, total), " + garbage collection ", _cost_share(collection, total))
end

function Base.show(io::IO, ::MIME"text/plain", p::ADCostProfile)
    println(io, "ADCostProfile: gradient ", _cost_time(p.gradient_seconds), " = ",
            round(p.ratio; digits = 2), "× value ", _cost_time(p.primal_seconds),
            " per call; heap ", _cost_bytes(p.gradient_bytes), " / ",
            _cost_bytes(p.primal_bytes))
    if !p.profiled
        print(io, "not profiled: the ratio does not exceed the threshold ", p.threshold)
        return
    end
    println(io, "samples: ", p.gradient_samples, " gradient, ", p.primal_samples, " value")
    println(io, "memory management: gradient ", _cost_memory_summary(p, :gradient),
            "; value ", _cost_memory_summary(p, :primal))
    # Parts with no sample and no allocation in either pass are left out of
    # the table, and at most `_COST_ROWS` rows are shown; `p.parts` has all.
    shown = [part for part in p.parts if part.gradient_samples + part.primal_samples > 0 ||
             (!isnan(part.gradient_bytes) && part.gradient_bytes + part.primal_bytes > 0)]
    hidden = length(p.parts) - min(length(shown), _COST_ROWS)
    rows = [(part.name, _cost_time(part.gradient_seconds), _cost_time(part.primal_seconds),
             _cost_ratio(part.gradient_seconds, part.primal_seconds),
             _cost_share(part.gradient_memory_seconds, part.gradient_seconds),
             string(part.gradient_samples), _cost_bytes(part.gradient_bytes),
             _cost_callee(part))
            for part in first(shown, _COST_ROWS)]
    header = ("part", "gradient", "value", "ratio", "memory", "samples", "gradient heap",
              "mostly in")
    n = length(header)
    widths = [maximum(length, (header[k], (row[k] for row in rows)...); init = 0) for k in 1:n]
    line(row) = rstrip(join((k == 1 || k == n ? rpad(row[k], widths[k]) : lpad(row[k], widths[k])
                             for k in 1:n), "  "))
    print(io, line(header))
    for row in rows
        print(io, '\n', line(row))
    end
    hidden > 0 && print(io, "\n… ", hidden, " more parts with few or no samples (`parts`)")
end
const _COST_ROWS = 20
Base.show(io::IO, p::ADCostProfile) = print(io, "ADCostProfile(gradient ",
    _cost_time(p.gradient_seconds), ", ", round(p.ratio; digits = 2), "× value, ",
    length(p.parts), " parts)")
