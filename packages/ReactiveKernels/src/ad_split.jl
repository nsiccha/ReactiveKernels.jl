# The differentiated body of a large program, in separately compiled pieces.
#
# Enzyme and LLVM take more than proportionally longer on a longer function. A
# program of 15 design matrices of 40 columns each, built from its parameters,
# is one function of 122,000 statements once Julia has inlined its calls; its
# first gradient took 810 s of CPU time as one function and 111 s in pieces
# (snag `rkbrmi-start-up-c31e3789`, Julia 1.10.12, Enzyme dogfood `851378ed`).
# A body of at least `_AD_SPLIT_MIN_CODE` such statements is therefore
# differentiated with runs of its statements in functions of their own
# (`_PlateCall`), in their order. Smaller bodies stay whole: Enzyme compiles a
# forward and a reverse function for each piece, which costs more than a short
# body saves. A call through pieces also runs more code: 8 of those matrices
# took 1.08 times the whole body's time over 20 rows, 1.01 over 100 and 0.92
# over 1,600.
#
# The body's own length does not tell: that program's is 68 statements. So the
# inlined code is read, with each statement's share of it
# (`_ad_split_profile`); inference of the calls it reads is kept and used again
# when the derivative compiles.

const _AD_SPLIT_MIN_CODE = 60_000
# The inlined statements a piece aims for.
const _AD_SPLIT_PIECE_CODE = 10_000

# Whether the loaded Enzyme compiles pieces; its extension sets it. Both
# failures below are 8 regression blocks in 18 pieces, which the same Enzyme
# differentiates whole:
# - A piece returns its tape beside its values, and Enzyme dropped the GC roots
#   of that return without the dogfood repair `forward_over_reverse_tape`.
#   Registered 0.13.227 crashed the process.
# - LLVM zeroes neighbouring fields of a piece's returned tuple in one `memset`,
#   which dogfood `439590b1` (2026-11-08) could not type: `EnzymeNoTypeError`.
#   Dogfood `02824d3b` (2026-12-08) differentiates it; which change between
#   them fixed it was not isolated. So the gate asks for the repair `02824d3b`
#   registers, `batched_box_float_shadow`, as a mark of that version, not as
#   the fix.
const _AD_SPLIT_ENZYME = Ref(false)
_ad_split_supported(backend) = _ad_native_enzyme(backend) && _AD_SPLIT_ENZYME[]

const _AD_SPLIT_REPORT_SCOPE = :ReactiveKernels_ad_split_report
const _AD_SPLIT_SIZES_SCOPE = :ReactiveKernels_ad_split_sizes

"""
    ad_split_report(f::Function) -> (; value, reports)

Run `f()` once and return its value with the native Enzyme splitting decisions
of the AD operators prepared in the current task, in completion order. This
works even when `f` returns a wrapper that hides the operator. Only the
innermost report collects a preparation. Failed attempts, evaluations of an
existing operator and preparations in other tasks add no entries.

Each entry names the `operator` (for example `:gradient`) and gives its
`status` and `reason`. An `:ineligible` program skipped grouping. A
`:fallback` formed too few groups or retained fewer than two pieces after
extraction. A `:split` program calls at least two pieces. `pieces` counts
the calls RK emitted for this split. `statements` counts Julia statements
after inlining, or is `nothing` if RK did not measure the body. `threshold`
is the minimum such count for grouping.
"""
function ad_split_report(f::Function)
    reports = NamedTuple[]
    value = task_local_storage(f, _AD_SPLIT_REPORT_SCOPE, reports)
    (; value, reports)
end

# The two sizes for the preparations inside `f()`. Internal: a test cannot
# afford a program past `_AD_SPLIT_MIN_CODE`.
_with_ad_split(f, min_code::Int, piece_code::Int) =
    task_local_storage(f, _AD_SPLIT_SIZES_SCOPE, (min_code, piece_code))

# Cache the decision with the callable, never the collector or the bound data.
struct _ADSplitBody
    body::Any
    status::Symbol
    reason::Symbol
    statements::Union{Nothing,Int}
    pieces::Int
end
_ad_unsplit(@nospecialize(f), reason, statements = nothing) =
    _ADSplitBody(f, :ineligible, reason, statements, 0)

# A plate-rule probe can build the call twice. Keep only the last body of
# this attempt and publish it only if the preparation succeeds.
function _ad_split_attempt(backend, @nospecialize(kernel))
    sizes = get(task_local_storage(), _AD_SPLIT_SIZES_SCOPE,
                (_AD_SPLIT_MIN_CODE, _AD_SPLIT_PIECE_CODE))::Tuple{Int,Int}
    enabled = kernel isa NonAllocatingKernel && _ad_split_supported(backend)
    result = Ref{_ADSplitBody}()
    if !enabled
        reason = kernel isa PreparedKernel ? :allocating_kernel :
            _ad_native_enzyme(backend) ? :enzyme_build : :backend
        result[] = _ad_unsplit(nothing, reason)
    end
    (; sizes, result, enabled)
end

function _record_ad_split!(operator, attempt)
    reports = get(task_local_storage(), _AD_SPLIT_REPORT_SCOPE, nothing)
    reports === nothing && return
    (; status, reason, statements, pieces) = attempt.result[]
    push!(reports, (; operator, status, reason, statements, threshold = first(attempt.sizes), pieces))
end

# Only the new, top-level calls count. Extraction can leave a proposed
# piece inline, for instance when it would take too many operands.
function _ad_split_piece(statement)
    statement isa Expr || return false
    call = statement.head === :(=) ? statement.args[2] : statement
    call isa Expr && call.head === :call && first(call.args) isa _PlateProgram &&
        !first(call.args).always_inline
end

function _ad_split_extracted(split, n)
    pieces = count(_ad_split_piece, split.args[2].args)
    body = _compile_as_written(split)
    pieces < 2 && return _ADSplitBody(body, :fallback, :too_few_pieces, n, pieces)
    _ADSplitBody(body, :split, :extracted, n, pieces)
end

"""
    _ad_split_body(f, types, active, min_code, piece_code) -> _ADSplitBody

The compiled body `f`, called with arguments of types `types`, or the same
statements in pieces when its inlined code has `min_code` statements. `active`
holds the positions of the arguments the derivative is taken in.
"""
Base.@nospecializeinfer function _ad_split_body(@nospecialize(f), types::Vector{Any},
                                                active, min_code::Int, piece_code::Int,
                                                world::UInt = Base.get_world_counter())
    _native_generated_function(f) isa
        RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return _ad_unsplit(f, :unsupported_body)
    all(isconcretetype, types) || return _ad_unsplit(f, :nonconcrete_arguments)
    ast = _program_expression(_native_generated_function(f))
    statements = _ad_split_statements(ast)
    statements === nothing && return _ad_unsplit(f, :unsupported_body)
    profile = _ad_split_profile(ast, statements, types, min_code, world)
    n = profile.total
    profile.locals === nothing && return _ad_unsplit(f, :below_threshold, n)
    names = Set{Symbol}(_program_parameter(ast.args[1].args[i]) for i in active)
    split = _ad_split(ast, statements, profile, names, piece_code)
    split === nothing && return _ADSplitBody(f, :fallback, :too_few_groups, n, 0)
    _ad_split_extracted(split, n)
end

# `_ad_split_body` at the types of `arguments`, kept in `memo` so that the
# bindings of one step program read its code once.
Base.@nospecializeinfer function _ad_split_body!(memo, @nospecialize(f),
                                                 @nospecialize(arguments::Tuple), active, attempt)
    attempt === nothing && return f
    entry = _ad_cached_split!(memo, f, arguments, active, attempt.sizes)
    attempt.result[] = entry
    entry.body
end

Base.@nospecializeinfer function _ad_cached_split!(memo, @nospecialize(f),
                                                   @nospecialize(arguments::Tuple), active, sizes)
    types = Any[Core.Typeof(getfield(arguments, i)) for i in 1:nfields(arguments)]
    world = Base.get_world_counter()
    if memo === nothing || ccall(:jl_generating_output, Cint, ()) != 0
        return _ad_split_body(f, types, active, sizes..., world)
    end
    key = (typeof(f), types, sizes)
    # A new method can change both inlining and which locals may cross a cut.
    # Replace the previous world's decision rather than accumulating worlds.
    @lock memo.lock begin
        hit = get(memo.split, key, nothing)
        hit isa Tuple{UInt,_ADSplitBody} && first(hit) == world && return last(hit)
    end
    body = _ad_split_body(f, types, active, sizes..., world)
    @lock memo.lock begin
        # Another task may have finished while we were inferring.
        hit = get(memo.split, key, nothing)
        if hit isa Tuple{UInt,_ADSplitBody} && first(hit) >= world
            return first(hit) == world ? last(hit) : body
        end
        memo.split[key] = (world, body)
        body
    end
end

# The same for a body whose bound values cross as hidden operands `values`:
# as its trailing arguments, or in the constants table its call rebuilds.
Base.@nospecializeinfer function _ad_split_externalized(memo,
        @nospecialize(call::_ExternalizedBoundArrayCall), @nospecialize(values::Tuple),
        @nospecialize(operands::Tuple), active, attempt)
    F, C, O, positions, rewritten, count = typeof(call).parameters
    f, constants, callables = getfield(call, :f), getfield(call, :constants),
        getfield(call, :callables)
    arguments = if rewritten
        (constants, callables, operands..., values...)
    else
        entries = Any[getfield(constants, i) for i in 1:nfields(constants)]
        for (slot, index) in enumerate(positions)
            entries[index] = values[slot]
        end
        (Tuple(entries), callables, operands...)
    end
    body = _ad_split_body!(memo, f, arguments, active, attempt)
    body === f && return call
    _kernel_new_instance(_ExternalizedBoundArrayCall{
        typeof(body),C,O,positions,rewritten,count}, (body, constants, callables))
end

function _ad_split_statements(ast)
    ast isa Expr && ast.head in (:function, :->) && length(ast.args) == 2 || return nothing
    signature, body = ast.args
    signature isa Expr && signature.head === :tuple &&
        all(arg -> _program_parameter(arg) !== nothing, signature.args) &&
        body isa Expr && body.head === :block || return nothing
    Any[s for s in body.args if !(s isa LineNumberNode)]
end

const _AD_SPLIT_MARK = "split:"

function _ad_split_typed(@nospecialize(tt), world::UInt, optimize::Bool)
    ci = first(only(_code_typed_by_type(tt; world, optimize, debuginfo = :source)))
    ci isa Core.CodeInfo || error(
        "ReactiveKernels could not read the size of a program to differentiate: " *
        "Julia inferred no code for a copy of it (got $(typeof(ci)), optimize=$optimize). " *
        "This is a ReactiveKernels defect.")
    ci
end

# Independent preparations can have different step-program memos but the same
# marked body and argument types. Keep just its read-only statement counts.
# Neither the inferred code nor the local constants belong in this table.
const _AD_SPLIT_COUNTS = IdDict{Any,Any}()
const _AD_SPLIT_COUNTS_WORLD = Ref{UInt}(0)
const _AD_SPLIT_COUNTS_LOCK = ReentrantLock()
const _AD_SPLIT_COUNTS_LIMIT = 128

function _ad_split_counts(@nospecialize(tt), world::UInt, count::Int)
    retained = ccall(:jl_generating_output, Cint, ()) == 0
    if retained
        hit = @lock _AD_SPLIT_COUNTS_LOCK begin
            _AD_SPLIT_COUNTS_WORLD[] == world ? get(_AD_SPLIT_COUNTS, tt, nothing) : nothing
        end
        hit === nothing || return hit::Vector{Int}
    end
    inlined = _ad_split_typed(tt, world, true)
    prefix = string(_SOURCE_MARKER_PREFIX, _AD_SPLIT_MARK)
    code = zeros(Int, count)
    for i in eachindex(inlined.code)
        for frame in Iterators.reverse(_code_frames(inlined, i))
            scope = String(frame.file)
            startswith(scope, prefix) || continue
            code[parse(Int, SubString(scope, ncodeunits(prefix) + 1))] += 1
            break
        end
    end
    if retained
        @lock _AD_SPLIT_COUNTS_LOCK begin
            _AD_SPLIT_COUNTS_WORLD[] > world && return code
            if _AD_SPLIT_COUNTS_WORLD[] != world || length(_AD_SPLIT_COUNTS) >= _AD_SPLIT_COUNTS_LIMIT
                empty!(_AD_SPLIT_COUNTS)
                _AD_SPLIT_COUNTS_WORLD[] = world
            end
            _AD_SPLIT_COUNTS[tt] = code
        end
    end
    code
end

# Count each statement's share of the inlined code by marking it with its own
# source scope. Only grouping needs the locals from before inlining.
Base.@nospecializeinfer function _ad_split_profile(ast::Expr, statements::Vector{Any},
                                                   types::Vector{Any}, min_code::Int,
                                                   world::UInt)
    marked = Any[]
    for (i, s) in enumerate(statements)
        if s isa Expr && s.head === :return
            push!(marked, s)
        else
            push!(marked, _source_scope_open(string(_AD_SPLIT_MARK, i))..., s,
                  _SOURCE_SCOPE_CLOSE...)
        end
    end
    # Inferred code keeps no name that starts with `#`, as the names of a
    # plate's locals do, so those are spelled otherwise in this copy.
    body = Expr(ast.head, ast.args[1], Expr(:block, marked...))
    spelled = Dict{Symbol,Any}()
    for name in _program_symbols!(Symbol[], Set{Symbol}(), body)
        startswith(String(name), "#") &&
            (spelled[name] = Symbol("rk_split_local_", length(spelled) + 1))
    end
    probe = RuntimeGeneratedFunction(@__MODULE__, @__MODULE__,
                                     _generated_scope_lines(_substitute_symbols(body, spelled)))
    tt = Base.signature_type(RuntimeGeneratedFunctions.generated_callfunc,
                             (typeof(probe), types...))
    # Only `probe` itself keeps its source: once it is collected, its type has
    # no code to infer.
    GC.@preserve probe begin
        code = _ad_split_counts(tt, world, length(statements))
        total = sum(code)
        inferred = total < min_code ? nothing : _ad_split_typed(tt, world, false)
    end
    inferred === nothing && return (; code, total, locals = nothing)
    original = Dict{Symbol,Symbol}(new => old for (old, new) in spelled)
    locals = Dict{Symbol,Vector{Any}}()
    for (name, T) in _zip(inferred.slotnames, inferred.slottypes)
        push!(get!(Vector{Any}, locals, get(original, name, name)), T)
    end
    (; code, total, locals)
end

# Whether a local of these inferred types can be a piece's result. A type
# computed in a piece would return as a `DataType`, and each later use of it
# would dispatch at run time.
_ad_split_returnable(locals, name::Symbol) = haskey(locals, name) &&
    all(locals[name]) do T
        W = _code_widen(T)
        isconcretetype(W) && !(W <: Type)
    end

# A statement that a piece cannot hold: one that leaves the body, or a closure.
_ad_split_fixed(x) = x isa Expr && x.head !== :quote &&
    (x.head in (:return, :symbolicgoto, :symboliclabel, :function, :->, :global) ||
     any(_ad_split_fixed, x.args))

# A statement that only names a value the body already has: a declaration, an
# alias, a table read, a tuple of such, or a plate's set-up of one. It neither
# throws, nor has effects, nor reads an array's elements, so it may run before
# the statements it follows.
function _ad_split_load(s, locals)
    s isa Expr || return true
    s.head === :local && return all(a -> !(a isa Expr && a.head === :(=)), s.args)
    s.head === :meta && return true
    s.head === :(=) && s.args[1] isa Symbol || return false
    value = s.args[2]
    # An array or a number is its own `broadcastable`; another value's can be a
    # collected copy.
    value isa Expr && value.head === :call && length(value.args) == 2 &&
        _ad_split_callee(value.args[1]) === :broadcastable && value.args[2] isa Symbol &&
        return get(locals, s.args[1], nothing) == get(locals, value.args[2], missing)
    _ad_split_load_value(value)
end
function _ad_split_load_value(x)
    x isa Expr || return true
    (x.head === :quote || _ad_split_slot(x)) && return true
    x.head === :tuple && return all(_ad_split_load_value, x.args)
    x.head === :call && _ad_split_callee(x.args[1]) === :_plate_result_eltype &&
        all(_ad_split_load_value, x.args[2:end])
end
_ad_split_slot(x) = _callable_slot(x) !== nothing || _constant_slot(x) !== nothing ||
    _cache_slot(x) !== nothing
_ad_split_callee(f::Symbol) = f
_ad_split_callee(f::GlobalRef) = f.name
_ad_split_callee(f::Expr) = f.head === :. && length(f.args) == 2 && f.args[2] isa QuoteNode ?
    f.args[2].value : nothing
_ad_split_callee(_) = nothing

# The names a statement assigns on every path through it.
function _ad_split_assigned!(found::Set{Symbol}, s)
    s isa Expr || return found
    if s.head === :(=)
        _program_bound_target!(found, s.args[1])
    elseif s.head === :local
        foreach(a -> a isa Expr && a.head === :(=) && _ad_split_assigned!(found, a), s.args)
    elseif s.head === :block
        foreach(a -> _ad_split_assigned!(found, a), s.args)
    elseif s.head in (:if, :elseif) && length(s.args) == 3
        union!(found, intersect(_ad_split_assigned!(Set{Symbol}(), s.args[2]),
                                _ad_split_assigned!(Set{Symbol}(), s.args[3])))
    end
    found
end

function _ad_split_table_reads!(found::Set{Expr}, x)
    x isa Expr && x.head !== :quote || return found
    _ad_split_slot(x) ? push!(found, x) : foreach(a -> _ad_split_table_reads!(found, a), x.args)
    found
end

# What grouping asks of a statement. `kind` is `:work` for one that reads a
# value depending on the active input, `:load` for one that only names a value
# that does not (`_ad_split_load`), and `:body` for one that stays in the body.
struct _ADSplitStatement
    statement::Any
    code::Int
    kind::Symbol
    reads::Set{Symbol}      # the names it mentions, beside those it declares
    binds::Set{Symbol}
    assigned::Set{Symbol}   # the names it binds on every path
    slots::Set{Expr}        # the table entries it reads
end

function _ad_split_read(statements, profile, active)
    bound = [_program_bound!(Set{Symbol}(), s; declarations = false) for s in statements]
    binders = _ProgramNameCounts()
    foreach(names -> foreach(name -> push!(binders, name), names), bound)
    dependent = Set{Symbol}(active)
    map(zip(statements, profile.code, bound)) do (s, code, binds)
        reads = Set{Symbol}(_program_symbols!(Symbol[], Set{Symbol}(), s; declarations = false))
        work = !isdisjoint(reads, dependent)
        work && union!(dependent, binds)
        kind = _ad_split_fixed(s) ? :body : work ? :work :
            all(name -> binders[name] == 1, binds) && _ad_split_load(s, profile.locals) ?
            :load : :body
        _ADSplitStatement(s, code, kind, reads, binds, _ad_split_assigned!(Set{Symbol}(), s),
                          _ad_split_table_reads!(Set{Expr}(), s))
    end
end

# A load stays before the piece until the piece includes every reader of
# its name. A reader that is itself a load must have joined the piece too.
# Propagate those last uses backwards once, so extending a piece adds only
# the statements that have just become part of it.
function _ad_split_loads(parts, lastread)
    until = copy(lastread)
    inside = collect(eachindex(parts))
    joins = [Int[] for _ in parts]
    for i in Iterators.reverse(eachindex(parts))
        part = parts[i]
        if part.kind === :load
            # Declarations stay in the body. Extraction repeats them in the piece.
            inside[i] = isempty(part.binds) ? length(parts) + 1 :
                maximum(name -> get(until, name, i), part.binds; init = i)
            for name in part.reads
                until[name] = max(get(until, name, i), inside[i])
            end
        end
        inside[i] <= length(parts) && push!(joins[inside[i]], i)
    end
    (; inside, joins)
end

# A name bound in the piece counts as an input only if it was assigned
# before the run began. A load can join after its readers, removing an input.
function _ad_split_operands!(args, bound, slots, part, assigned_at, start)
    for name in part.binds
        if assigned_at[name] >= start
            push!(bound, name)
            delete!(args, name)
        end
    end
    for name in part.reads
        haskey(assigned_at, name) && !(name in bound) && push!(args, name)
    end
    union!(slots, part.slots)
    nothing
end

# A piece must keep a local until its last use or, for a returnable value,
# until it is assigned on every path. Each statement contributes one lower
# bound on the cut. This avoids copying all earlier bindings at every cut.
function _ad_split_needed_until(part, assigned_at, lastread, locals)
    part.kind === :load && return 0
    needed = 0
    for name in part.binds
        stop = get(lastread, name, 0)
        if _ad_split_returnable(locals, name)
            stop = min(stop, assigned_at[name])
        end
        needed = max(needed, stop)
    end
    needed
end

# Choose the cut nearer the target size. A run that cannot form a piece
# before a fixed statement stays in the body. Only statements past the last
# eligible cut can be visited again, and then only in the very next run.
function _ad_split_run(parts, start, loads, assigned_at, needed, aim)
    args, bound, slots = Set{Symbol}(), Set{Symbol}(), Set{Expr}()
    size = cut_size = cut = earliest = 0
    for i in start:length(parts)
        part = parts[i]
        if part.kind === :body
            cut == 0 && return i, false
            break
        end
        size += part.code
        cut > 0 && size - aim > aim - cut_size && break
        for j in loads.joins[i]
            j >= start && _ad_split_operands!(args, bound, slots, parts[j], assigned_at, start)
        end
        cut > 0 && length(args) + length(slots) > _PLATE_CALL_MAX_ARGUMENTS && break
        earliest = max(earliest, needed[i])
        i >= earliest || continue
        cut, cut_size = i, size
        size >= aim && break
    end
    cut == 0 ? (length(parts), false) : (cut, 4cut_size >= aim)
end

# A separate reverse call must save the intermediate state of its loops
# until the caller has used their results. In a program with many array
# results this cost can outweigh the saving in compilation. In particular,
# a group returning a table of arrays can keep a copy of every cell.
# Keep such a group in the caller, without changing the cuts on either side.
_ad_split_loop(x) = x isa Expr && !(x.head in (:quote, :inert)) &&
    (x.head in (:for, :while) || any(_ad_split_loop, x.args))

function _ad_split_keep_inline(parts, start, stop, lastread, locals)
    first_array = nothing
    multiple = false
    for i in start:stop
        part = parts[i]
        # A load used after the cut stays outside the piece.
        part.kind === :load && continue
        for name in part.binds
            get(lastread, name, 0) > stop || continue
            for T in get(locals, name, ())
                W = _code_widen(T)
                W <: AbstractArray || continue
                W <: AbstractArray{<:AbstractArray} && return true
                if first_array === nothing
                    first_array = name
                elseif name !== first_array
                    multiple = true
                end
            end
        end
    end
    multiple && any(i -> _ad_split_loop(parts[i].statement), start:stop)
end

# `ast` with runs of its statements as pieces, or `nothing` when fewer than two
# form. A statement that reads nothing depending on the active input stays in
# the body, so a piece returns active values only.
function _ad_split(ast::Expr, statements::Vector{Any}, profile, active, piece_code::Int)
    parts = _ad_split_read(statements, profile, active)
    lastread = Dict{Symbol,Int}()
    # Parameters are available at entry. A conditional assignment alone
    # introduces a name but never guarantees a value for it.
    assigned_at = Dict{Symbol,Int}(_program_parameter(arg) => 0 for arg in ast.args[1].args)
    for (i, part) in enumerate(parts)
        for name in part.reads
            lastread[name] = i
        end
        for name in part.binds
            get!(assigned_at, name, typemax(Int))
        end
        for name in part.assigned
            assigned_at[name] = min(get(assigned_at, name, i), i)
        end
    end
    loads = _ad_split_loads(parts, lastread)
    needed = [_ad_split_needed_until(part, assigned_at, lastread, profile.locals) for part in parts]
    out = Any[]
    pieces = 0
    start = 1
    while start <= length(parts)
        stop, split = _ad_split_run(parts, start, loads, assigned_at, needed, piece_code)
        if split && !_ad_split_keep_inline(parts, start, stop, lastread, profile.locals)
            body = Any[]
            for i in start:stop
                push!(loads.inside[i] <= stop ? body : out, parts[i].statement)
            end
            push!(out, _plate_block(Expr(:block, body...)))
            pieces += 1
        else
            append!(out, (parts[i].statement for i in start:stop))
        end
        start = stop + 1
    end
    pieces >= 2 || return nothing
    _extract_plate_programs(Expr(ast.head, ast.args[1], Expr(:block, out...)); caches = true)
end
