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

const _AD_SPLIT_SCOPE = :ReactiveKernels_ad_split
const _AD_SPLIT_SIZES_SCOPE = :ReactiveKernels_ad_split_sizes

# Build a program for `backend`, in pieces where the backend compiles them.
_ad_splitting(f, backend) =
    task_local_storage(f, _AD_SPLIT_SCOPE, _ad_split_supported(backend))

# The two sizes for the preparations inside `f()`. Internal: a test cannot
# afford a program past `_AD_SPLIT_MIN_CODE`.
_with_ad_split(f, min_code::Int, piece_code::Int) =
    task_local_storage(f, _AD_SPLIT_SIZES_SCOPE, (min_code, piece_code))
# `nothing` where the running preparation does not split.
_ad_split_sizes() = get(task_local_storage(), _AD_SPLIT_SCOPE, false)::Bool ?
    get(task_local_storage(), _AD_SPLIT_SIZES_SCOPE,
        (_AD_SPLIT_MIN_CODE, _AD_SPLIT_PIECE_CODE))::Tuple{Int,Int} : nothing

"""
    _ad_split_body(f, types, active, min_code, piece_code) -> callable

The compiled body `f`, called with arguments of types `types`, or the same
statements in pieces when its inlined code has `min_code` statements. `active`
holds the positions of the arguments the derivative is taken in.
"""
Base.@nospecializeinfer function _ad_split_body(@nospecialize(f), types::Vector{Any},
                                                active, min_code::Int, piece_code::Int)
    _native_generated_function(f) isa
        RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return f
    all(isconcretetype, types) || return f
    ast = _program_expression(_native_generated_function(f))
    statements = _ad_split_statements(ast)
    statements === nothing && return f
    profile = _ad_split_profile(ast, statements, types)
    sum(profile.code) >= min_code || return f
    names = Set{Symbol}(_program_parameter(ast.args[1].args[i]) for i in active)
    split = _ad_split(ast, statements, profile, names, piece_code)
    split === nothing ? f : _compile_as_written(split)
end

# `_ad_split_body` at the types of `arguments`, kept in `memo` so that the
# bindings of one step program read its code once.
Base.@nospecializeinfer function _ad_split_body!(memo, @nospecialize(f),
                                                 @nospecialize(arguments::Tuple), active)
    sizes = _ad_split_sizes()
    sizes === nothing && return f
    types = Any[Core.Typeof(getfield(arguments, i)) for i in 1:nfields(arguments)]
    memo === nothing && return _ad_split_body(f, types, active, sizes...)
    key = (typeof(f), types, sizes)
    @lock memo.lock begin
        haskey(memo.split, key) && return memo.split[key]
    end
    body = _ad_split_body(f, types, active, sizes...)
    @lock memo.lock get!(Returns{Any}(body), memo.split, key)
end

# The same for a body whose bound values cross as hidden operands `values`:
# as its trailing arguments, or in the constants table its call rebuilds.
Base.@nospecializeinfer function _ad_split_externalized(memo,
        @nospecialize(call::_ExternalizedBoundArrayCall), @nospecialize(values::Tuple),
        @nospecialize(operands::Tuple), active)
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
    body = _ad_split_body!(memo, f, arguments, active)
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

# For each statement, the number of statements Julia's inlining makes of it;
# and the inferred type of each local. The body is inferred once more with a
# scope of its own around each statement (`_source_scope`), which its inlined
# code names.
Base.@nospecializeinfer function _ad_split_profile(ast::Expr, statements::Vector{Any},
                                                   types::Vector{Any})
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
    original = Dict{Symbol,Symbol}(new => old for (old, new) in spelled)
    probe = RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, _substitute_symbols(body, spelled))
    tt = Base.signature_type(RuntimeGeneratedFunctions.generated_callfunc,
                             (typeof(probe), types...))
    typed(optimize) = first(only(Base.code_typed_by_type(tt; optimize, debuginfo = :source)))
    # Only `probe` itself keeps its source: once it is collected, its type has
    # no code to infer.
    inferred, inlined = GC.@preserve probe (typed(false), typed(true))
    inferred isa Core.CodeInfo && inlined isa Core.CodeInfo || error(
        "ReactiveKernels could not read the size of a program to differentiate: " *
        "Julia inferred no code for a copy of it (got $(typeof(inferred)) and " *
        "$(typeof(inlined))). This is a ReactiveKernels defect.")
    prefix = string(_SOURCE_MARKER_PREFIX, _AD_SPLIT_MARK)
    code = zeros(Int, length(statements))
    for i in eachindex(inlined.code)
        for frame in Iterators.reverse(_code_frames(inlined, i))
            scope = String(frame.file)
            startswith(scope, prefix) || continue
            code[parse(Int, SubString(scope, ncodeunits(prefix) + 1))] += 1
            break
        end
    end
    locals = Dict{Symbol,Vector{Any}}()
    for (name, T) in zip(inferred.slotnames, inferred.slottypes)
        push!(get!(Vector{Any}, locals, get(original, name, name)), T)
    end
    (; code, locals)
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

# The pending statements `run`, as those that run before the piece and those
# in it: a load goes before it when a statement past the run, or a load that
# goes before it, reads its name. Declarations stay in the body, which
# `_extract_plate_programs` repeats in the piece.
function _ad_split_arrange(parts, run, lastread)
    before, inside = Int[], Int[]
    wanted = Set{Symbol}()
    for i in Iterators.reverse(run)
        part = parts[i]
        leaves = part.kind === :load && (isempty(part.binds) ||
            any(name -> name in wanted || get(lastread, name, 0) > last(run), part.binds))
        leaves && union!(wanted, part.reads)
        pushfirst!(leaves ? before : inside, i)
    end
    before, inside
end

# The operands are table entries and names bound outside the piece. A name
# rebound in the piece counts only if it was assigned before the run began.
function _ad_split_operands(parts, inside, assigned_at, start)
    reads, binds, slots = Set{Symbol}(), Set{Symbol}(), Set{Expr}()
    for i in inside
        union!(reads, parts[i].reads); union!(binds, parts[i].binds); union!(slots, parts[i].slots)
    end
    count(name -> name in binds ? get(assigned_at, name, typemax(Int)) < start :
                                  haskey(assigned_at, name), reads) + length(slots)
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
    out = Any[]
    run = Int[]
    pieces = cut = needed = 0
    # The first `count` pending statements leave as a piece, or as statements
    # of the body when they are not worth one.
    function emit!(count)
        members = splice!(run, 1:count)
        before, inside = _ad_split_arrange(parts, members, lastread)
        if 4sum(i -> parts[i].code, members; init = 0) >= piece_code
            append!(out, Any[parts[i].statement for i in before])
            push!(out, _plate_block(Expr(:block, Any[parts[i].statement for i in inside]...)))
            pieces += 1
        else
            append!(out, Any[parts[i].statement for i in members])
        end
        cut = 0
    end
    leave!(i) = push!(out, parts[i].statement)
    for (i, part) in enumerate(parts)
        if part.kind === :body
            cut > 0 && emit!(cut)
            foreach(leave!, splice!(run, eachindex(run)))
            leave!(i)
            needed = 0
            continue
        end
        # A piece ends at the cut nearer its aim: before a statement that would
        # carry it further past than it is short.
        size(members) = sum(j -> parts[j].code, members; init = 0)
        if cut > 0 && size(run) + part.code - piece_code > piece_code - size(view(run, 1:cut))
            emit!(cut)
        end
        push!(run, i)
        if cut > 0 && _ad_split_operands(parts, last(_ad_split_arrange(parts, run, lastread)),
                                         assigned_at, first(run)) > _PLATE_CALL_MAX_ARGUMENTS
            emit!(cut)
        end
        # A previous cut can only remove statements whose bound it met.
        needed = max(needed, _ad_split_needed_until(part, assigned_at, lastread, profile.locals))
        i >= needed || continue
        cut = length(run)
        size(run) >= piece_code && emit!(cut)
    end
    cut > 0 && emit!(cut)
    foreach(leave!, run)
    pieces >= 2 || return nothing
    _extract_plate_programs(Expr(ast.head, ast.args[1], Expr(:block, out...)); caches = true)
end
