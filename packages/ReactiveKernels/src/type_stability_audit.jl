# Typed-IR audit of prepared programs: the code half of the type-stability check
# (`type_stability.jl`), and the gate the RK and RKPPL suites hold RK's own
# lowering to (`test/type_stability_audit.jl`, `test/test_type_stability.jl`).
# `_code_findings(f, argtypes; recurse)` infers and optimizes `f` for concrete
# argument types and reports, in the body and in every statically invoked
# callee that `recurse` accepts:
#
# - `:nonconcrete`: a used value whose inferred type is not concrete. A small
#   union of concrete types (`iterate`'s `Union{Nothing,Tuple{...}}`) is
#   accepted, an array of non-concrete elements is not;
# - `:dynamic`: a call Julia dispatches at run time (not a builtin), including
#   a splatted `Core._apply_iterate` call.
#
# Statements on a path that cannot return (throw paths) are skipped, and so is
# an unused call's result, whose inferred type Julia widens to `Any`. A
# non-concrete value whose arguments are all concrete is the source of the
# instability and is reported as `:root`. Statements inlined from a call chain
# in `_CODE_FINDINGS_JUSTIFIED` are exempt; each entry carries its
# justification. So are the statements of an expansion of Julia's logging
# macros (`_code_logging`), and a non-concrete value that an inlined function of
# Julia's own keeps to itself (`_code_julia_private`). The audit does not enter
# a deliberate dynamic boundary of RK's own; it audits the call the boundary
# makes instead (`_code_boundary_calls`). A finding records where its statement
# was written (`_code_frames`): after inlining, its method alone does not say.
# It also records the calls through which the audit reached that method from the
# audited call (`_CodeCall`): a callee's own frames do not say which statement
# of the prepared program calls it, nor with which argument types. A recursion
# whose argument types grow at every call is followed for a few calls only
# (`_code_outgrows`).

# One frame of a statement's source: a function or a macro expansion, and the
# line it was written on.
struct _CodeFrame
    name::Symbol
    file::Symbol
    line::Int
end

Base.show(io::IO, f::_CodeFrame) = print(io, f.name, " @ ", f.file, ":", f.line)

# A call the audit followed into a callee: the statement of method `method`
# that invokes it. `statement` is the signature the callee is compiled and
# audited for (`invoke f(::A, ::B)`); `arguments` is the call's own argument
# types in that form where they differ, as when Julia compiles a method for
# wider types than the call passes (`Vararg{Any}` for pass-through varargs),
# and empty otherwise. In a body RK generates, `location` includes the scope of
# the value whose statement makes the call (`rk:<name>`, `_source_scope`).
struct _CodeCall
    method::String
    statement::String
    arguments::String
    location::Vector{_CodeFrame} # innermost first
    index::Int # source statement in the caller's inferred body
    _CodeCall(method, statement, arguments, location, index) =
        new(_field(String, method), _field(String, statement), _field(String, arguments),
            _field(Vector{_CodeFrame}, location), _field(Int, index))
end

_CodeCall(method, statement, arguments, location) =
    _CodeCall(method, statement, arguments, location, 0)

Base.:(==)(a::_CodeCall, b::_CodeCall) =
    a.method == b.method && a.statement == b.statement &&
    a.arguments == b.arguments && a.location == b.location && a.index == b.index
Base.hash(c::_CodeCall, h::UInt) =
    hash((c.method, c.statement, c.arguments, c.location, c.index), hash(_CodeCall, h))

struct _CodeFinding
    kind::Symbol
    method::String
    index::Int
    type::Any
    statement::String
    location::Vector{_CodeFrame} # innermost first
    calls::Vector{_CodeCall} # from the audited call to `method`, outermost first
    _CodeFinding(kind, method, index, type, statement, location, calls) =
        new(_field(Symbol, kind), _field(String, method), _field(Int, index), type,
            _field(String, statement), _field(Vector{_CodeFrame}, location),
            _field(Vector{_CodeCall}, calls))
end

_CodeFinding(kind, method, index, type, statement, location) =
    _CodeFinding(kind, method, index, type, statement, location, _CodeCall[])

function Base.show(io::IO, f::_CodeFinding)
    print(io, f.kind, " in ", f.method, " %", f.index, " :: ", f.type, "  ", f.statement)
    isempty(f.location) || print(io, "  at ", first(f.location))
end

const _CODE_FINDINGS_MAX_UNION = 4

# RK-introduced residue that stays, with the reason it stays (decision
# `1hui2qi`: fix every site or justify it explicitly). Each entry is a call
# chain; a statement whose inlining chain contains all of its names, in any
# order, is exempt. A former entry, the Julia 1.12+ `hasmethod` →
# `to_tuple_type` loop of the guarded source call, is gone since its method
# query is `Core._hasmethod` on the complete signature.
#
# - `_concurrent_shared_table` (shared_cell_calls.jl): the table that a
#   scheduled prefix's chunks share for one shared call. The generated body
#   creates its slot before any cell has typed the call's arguments, so the
#   slot holds the table untyped, and each shared cell reads it once, under the
#   lock it takes anyway; the read returns the typed table.
# - `_ad_backend_call` (ad_derivative_kernels.jl): a derivative kernel's call of
#   its AD backend, whose code is not the kernel's. It is a boundary below, and
#   named here for where the compiler inlines it.
# - `_into_seen` (prepare_into.jl): what the search for a shared array has seen in
#   nested data. Julia's `IdSet` keeps its entries untyped. They are only compared
#   by identity, which dispatches nothing, and none is read back, so no value of the
#   program comes from there. The function does nothing else.
const _CODE_FINDINGS_JUSTIFIED = ((:_concurrent_shared_table,), (:_ad_backend_call,), (:_into_seen,))

# RK's deliberate dynamic boundaries: functions of RK's own that a prepared
# program calls with concretely typed operands, and that hand those operands on
# to a call they dispatch at run time, once per call of the program, never per
# value. The one such boundary is the launcher of a prefix plate's scheduled cells
# (`_scheduled_prefix_cells`, `native_scheduling.jl`). Its own body is not the
# program's code: its run-time dispatch is the boundary itself. What it
# dispatches to is the program's code, so the audit enters that instead, for
# the operand types the program's statement passes. For an `invoke` statement
# of `ci` that calls a function of type `F`, `_code_boundary_calls` returns the
# signatures of the calls the boundary makes, or `nothing` if `F` is not a
# boundary; each boundary defines its method beside its own definition. The
# same hook follows callbacks through Julia's own higher-order methods without
# auditing those methods' implementation, and ends the audit at a derivative
# kernel's call of its AD backend (`_ad_backend_call`,
# `ad_derivative_kernels.jl`), which has no targets. Targets still obey
# `recurse`.
_code_boundary_calls(@nospecialize(F), ci, statement) = nothing

# Dict's lazy default is client code even though get! itself is Julia's code.
# In particular, the serial shared-cell table nests two such callbacks. Their
# concrete result types do not prove that the callbacks' bodies are concrete.
function _code_boundary_calls(::Type{typeof(get!)}, ci, statement)
    length(statement.args) == 5 || return nothing
    mi = _code_method_instance(statement)
    mi !== nothing && mi.def isa Method && mi.def.module === Base || return nothing
    F = _code_argument_type(ci, statement.args[3])
    D = _code_argument_type(ci, statement.args[4])
    # The type of a type is no `DataType` from Julia 1.14 on.
    (F isa DataType || Base.isType(F)) && F <: Union{Function,Type} && D <: Dict || return nothing
    target = Tuple{F}
    Core._hasmethod(target) ? (target,) : ()
end

_code_widen(@nospecialize(T)) = Core.Compiler.widenconst(T)

function _code_stable(@nospecialize(T))
    T === Union{} && return true
    if T isa Union
        members = Base.uniontypes(T)
        return length(members) <= _CODE_FINDINGS_MAX_UNION && _all_of(_code_stable, members)
    end
    Base.isType(T) && return true
    T isa DataType || return false
    T <: Type && return true
    isconcretetype(T) || return false
    T <: AbstractArray && return _code_stable(eltype(T))
    true
end

function _code_successors(code, types, i)
    statement = code[i]
    statement isa Core.ReturnNode && return Int[]
    statement isa Core.GotoNode && return [statement.label]
    statement isa Core.GotoIfNot && return [i + 1, statement.dest]
    if isdefined(Core, :EnterNode) && statement isa getfield(Core, :EnterNode)
        return [i + 1, statement.catch_dest]
    end
    statement isa Expr && statement.head === :enter && return [i + 1, statement.args[1]]
    types[i] === Union{} && return Int[]
    i < length(code) ? [i + 1] : Int[]
end

# Statements from which a value-returning `return` is reachable.
function _code_returning(ci::Core.CodeInfo)
    code, types = ci.code, ci.ssavaluetypes
    n = length(code)
    next = _runtime_collect(_code_successors(code, types, i) for i in 1:n)
    live = [code[i] isa Core.ReturnNode && isdefined(code[i], :val) for i in 1:n]
    changed = true
    while changed
        changed = false
        for i in n:-1:1
            live[i] && continue
            if _any_of(s -> 1 <= s <= n && live[s], next[i])
                live[i] = changed = true
            end
        end
    end
    live
end

# Record statement j as a reader of each tracked SSA value in its operands.
function _code_reads!(readers, j, @nospecialize(x))
    if x isa Core.SSAValue
        uses = get(readers, x.id, nothing)
        uses === nothing || push!(uses, j)
    elseif x isa Expr
        foreach(a -> _code_reads!(readers, j, a), x.args)
    elseif x isa Core.PhiNode
        foreach(i -> isassigned(x.values, i) && _code_reads!(readers, j, x.values[i]),
                eachindex(x.values))
    elseif x isa Core.PhiCNode
        foreach(a -> _code_reads!(readers, j, a), x.values)
    elseif x isa Core.PiNode || x isa Core.UpsilonNode || x isa Core.ReturnNode
        isdefined(x, :val) && _code_reads!(readers, j, x.val)
    elseif x isa Core.GotoIfNot
        _code_reads!(readers, j, x.cond)
    end
    nothing
end

# Collect uses once per body, only for values the audit could report. A
# concrete body needs no operand walk. A constant return can have an SSA
# count instead of a type vector, so check the statement before indexing it.
function _code_unstable_readers(ci::Core.CodeInfo, live)
    readers = Dict{Int,Vector{Int}}()
    for (i, statement) in enumerate(ci.code)
        live[i] && _code_valued(statement) || continue
        _code_stable(_code_widen(ci.ssavaluetypes[i])) || (readers[i] = Int[])
    end
    isempty(readers) && return readers
    for (j, statement) in enumerate(ci.code)
        _code_reads!(readers, j, statement)
    end
    readers
end

_code_argument_type(ci, x::Core.SSAValue) = _code_widen(ci.ssavaluetypes[x.id])
_code_argument_type(ci, x::Core.Argument) = _code_widen(ci.slottypes[x.n])
_code_argument_type(ci, x::GlobalRef) =
    isdefined(x.mod, x.name) ? Core.Typeof(getglobal(x.mod, x.name)) : Any
_code_argument_type(ci, x::QuoteNode) = Core.Typeof(x.value)
_code_argument_type(ci, x) = Core.Typeof(x)

_code_callee(ci, f::GlobalRef) = isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : nothing
function _code_callee(ci, f::Core.SSAValue)
    T = _code_widen(ci.ssavaluetypes[f.id])
    Base.issingletontype(T) ? T.instance : nothing
end
_code_callee(ci, f::QuoteNode) = f.value
_code_callee(ci, f) = f

function _code_dynamic(ci, statement::Expr)
    statement.head === :call || return false
    f = _code_callee(ci, statement.args[1])
    f isa Core.Builtin || return true
    f === Core._apply_iterate || f === Core._call_latest
end

_code_call_arguments(statement::Expr) =
    statement.head === :invoke ? statement.args[3:end] :
    statement.head === :call ? statement.args[2:end] : Any[]

_code_valued(statement) =
    statement isa Expr && statement.head in (:call, :invoke, :new, :foreigncall, :splatnew) ||
    statement isa Core.PhiNode || statement isa Core.PiNode || statement isa GlobalRef

# Julia 1.14 also embeds resolved global bindings in optimized IR. Query
# the inferred partition, preserving its world, rather than the current global.
@static if isdefined(Core.Compiler, :partition_singleton)
    _code_callee(ci, x::Core.BindingPartition) = Core.Compiler.partition_singleton(x)
    _code_argument_type(ci, x::Core.BindingPartition) = Core.Compiler.partition_rt_widened(x)
    _code_valued(::Core.BindingPartition) = true
end

function _code_method_instance(statement::Expr)
    mi = statement.args[1]
    isdefined(Core, :CodeInstance) && mi isa Core.CodeInstance && (mi = mi.def)
    mi isa Core.MethodInstance ? mi : nothing
end

_code_label(m::Method) = string(m.module, ".", m.name, " @ ", m.file, ":", m.line)

# A statement as a reader recognizes it: a statically invoked call as the
# signature it calls (`invoke f(::Vector{Float64}, ::Float64)`), anything else
# unquoted (`%2 * _2`).
function _code_statement_text(statement)
    if statement isa Expr && statement.head === :invoke
        mi = _code_method_instance(statement)
        mi === nothing || return "invoke " * _code_signature_text(mi.specTypes)
    end
    _runtime_call(sprint, Base.show_unquoted, statement)::String
end

function _code_signature_text(@nospecialize(tt))
    tt = Base.unwrap_unionall(tt)
    tt isa DataType && tt <: Tuple && !isempty(tt.parameters) || return string(tt)
    F, arguments = tt.parameters[1], tt.parameters[2:end]
    callee = F isa DataType && Base.issingletontype(F) && F <: Function ?
        string(F.instance) : "(::$F)"
    # Printed, not joined: a string joined from values of unknown type may be
    # annotated, and that code is discarded with other packages' strings.
    io = IOBuffer()
    print(io, callee, "(")
    for (k, T) in enumerate(arguments)
        print(io, k == 1 ? "::" : ", ::", T)
    end
    print(io, ")")
    String(take!(io))
end

# The call `statement` of `ci` makes into `mi`, from the method labelled
# `method`: the argument types it passes are written out only where they
# differ from the signature `mi` is compiled for.
function _code_call(ci::Core.CodeInfo, statement::Expr, mi::Core.MethodInstance,
                    method::String, frames, index)
    passed = Tuple{Any[_code_argument_type(ci, x) for x in statement.args[2:end]]...}
    arguments = passed == mi.specTypes ? "" : _code_signature_text(passed)
    _CodeCall(method, _code_statement_text(statement), arguments, frames, index)
end

_code_frame_name(m::Core.MethodInstance) = _code_frame_name(m.def)
_code_frame_name(m::Method) = m.name
_code_frame_name(m) = m

_code_frame_name(m::Core.CodeInstance) = _code_frame_name(m.def)

_code_frame(@nospecialize(method), file, line) =
    _CodeFrame(Symbol(_code_frame_name(method)), Symbol(file), Int(line))

# The source of statement `i`, innermost frame first: the function it was
# written in, each function that was inlined into, and the macro expansions in
# between (needs the code inferred with `debuginfo = :source`). A frame of a body
# RuntimeGeneratedFunctions generates has no line, `none:0`. From Julia 1.12 the
# frames are the `DebugInfo` line tables and inlining edges, which the compiler's
# own walk (`append_scopes!`) lists outermost first; before, a `LineInfoNode`
# chain from the innermost frame.
_code_frames(ci::Core.CodeInfo, i) = _code_frames!(_CodeFrame[], nothing, ci, i)

# The same, with the module of each frame's function in `modules`, or `nothing`
# for a macro expansion where the debug info does not say (from Julia 1.12).
function _code_frames!(frames, modules, ci::Core.CodeInfo, i)
    if isdefined(ci, :debuginfo)
        scopes = Base.IRShow.LineInfoNode[]
        Base.IRShow.append_scopes!(scopes, i, ci.debuginfo, nothing)
        for node in Iterators.reverse(scopes)
            push!(frames, _code_frame(node.method, node.file, node.line))
            modules === nothing || push!(modules, _code_frame_module(node.method))
        end
        return frames
    end
    location = ci.codelocs[i]
    while location != 0
        node = ci.linetable[location]
        push!(frames, _code_frame(node.method, node.file, node.line))
        modules === nothing || push!(modules, node.module)
        location = node.inlined_at
    end
    frames
end

_code_frame_module(m::Core.CodeInstance) = _code_frame_module(m.def)
_code_frame_module(m::Core.MethodInstance) = _code_frame_module(m.def)
_code_frame_module(m::Method) = m.module
_code_frame_module(m) = nothing

# The inlined call of a function of Julia's own (Base, Core, a standard library)
# that statement `i` belongs to: that function's name and the frames that call
# it. `nothing` for a statement written in any other function, also in one that
# such a call calls back. A macro expansion belongs to the function it is in.
function _code_julia_call(ci::Core.CodeInfo, i)
    frames, modules = _CodeFrame[], Union{Nothing,Module}[]
    _code_frames!(frames, modules, ci, i)
    depth = 0
    for (k, m) in enumerate(modules)
        m === nothing && continue
        _julia_own_module(m) || break
        depth = k
    end
    # A body that is Julia's own throughout was audited by name, not inlined.
    0 < depth < length(frames) || return nothing
    (frames[depth].name, frames[depth+1:end])
end

# Whether value `i` belongs to an inlined call of a function of Julia's own and
# only that call reads it. The audit does not enter such a function where Julia
# calls it, and whether Julia inlines it instead is no property of the program:
# the untyped buffer of the `Channel` that `@sync` makes, or of the `IdDict` that
# `deepcopy` makes, is then a statement of the caller, and was reported as the
# caller's (snag `largest-eigenval-0e9032d8`: KrylovKit's Lanczos solver, which
# `rk_try_largest_eigenvalue` calls). A value that the caller or another call
# reads is the caller's own. This is about values only: the audit reports a call
# dispatched at run time wherever it is written.
function _code_julia_private(ci::Core.CodeInfo, i, uses)
    call = _code_julia_call(ci, i)
    call === nothing && return false
    all(j -> _code_julia_call(ci, j) == call, uses)
end

_code_justified(frames) = let chain = (f.name for f in frames)
    any(entry -> all(in(chain), entry), _CODE_FINDINGS_JUSTIFIED)
end

# Base's logging source, where the code its logging macros (`@debug`, `@info`,
# `@warn`, `@error`, `@logmsg`) expand to is written.
const _LOGGING_SOURCES = Set{Symbol}(m.file for m in methods(Base.CoreLogging.logmsg_code))

# Whether a statement with these frames belongs to an expansion of Julia's
# logging macros. That code is Julia's own, written into the caller's body by
# the macro, and it dispatches at run time by design: the logger is a dynamically
# scoped `AbstractLogger`, and `shouldlog` and `handle_message` are called in the
# latest world. It runs only when its log statement is reached, and dispatches
# only when a logger accepts the record, so no client can make it concrete.
# The audit therefore treats it as it treats the bodies of Julia's own
# functions, which it never enters. This covers the record's message and
# fields, which run only for an accepted record. Measured on Julia 1.10.12,
# 1.12.7 and 1.13.1 (snag `type-stability-a-a6941de1`: the `@debug` calls on
# the underflow branches of SpecialFunctions' `beta_inc` refused a
# negative-binomial likelihood at `type_stability_level = :all`).
_code_logging(frames) =
    any(f -> f.name === Symbol("macro expansion") && f.file in _LOGGING_SOURCES, frames)

function _within_module(m::Module, root::Module)
    while true
        m === root && return true
        parent = parentmodule(m)
        parent === m && return false
        m = parent
    end
end

"""
    _rk_or_generated(modules...) -> predicate

Recurse into ReactiveKernels (and its submodules), into the bodies RK
generates (`RuntimeGeneratedFunctions`), and into methods of `modules`, the
authoring modules of the audited kernels.
"""
function _rk_or_generated(modules::Module...)
    m -> _within_module(m.module, @__MODULE__) ||
         nameof(m.module) === :RuntimeGeneratedFunctions ||
         any(root -> _within_module(m.module, root), modules)
end

# A function may call itself with a type built from its own argument's type:
# `nest(x, acc, n) = n == 0 ? sum(x) : nest(x, (n, acc), n - 1)`. The call ends
# with `n`, and Julia compiles only the signatures it reaches, but by the types
# alone there is always another signature. So the audit does not enter a call
# whose signature outgrows one of the same method that the audit is inside of,
# once it outgrows `_CODE_FINDINGS_MAX_GROWTH` of those entered during that
# recursion (snag `type-audit-growi-e1152d8a`). Counting only the signatures the
# audit is inside of would let a body with several such calls, which inlining
# multiplies, reach a power of that number. Every level has the same source, so
# the audited levels already name its statements.
#
# A signature outgrows another if every argument's type has each type name and
# value at least as often as there, and at least one more often. Recursions that
# end by their types do not grow in this sense and are followed to their end:
# - one that takes a tuple apart, also while another argument collects its
#   results: the tuple loses an entry at every call;
# - a generated program that calls another: one method runs all of them, but the
#   type of each holds its own id.
# An `Int` in a type counts once per 32. A recursion over the positions of a
# tuple (`Val(1)`, `Val(2)`, ...) ends at the tuple's length, but looks the same
# as one without end, so the audit follows it for the first 31.
#
# With this every audit ends. A program's types hold finitely many names and
# values other than `Int`s, and one set of counts fits finitely many signatures.
# So a path without end would hold a sequence of signatures of one method, each
# of which outgrows all before it (Dickson's lemma).
const _CODE_FINDINGS_MAX_GROWTH = 3

# Add to `counts` how often each type name and value occurs in `x`.
_code_count!(counts, @nospecialize(x)) = _code_tally!(counts, x, 1)
_code_count!(counts, x::Int) =
    _code_tally!(counts, Int, Int(min(unsigned(abs(x)) >> 5, UInt(1) << 40)))
function _code_count!(counts, @nospecialize(x::DataType))
    _code_tally!(counts, x.name, 1)
    for p in x.parameters
        _code_count!(counts, p)
    end
end
function _code_count!(counts, @nospecialize(x::Tuple))
    for i in 1:nfields(x)
        _code_count!(counts, getfield(x, i))
    end
end
_code_count!(counts, @nospecialize(x::Union)) = (_code_count!(counts, x.a); _code_count!(counts, x.b))
_code_count!(counts, @nospecialize(x::UnionAll)) = (_code_count!(counts, x.var); _code_count!(counts, x.body))
_code_count!(counts, x::TypeVar) = (_code_count!(counts, x.lb); _code_count!(counts, x.ub))
function _code_count!(counts, x::Core.TypeofVararg)
    isdefined(x, :T) && _code_count!(counts, x.T)
    isdefined(x, :N) && _code_count!(counts, x.N)
end
_code_tally!(counts::IdDict{Any,Int}, @nospecialize(label), n::Int) =
    (counts[label] = get(counts, label, 0)::Int + n; nothing)

# Counts in which an `Int` weighs its value instead of one per 32.
struct _CodeValueCounts
    counts::IdDict{Any,Int}
end
_code_tally!(values::_CodeValueCounts, @nospecialize(label), n::Int) =
    _code_tally!(values.counts, label, n)
_code_count!(values::_CodeValueCounts, x::Int) =
    _code_tally!(values, Int, Int(min(unsigned(abs(x)), UInt(1) << 40)))

# The counts of each argument of signature `tt` of `method`, the function
# itself first. The arguments a `Vararg` collects count together.
function _code_signature_counts(method::Method, @nospecialize(tt), values::Bool = false)
    counts = IdDict{Any,Int}[IdDict{Any,Int}() for _ in 1:method.nargs]
    parameters = (Base.unwrap_unionall(tt)::DataType).parameters
    for i in 1:length(parameters)
        c = counts[min(i, length(counts))]
        _code_count!(values ? _CodeValueCounts(c) : c, parameters[i])
    end
    counts
end

function _code_outgrows(new::Vector{IdDict{Any,Int}}, old::Vector{IdDict{Any,Int}})
    more = false
    for i in _shared_indices(new, old)
        for (label, n) in old[i]
            get(new[i], label, 0)::Int >= n || return false
        end
        for (label, n) in new[i]
            more |= n > get(old[i], label, 0)::Int
        end
    end
    more
end

# Whether translating the call `tt` inside the calls `inside`, the signatures
# being translated, has no end: `nothing`, or the reason and the place in
# `inside` of the first call of the same method. An export writes the code of
# every call it meets. A recursion that a value of the running program ends has
# no last call by its types, so there is always another one to write. The audit
# leaves such a call out after a few levels. An export has to refuse it, and only
# once `tt` equals or outgrows `levels` calls of its method that it is inside of.
# Before that, the recursion may still end:
# - by its types, as one that collects a tuple up to a given length;
# - by a value the export knows, as a literal count in JavaScript.
# Each level costs more than the one before where the types grow: with 100 levels,
# the refusal of two helpers that call each other took minutes in FlatPPL.
function _translation_endless(inside::Vector{Any}, @nospecialize(tt), levels::Int = 50)
    length(inside) >= levels || return nothing
    method = try which(tt) catch; return nothing end
    counts, repeated, calls = _code_signature_counts(method, tt), 0, Int[]
    for (k, S) in enumerate(inside)
        S <: method.sig || continue
        push!(calls, k)
        repeated += S === tt || _code_outgrows(counts, _code_signature_counts(method, S))
    end
    repeated >= levels || return nothing
    reason = inside[last(calls)] === tt ?
        "calls itself with the same argument types at every call, " * _signature_types(tt) :
        "calls itself with argument types that grow at every call: " *
            join((_signature_types(inside[k]) for k in calls[1:3]), ", then ") * " and so on"
    (reason, first(calls))
end
function _signature_types(@nospecialize(tt))
    parameters = (Base.unwrap_unionall(tt)::DataType).parameters
    text = "`("
    for i in 2:length(parameters)
        text *= (i == 2 ? "::" : ", ::") * string(parameters[i])::String
    end
    text * ")`"
end

# The audit's calls of one method, from entering a signature of it until leaving
# that one: the signatures it is inside of, outermost first, and all it entered.
struct _CodeRecursion
    inside::Vector{Any}
    entered::Vector{Any}
end
_CodeRecursion() = _CodeRecursion(Any[], Any[])

# The signatures entered so far, the recursion of each method, and the counts
# taken, by signature. Those are `Vector{IdDict{Any,Int}}`s in a table of `Any`:
# storing a value in an `IdDict` with a `Vector` value type compiles a `convert`
# of any value to that `Vector`, so StaticArrays' `convert` methods would
# discard the audit's cached code, and with it that of every caller.
struct _CodePath
    seen::Base.IdSet{Any}
    recursions::IdDict{Method,_CodeRecursion}
    counts::IdDict{Any,Any}
end
_CodePath() = _CodePath(Base.IdSet{Any}(), IdDict{Method,_CodeRecursion}(), IdDict{Any,Any}())

# Whether the audit leaves out the call of `method` with signature `tt`.
function _code_growing(path::_CodePath, recursion::_CodeRecursion, method::Method,
                       @nospecialize(tt))
    # Only a method this deep in calls of itself has its signatures counted.
    length(recursion.entered) >= _CODE_FINDINGS_MAX_GROWTH || return false
    _code_outgrown(path, recursion.inside, method, tt) > 0 &&
        _code_outgrown(path, recursion.entered, method, tt) >= _CODE_FINDINGS_MAX_GROWTH
end

# How many of `signatures` the signature `tt` outgrows. A loop, not a closure:
# Julia would compile one again for every signature it is called with.
function _code_outgrown(path::_CodePath, signatures::Vector{Any}, method::Method,
                        @nospecialize(tt))
    n = 0
    for s in signatures
        n += _code_outgrows(_code_counts(path, method, tt), _code_counts(path, method, s))
    end
    n
end

function _code_counts(path::_CodePath, method::Method, @nospecialize(tt))
    counts = get(path.counts, tt, nothing)
    counts === nothing || return counts::Vector{IdDict{Any,Int}}
    taken = _code_signature_counts(method, tt)
    path.counts[tt] = taken
    taken
end

"""
    _code_findings(f, argtypes; recurse = _rk_or_generated()) -> Vector{_CodeFinding}

Audit `f` called with arguments of types `argtypes`, recursing into every
statically invoked callee whose method `recurse` accepts. A callee compiled
for one signature is audited once, through the first call that reaches it. A
recursion whose argument types grow at every call is audited for its first few
signatures (`_CODE_FINDINGS_MAX_GROWTH`).
"""
_code_findings(@nospecialize(f), @nospecialize(argtypes); recurse = _rk_or_generated()) =
    _code_audit!(_CodeFinding[], _CodePath(), Base.signature_type(f, argtypes), "call",
                 recurse)

# Audit the signature `tt` of `method`, a callee, unless the audit has entered
# it before or its recursion only grows.
function _code_audit_callee!(found, path, method::Method, @nospecialize(tt), recurse)
    tt in path.seen && return found
    recursion = get!(_CodeRecursion, path.recursions, method)
    _code_growing(path, recursion, method, tt) && return found
    push!(recursion.inside, tt)
    push!(recursion.entered, tt)
    _code_audit!(found, path, tt, _code_label(method), recurse)
    pop!(recursion.inside)
    isempty(recursion.inside) && empty!(recursion.entered)
    found
end

function _code_audit!(found, path, @nospecialize(tt), where, recurse)
    push!(path.seen, tt)
    for (ci, _) in _code_typed_by_type(tt; optimize = true, debuginfo = :source)
        ci isa Core.CodeInfo || continue
        live = _code_returning(ci)
        readers = _code_unstable_readers(ci, live)
        for (i, statement) in enumerate(ci.code)
            live[i] || continue
            # A return produces no SSA value or call to audit; its operand's
            # producer is checked separately. Julia can synthesize a lone
            # constant return with an SSA count instead of a type vector.
            statement isa Core.ReturnNode && continue
            uses = get(readers, i, nothing)
            unstable = uses !== nothing && !isempty(uses)
            dynamic = statement isa Expr && _code_dynamic(ci, statement)
            unstable && !dynamic && _code_julia_private(ci, i, uses) && (unstable = false)
            mi = statement isa Expr && statement.head === :invoke ?
                _code_method_instance(statement) : nothing
            callee = mi === nothing ? nothing : mi.def
            boundary = callee isa Method ?
                _code_boundary_calls(Base.unwrap_unionall(mi.specTypes).parameters[1],
                                     ci, statement) : nothing
            recursing = boundary === nothing && callee isa Method && recurse(callee)
            # The exemptions read the statement's debug info, so only for a
            # statement the audit would report or enter.
            unstable || dynamic || recursing || boundary !== nothing || continue
            frames = _code_frames(ci, i)
            (_code_justified(frames) || _code_logging(frames)) && continue
            T = _code_widen(ci.ssavaluetypes[i])
            if unstable
                root = statement isa Expr && statement.head in (:call, :invoke) &&
                    all(x -> _code_stable(_code_argument_type(ci, x)),
                        _code_call_arguments(statement))
                push!(found, _CodeFinding(root ? :root : :nonconcrete, where, i, T,
                                          _code_statement_text(statement), frames))
            end
            dynamic && push!(found, _CodeFinding(:dynamic, where, i, T,
                                                 _code_statement_text(statement), frames))
            first_new = length(found) + 1
            recursing && _code_audit_callee!(found, path, callee, mi.specTypes, recurse)
            if boundary !== nothing
                for target in boundary
                    method = which(target)
                    recurse(method) || continue
                    _code_audit_callee!(found, path, method, target, recurse)
                end
            end
            # Formatting a compiled call signature can traverse large types.
            # Keep auditing every callee, but describe the call only if that
            # traversal found something to report. Each finding owns its path;
            # unwinding prepends callers in the same outermost-first order.
            if first_new <= length(found)
                call = _code_call(ci, statement, mi, where, frames, i)
                for j in first_new:length(found)
                    pushfirst!(found[j].calls, call)
                end
            end
        end
    end
    found
end
