# Where the structured method form and kernels meet: a kernel as a callee of a
# procedure, and a procedure as one kernel. `Procedures` itself needs only
# `Base`; this file is the part that knows both.

"""
    KernelCallee(spec::KernelSpec; have, want, bound = (;), name, prepared, results)

A kernel as a callee of a [`Procedures.Procedure`](@ref): the cut of `spec`
from the ports `have` to the ports `want`, by default its own boundary. A
`Procedures.Call` gives the HAVE values in order and takes one output per WANT
name in order. The result types are those of the prepared kernel for the
types of the arguments. `bound` gives inputs their values once and for all, as
in [`prepare`](@ref): a model with its data.

A caller that has the kernel prepared already passes it as `prepared`: the
[`prepare`](@ref) of the same cut and the same `bound`, so nothing is prepared
again. `results`, a tuple of one type per WANT name, says what it returns for
the arguments it is called with. The types are then not inferred, and nothing
checks them.
"""
struct KernelCallee <: Procedures.Callee
    name::Symbol
    spec::KernelSpec
    prepared::Any
    inputs::Tuple{Vararg{Symbol}}
    bound::NamedTuple
    results::Union{Nothing,Tuple}
    # The types of a kernel, of its cut and of its data have its names. Nothing
    # here is compiled again for each of them.
    KernelCallee(name::Symbol, @nospecialize(spec::KernelSpec), @nospecialize(prepared), @nospecialize(inputs::Tuple),
                 @nospecialize(bound::NamedTuple), @nospecialize(results)) = new(name, spec, prepared, inputs, bound, results)
end
KernelCallee(@nospecialize(spec::KernelSpec); bound::NamedTuple = NamedTuple(), have = nothing, want = nothing,
             name::Union{Symbol,Nothing} = nothing, prepared = nothing,
             results::Union{Nothing,Tuple{Vararg{Type}}} = nothing) =
    _kernel_callee(spec, bound, have, want, name, prepared, results)
_same_ports(ports, names::Vector{Symbol}) =
    length(ports) == length(names) && _all_of(k -> ports[k] === names[k], eachindex(names))
_port_list(@nospecialize(ports)) = ports isa Union{Symbol,Value} ? Any[ports] : collect(Any, ports)
function _kernel_callee(@nospecialize(spec::KernelSpec), @nospecialize(bound::NamedTuple), @nospecialize(have),
                        @nospecialize(want), name::Union{Symbol,Nothing}, @nospecialize(prepared), @nospecialize(results))
    data = collect(Symbol, keys(bound))
    all_have, all_want = getfield(spec, :have_names), getfield(spec, :want_names)
    ports = append!((have === nothing ? Any[n for n in all_have if !(n in data)] : _port_list(have))::Vector{Any}, data)
    wanted = want === nothing ? all_want : _port_list(want)
    # A kernel that is this cut already is not cut again.
    view = _same_ports(ports, all_have) && _same_ports(wanted, all_want) ? spec : _extract(_without_signature(spec), ports, wanted)
    ports, wanted = getfield(view, :have_names), getfield(view, :want_names)
    isempty(wanted) && throw(Procedures.ProcedureError("a kernel callee needs at least one WANT name"))
    free = filter(!in(data), ports)
    name = something(name, Symbol(join(wanted, "_")))
    if prepared === nothing
        prepared = prepare(view; have = ports, bound, want = length(wanted) == 1 ? only(wanted) : wanted)
    elseif !(prepared isa PreparedKernel && Symbol[v.name for v in inputs(prepared)] == free &&
             Symbol[v.name for v in outputs(prepared)] == wanted)
        throw(Procedures.ProcedureError("the kernel `", name, "` takes ", Tuple(free), " and gives ", Tuple(wanted),
            "; `prepared` is not `prepare` of that cut"))
    end
    results === nothing || length(results) == length(wanted) || throw(Procedures.ProcedureError(
        "the kernel `", name, "` gives ", length(wanted), " values, and `results` has ", length(results), " types"))
    KernelCallee(name, view, prepared, Tuple(free), bound, results)
end
Base.show(io::IO, c::KernelCallee) = print(io, "KernelCallee(", c.name, ": ", c.spec, ")")

Procedures.callee_name(c::KernelCallee) = c.name
Procedures.callable(c::KernelCallee, externals) = c.prepared
Procedures.by_value(f::Function, calls) = _owned_function(f, calls)
function Procedures.output_types(c::KernelCallee, inputs::Tuple)
    length(inputs) == length(c.inputs) || throw(Procedures.ProcedureError("the kernel `", c.name,
        "` takes ", length(c.inputs), " values (", _join_text(c.inputs, ", "), "), not ", length(inputs)))
    c.results === nothing || return c.results
    Procedures._split_outputs(c.name, Base.promote_op(c.prepared, inputs...), length(c.spec.want_names), inputs)
end

# What a kernel's statement calls for a callee: a child kernel is spliced as
# any kernel call is, a function is captured, and so is a kernel with bound data.
_procedure_binding(c::KernelCallee, externals) = isempty(c.bound) ? c.spec : c.prepared
_procedure_binding(c::Procedures.FunctionCallee, externals) = c.f
_procedure_binding(c::Procedures.Mapped, externals) = Procedures.MappedFunction(
    _mapped_binding(c.callee, externals), c.mapped)
_mapped_binding(c::KernelCallee, externals) = c.prepared
function _mapped_binding(c, externals)
    f = _procedure_binding(c, externals)
    f isa KernelSpec ? KernelCallee(f).prepared : f
end
function _procedure_binding(c::Procedures.External, externals)
    haskey(externals, c.name) || throw(Procedures.ProcedureError("the open call `", c.name,
        "` needs a kernel or a function: pass `externals = (; ", c.name, " = …)`"))
    externals[c.name]
end

# A mapped call as the loop it stands for: every slice is read, the callee is
# called on it, and its results are stored. A kernel's generators take a loop
# with a kernel in it, and know no function that maps another one. A callee that
# returns a tuple as one value stays a mapped function, which is native Julia only.
@traceable _column_count(x) = size(x, 2)
@traceable _page_count(x) = size(x, 3)
@traceable _volume_count(x) = size(x, 4)
const _SLICE_COUNTS = map(f -> Procedures.FunctionCallee(_nameof(f), f), (length, _column_count, _page_count, _volume_count))
@traceable _numbers_like(r, n) = fill(zero(r), n)
@traceable _columns_like(r, n) = zeros(eltype(r), length(r), n)
@traceable _pages_like(r, n) = zeros(eltype(r), size(r, 1), size(r, 2), n)
@traceable _volumes_like(r, n) = zeros(eltype(r), size(r, 1), size(r, 2), size(r, 3), n)
const _STACKS_LIKE = map(f -> Procedures.FunctionCallee(_nameof(f), f), (_numbers_like, _columns_like, _pages_like, _volumes_like))
const _SAME_COUNT = Procedures.FunctionCallee(:same_count, ==)

function _fresh_variable!(types::Dict{Symbol,Type}, base, @nospecialize(T))
    name = Symbol(base)
    while haskey(types, name)
        name = Symbol(name, :_)
    end
    types[name] = T
    name
end

function _with_mapped_loops(p::Procedures.Procedure)
    types = Dict{Symbol,Type}(v.name => v.type for v in p.variables)
    fresh(base, @nospecialize(T)) = _fresh_variable!(types, base, T)
    lowered(block::Procedures.Block) = Procedures.Block(reduce(vcat, map(lowered, block); init = Procedures.Step[]))
    lowered(s::Procedures.Step) = Procedures.Step[Procedures.with_blocks(s, map(lowered, Procedures.blocks(s))...)]
    function lowered(s::Procedures.Call)
        s.callee isa Procedures.Mapped || return Procedures.Step[s]
        flags, stacked = s.callee.mapped, [types[n] for n in s.outputs]
        any(T -> T <: Tuple, stacked) && return Procedures.Step[s]
        steps, mapped = Procedures.Step[], [n for (n, m) in zip(s.inputs, flags) if m]
        counts = [fresh(string(n, "_slices"), Int) for n in mapped]
        for (c, n) in zip(counts, mapped)
            push!(steps, Procedures.Call(c, _SLICE_COUNTS[ndims(types[n])], n))
        end
        for c in counts[2:end]
            same = fresh("same_slices", Bool)
            push!(steps, Procedures.Call(same, _SAME_COUNT, (counts[1], c)), Procedures.Check(same, Procedures.MAPPED_LENGTHS))
        end
        count, some, position = counts[1], fresh("some_slices", Bool), fresh("slice", Int)
        push!(steps, Procedures.Positive(some, count), Procedures.Check(some, Procedures.MAPPED_EMPTY))
        given = [m ? fresh(string(n, "_slice"), Procedures._slice_type(types[n])) : n for (n, m) in zip(s.inputs, flags)]
        results = [fresh(string(n, "_result"), Procedures._slice_type(T)) for (n, T) in zip(s.outputs, stacked)]
        all_results = [fresh(string(n, "_all"), T) for (n, T) in zip(s.outputs, stacked)]
        pass = Procedures.Step[[Procedures.ReadSlice(g, n, position; dimension = ndims(types[n])) for (g, n, m) in zip(given, s.inputs, flags) if m];
            lowered(Procedures.Call(results, s.callee.callee, given))]
        stores = [Procedures.ReplaceSlice(all, all, position, r; dimension = ndims(T), in_place = true)
            for (all, r, T) in zip(all_results, results, stacked)]
        # Results that are arrays have the sizes of the first slice's, which runs
        # ahead of the loop: a target whose shapes are fixed knows them by then. So
        # do numbers that no literal gives, such as a `Float32`.
        ahead = any(T -> ndims(T) > 1 || !(eltype(T) <: Union{Bool,Int,Float64}), stacked)
        if ahead
            push!(steps, Procedures.Literal(position, 1))
            append!(steps, pass)
        else
            append!(steps, [Procedures.Literal(r, zero(types[r])) for r in results])
        end
        append!(steps, [Procedures.Call(all, _STACKS_LIKE[ndims(T)], (r, count)) for (all, r, T) in zip(all_results, results, stacked)])
        ahead && append!(steps, stores)
        [steps; Procedures.Repeat(count, [pass; stores]; index = position, first = ahead ? 2 : 1); Procedures.Assign(s.outputs, all_results)]
    end
    any(c -> c isa Procedures.Mapped, Procedures.callees(p)) || return p
    body = lowered(p.body)
    Procedures.Procedure(p.name; inputs = Pair{Symbol,Type}[n => types[n] for n in p.inputs], p.outputs, p.output_names, body, types)
end

# The copy of a value that a `Copy` step does not take, such as a list of arrays.
const _OWN_COPY = Procedures.FunctionCallee(:own_copy, _owned_copy)

# A call of a function that writes into an argument as two steps, a copy and the
# call on the copy: a procedure's meaning is by value, and a kernel has all steps
# in one statement.
function _with_own_arguments(p::Procedures.Procedure, externals)
    types = Dict{Symbol,Type}(v.name => v.type for v in p.variables)
    memo, changed = _StoreMemo(), false
    function own(block::Procedures.Block)
        steps = Procedures.Step[]
        for s in block
            _push_each!(steps, own(s))
        end
        Procedures.Block(steps)
    end
    own(s::Procedures.Step) = Procedures.Step[Procedures.with_blocks(s, map(own, Procedures.blocks(s))...)]
    function own(s::Procedures.Call)
        f = s.callee isa Procedures.Mapped ? nothing : _procedure_binding(s.callee, externals)
        written = _stored_positions(f, Any[types[n] for n in s.inputs], memo)
        isempty(written) && return Procedures.Step[s]
        changed, given, steps = true, copy(s.inputs), Procedures.Step[]
        for k in written
            n = s.inputs[k]
            simple = Procedures._copies(types[n])
            given[k] = _fresh_variable!(types, string(n, "_own"), simple ? types[n] : Base.promote_op(_owned_copy, types[n]))
            push!(steps, simple ? Procedures.Copy(given[k], n) : Procedures.Call(given[k], _OWN_COPY, n))
        end
        push!(steps, Procedures.Call(s.outputs, s.callee, given))
    end
    body = own(p.body)
    changed || return p
    Procedures.Procedure(p.name; inputs = Pair{Symbol,Type}[n => types[n] for n in p.inputs], p.outputs, p.output_names, body, types)
end

# The inputs of a procedure that some step replaces a slice of.
function _replaced_inputs(p::Procedures.Procedure)
    found = Symbol[]
    walk(block) = for s in block
        s isa Procedures.ReplaceSlice && s.destination in p.inputs && !(s.destination in found) && push!(found, s.destination)
        _each(walk, Procedures.blocks(s))
    end
    walk(p.body)
    found
end

"""
    KernelSpec(procedure::Procedures.Procedure; externals = (;))

A procedure as one kernel: its HAVE ports are the inputs, in order and under
their names, and its one WANT port `result` is the output, or a named tuple of
several. The steps become one statement of ordinary array code, so every
generator that takes a kernel takes the method. Building it evaluates no
Julia code.

A [`KernelCallee`](@ref) is a child kernel of that statement, and a mapped
one is called in a loop. An open call takes a `KernelSpec` or a function from
`externals`, keyed by its name. A function is native Julia only.
"""
function KernelSpec(p::Procedures.Procedure; externals::NamedTuple = NamedTuple())
    p = _with_own_arguments(_with_mapped_loops(p), externals)
    called = Procedures.callees(p)
    names = [Symbol(:callee_, k) for k in eachindex(called)]
    # An input whose slices the method replaces is copied first, under a name of
    # its own: C++ never writes a local that began as an input.
    written = _replaced_inputs(p)
    start = something(findfirst(s -> !(s isa Procedures.Copy && s.source === s.destination && s.source in written), p.body),
        length(p.body) + 1)
    procedure = Procedures.with_body(p, p.body[start:end])
    target = Procedures.JuliaTarget(k -> names[k], _push_each!(push!(copy(names), :result), written))
    arguments, body, result = Procedures.julia_parts(target, procedure)
    for (k, n) in enumerate(procedure.inputs)
        own, T = arguments[k].args
        plain = n in written ? Procedures.spelling(target, n) === n && !(n in names) && n !== :result : own === n
        plain || throw(Procedures.ProcedureError("the input `", n, "` of procedure `", procedure.name,
            "` cannot name a kernel port; give it a plain identifier that is not `result` or `callee_<k>`"))
        n in written || continue
        arguments[k] = Expr(:(::), n, T)
        pushfirst!(body, Expr(:local, own), Expr(:(=), own, Procedures._call(:copy, n)))
    end
    statement = Expr(:(=), :result, Expr(:block, body..., result))
    KernelSpec(Expr(:(=), Expr(:call, Procedures.spelling(target, procedure.name), arguments...), Expr(:block, statement));
        mod = @__MODULE__,
        bindings = NamedTuple{Tuple(names)}(_tuple(c isa Procedures.Mapped ? Procedures.by_value(
            _procedure_binding(c, externals), Procedures.argument_types(procedure, c)) : _procedure_binding(c, externals) for c in called)))
end
