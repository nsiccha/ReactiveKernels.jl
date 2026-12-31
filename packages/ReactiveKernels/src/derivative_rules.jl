# Derivative rules generated from one pure-math graph.
#
# Policy (CONTRIBUTING.md, "Derivative rules come from one mathematical
# graph, never by hand"): a numerical primitive's derivatives are authored ONCE
# as an ordinary `@kernel` graph, and every AD-protocol adapter is generated
# from activity-selected HAVE→WANT cuts of that graph, attached to a callable
# this package owns. This file is the first slice: scalar graphs with a primal
# output and one named partial per input. The scalar chain rule turns the
# partials into the JVP (Σ ∂y/∂xᵢ · ẋᵢ) and the VJP (ȳ · ∂y/∂xᵢ) without any
# general AD or program transposition, so the adapters in the backend
# extensions (`ext/ReactiveKernelsEnzymeExt.jl`) contain no mathematics of
# their own: they select a cut by the call's activity pattern and combine its
# partials with the backend's directions or covectors.
#
# Representation. Each cut is lowered by the ordinary planner
# (`_lower_with_ops`) to a straight-line body of `name = (__callables__[i])(names...)`
# statements over the cut's callables table. That body is encoded in the rule's
# TYPE (tuples of symbols and integers) and emitted by a generated function,
# while the operation tables are the only fields. The callable therefore holds
# no runtime-generated code object: with singleton source operations it is an
# `isbits` value, so a closure capturing it stays a plain value for every AD
# backend, and its call accepts the argument types its graph declares (an
# input declared `::Real` accepts any real scalar).

"""
    ScalarDerivativeRule{Name,N,Inputs}

Callable produced by [`scalar_derivative_rule`](@ref). Calling it with `N`
scalar arguments runs the primal cut of its graph (`want = primal`), so as a
function it is exactly the authored primal formula, and it accepts the argument
types the graph's inputs declare: declare an input `::Real` to accept any real
scalar. The activity-selected cuts are reached through
[`derivative_cut`](@ref); backend extensions attach their rule protocols to
`Const{<:ScalarDerivativeRule}` and read the partials from those cuts. The
callable is an immutable value whose only fields are the cuts' operation
tables (an `isbits` value when those operations are singletons), so a closure
capturing it needs no activity annotation.
"""
struct ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts,PO,CO} <: Function
    primal_ops::PO
    cut_ops::CO
end

_kernel_math_rule(::ScalarDerivativeRule) = true

function Base.show(io::IO, ::ScalarDerivativeRule{Name,N,Inputs}) where {Name,N,Inputs}
    print(io, "ScalarDerivativeRule(:", Name, "; inputs = ", Inputs, ")")
end

# A cut body is `(signature_names, ((output, op_index, (arguments...)), ...),
# return_spec)`; an output is a Symbol or a tuple of Symbols for a joint
# recipe. Every element is type-parameter-safe data, including destructuring.
# Two further step kinds keep the graph's authored declarations
# (`_encode_cut_body`): `(name, :local, (Val(T),))` declares `local name::T`,
# so the later assignment to `name` converts to `T`, and
# `(nothing, Val(typeof(check)), (arguments...))` runs an authored argument
# check. The native body and every source backend decode them with these.
_rule_step_declared_type(::Tuple{Val{T}}) where {T} = T
_rule_step_check(::Val{Check}) where {Check} =
    Check <: _AuthoredCallCheck ? Check(()) : Check()

function _rule_body_expr(spec, ops_expr; tuple_return::Bool = false,
                         omitted::Tuple = ())
    _rule_body_expr_mapped(spec, ops_expr; tuple_return, omitted)[1]
end

# The checks of one encoded check step that still apply when the inputs named
# in `omitted` were not supplied. `reverse_cut` accepts `nothing` for an input
# its cut does not read (`reverse_residuals`); there is no value to check. A
# selected inlined call checks each argument separately, so its other
# arguments keep their checks.
function _rule_step_checks(check, arguments, omitted::Tuple)
    _any_of(a -> a in omitted, arguments) || return Any[(check, arguments)]
    check isa _AuthoredCallCheck || return Any[]
    Any[(each, (argument,)) for (each, argument) in zip(_authored_argument_checks(check), arguments)
        if !(argument in omitted)]
end

# The emitted body with the graph-name → local map beside it. Graph ports and
# intermediates are user-chosen identifiers, so they bind to gensym'd locals:
# a plain local named `K`, `M`, `N` (or any other static parameter of the
# calling generated function) refuses to compile, and one named `rule`,
# `args`, or `__callables__` would shadow the call's own bindings. `stage_primal`
# needs the map to address the primal output and residuals in its own return.
function _rule_body_expr_mapped(spec, ops_expr; tuple_return::Bool = false,
                                omitted::Tuple = ())
    signature, body, ret = spec[1], spec[2], spec[3]
    localof = Dict{Symbol,Symbol}()
    localname(name::Symbol) = get!(localof, name) do
        gensym(name)
    end
    ops_local = gensym(:__callables__)
    statements = Any[Expr(:(=), ops_local, ops_expr)]
    for (index, name) in enumerate(signature)
        push!(statements,
            Expr(:(=), localname(name), Expr(:call, :getfield, :args, index)))
    end
    for (output, op, arguments) in body
        if op === :local
            T = _rule_step_declared_type(arguments)
            push!(statements, Expr(:local, Expr(:(::), localname(output), T)))
            continue
        elseif output === nothing
            for (check, checked) in _rule_step_checks(_rule_step_check(op), arguments, omitted)
                push!(statements, Expr(:call, GlobalRef(@__MODULE__, :_input_check),
                    QuoteNode(check), map(localname, checked)...))
            end
            continue
        end
        call_arguments = map(arguments) do argument
            argument isa Symbol ? localname(argument) : argument
        end
        lhs = output isa Symbol ? localname(output) :
            Expr(:tuple, map(localname, output)...)
        push!(statements, Expr(:(=), lhs,
            Expr(:call, Expr(:ref, ops_local, op), call_arguments...)))
    end
    if ret isa Symbol
        returned = localname(ret)
        push!(statements, tuple_return ? Expr(:return, Expr(:tuple, returned)) :
            Expr(:return, returned))
    else
        push!(statements, Expr(:return, Expr(:tuple, map(localname, ret)...)))
    end
    Expr(:block, statements...), localof
end

@generated function (rule::ScalarDerivativeRule{Name,N,Inputs,Primal})(
        args::Vararg{Any,N}) where {Name,N,Inputs,Primal}
    body = _rule_body_expr(Primal, :(getfield(rule, :primal_ops)))
    # A single-recipe primal just forwards to its operation. Let the caller
    # see that operation even when its inlined arithmetic contains branches.
    # Declarations and argument checks are retained in the body, but do not
    # add another numerical recipe to the primal's operation table.
    if count(step -> step[1] !== nothing && step[2] isa Integer, Primal[2]) == 1
        pushfirst!(body.args, Expr(:meta, :inline))
    end
    body
end

@generated function _derivative_cut_call(
        rule::ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts}, ::Val{M},
        args::Vararg{Any,N}) where {Name,N,Inputs,Primal,Cuts,M}
    _rule_body_expr(Cuts[M], :(getfield(getfield(rule, :cut_ops), $M)))
end

@inline _activity_mask(::Tuple{}, bit::Int) = 0
@inline _activity_mask(active::Tuple, bit::Int) =
    (first(active) ? bit : 0) + _activity_mask(Base.tail(active), bit << 1)

"""
    derivative_cut(rule::ScalarDerivativeRule, active::NTuple{N,Bool}, args...)
        -> (y, ∂y/∂xᵢ for every active i, in input order)

Run the cut of the rule's graph that computes the primal together with the
partials of the inputs flagged `active`. The cut is selected from the
activity pattern alone, so a backend adapter whose activity pattern is a
compile-time property of the call signature reaches one concretely typed
cut; inactive inputs cost nothing beyond the primal. At least one input must
be active.
"""
@inline function derivative_cut(rule::ScalarDerivativeRule{Name,N},
        active::NTuple{N,Bool}, args::Vararg{Any,N}) where {Name,N}
    mask = _activity_mask(active, 1)
    mask == 0 && throw(ArgumentError(
        "derivative_cut of $(Name) needs at least one active input"))
    _derivative_cut_call(rule, Val(mask), args...)
end

"""
    scalar_derivative_rule(graph::KernelSpec; primal, partials, name) -> ScalarDerivativeRule

Generate an RK-owned callable whose value and derivatives all come from
`graph`, an ordinary `@kernel` whose HAVE ports are the function's real scalar
arguments in signature order and whose WANT ports include the primal output
`primal::Symbol` and one partial derivative per input, named in
`partials::NamedTuple` (input name => WANT port name, in signature order).

The returned callable evaluates the graph's primal cut (the partial
is pruned), and every AD backend with a ReactiveKernels extension loaded
treats it as a primitive whose reverse and forward rules are generated from
the activity-selected cuts (see [`derivative_cut`](@ref)): no backend-specific
derivative code is authored, and no rule attaches to a function this
repository does not own. Every input, the primal, and every partial must be
declared with a `Real` scalar type. A cut that runs a plate, a scan or an
embedded kernel is compiled natively (see [`derivative_rule`](@ref)).
"""
function scalar_derivative_rule(spec::KernelSpec; primal::Symbol,
        partials::NamedTuple, name::Symbol = :scalar_derivative_rule)
    inputs = Tuple(spec.have_names)::Tuple{Vararg{Symbol}}
    N = length(inputs)
    N >= 1 || throw(ArgumentError(
        "scalar_derivative_rule($(name)) needs at least one input port; the graph has none"))
    keys(partials) === inputs || throw(ArgumentError(
        "scalar_derivative_rule($(name)): partials must name every input in " *
        "signature order $(_text_of(inputs)); got $(_text_of(keys(partials)))"))
    wants = Tuple(spec.want_names)::Tuple{Vararg{Symbol}}
    primal in wants || throw(ArgumentError(
        "scalar_derivative_rule($(name)): primal port :$(primal) is not a WANT " *
        "port of the graph; WANT ports are $(_text_of(wants))"))
    for (input, partial) in pairs(partials)
        partial isa Symbol || throw(ArgumentError(
            "scalar_derivative_rule($(name)): the partial for :$(input) must be a " *
            "WANT port name, got $(repr(partial))"))
        partial in wants || throw(ArgumentError(
            "scalar_derivative_rule($(name)): partial port :$(partial) (for " *
            ":$(input)) is not a WANT port of the graph; WANT ports are $(_text_of(wants))"))
        partial === primal && throw(ArgumentError(
            "scalar_derivative_rule($(name)): partial port :$(partial) (for " *
            ":$(input)) is the primal port"))
    end
    for port in (inputs..., primal, values(partials)...)
        T = valtype(spec.ports[port::Symbol])
        T <: Real || throw(ArgumentError(
            "scalar_derivative_rule($(name)) needs real scalar ports; :$(port) is " *
            "declared $(T)"))
    end
    generator = :scalar_derivative_rule
    primal_spec, primal_ops = _derivative_cut_lowering(spec, name, inputs, primal;
                                                       generator, keeps_source = true)
    cuts = _ntuple(2^N - 1) do mask
        selected = _tuple(partials[i] for i in 1:N if (mask >> (i - 1)) & 1 == 1)
        _derivative_cut_lowering(spec, name, inputs, (primal, selected...); generator)
    end
    cut_specs = map(cut -> cut[1], cuts)
    cut_ops = map(cut -> cut[2], cuts)
    ScalarDerivativeRule{
        name,N,inputs,primal_spec,cut_specs,typeof(primal_ops),typeof(cut_ops)}(
        primal_ops, cut_ops)
end

# A bare type in callee position (`UnitRange(a, b)`, `LowerTriangular(M)`)
# reaches the cut's operation table as an inferable `_TypeOperation` singleton
# (recipe registration, core.jl), so Enzyme's shadow-only forward check sees an
# inferred call and the rule stays isbits.
#
# Returns `(cut_spec, ops, structure)`. `structure` has the cut spec's shape
# and lists the plan's top-level recipes (`_rule_region_cut`); the reverse
# staging reads its residuals from it.
function _derivative_cut_lowering(spec::KernelSpec, name::Symbol, have, want;
                                  generator::Symbol, keeps_source::Bool = false)
    p = plan(spec; have = have, want = want)
    Tuple(v.name for v in p.have) === have || throw(ArgumentError(
        "$(generator)($(name)): the planned HAVE order " *
        "$(_text_of(Tuple(v.name for v in p.have))) differs from the signature order $(_text_of(have))"))
    _derivative_plan_lowering(p, name; generator, keeps_source)
end

# With `keeps_source`, a cut whose table would hold an operation without its text
# is a region too, since the plan has that of its recipe: a closure that Julia owns
# (a comprehension, a local function), or one that calls a prepared kernel, of
# which a compiled closure holds the execution copy, without recipes.
function _derivative_plan_lowering(p::Plan, name::Symbol; generator::Symbol,
                                   keeps_source::Bool = false)
    p = _fuse_authored_plate_chains(_owned_inputs(_partial_apply(p, ())))
    # A branch's compiled companion can embed execution-only prepared
    # children. Keep its authored region for source backends, just as for a
    # plate or scan; a linear operation table has lost that source boundary.
    # A kernel the graph calls is spliced into the body as its own lowered
    # source, with the values it was bound to; neither is an operation call.
    (_owns_array_regions(p) || any(r -> r.op isa _KernelSourceOp &&
        r.op.f isa _KernelBranch || _spliced_kernel(r.op) ||
        keeps_source && (_owned_by_julia(r.op) || _calls_prepared(r.source)), p.recipes)) &&
        return _rule_region_cut(p, name)
    # The cut is encoded from the operation calls (`_encode_cut_body`), so
    # this lowering keeps every recipe's call in the table; a cut holds no
    # constants (`_partial_apply(p, ())`).
    ast, _, callables, _ = _lower_with_ops(p; inline_sources = false)
    cut_spec = _encode_cut_body(ast, name, generator)
    (cut_spec, callables, cut_spec)
end

function _owned_by_julia(op)
    record = op isa _KernelSourceOp ? _source_record(op.f) : nothing
    record !== nothing && _source_native(record) !== nothing
end
_calls_prepared(ex) = ex isa QuoteNode ? _enclosed_plan(ex.value) !== nothing :
    ex isa Expr && _any_of(_calls_prepared, ex.args)

# Whether the lowering splices this operation's body into its caller's. A
# literal child stays one call of the table (`_literal_body_call`).
function _spliced_kernel(op)
    kernel = _embedded_kernel(op)
    kernel !== nothing && kernel.simplify
end

# A cut that runs a plate or a scan lowers to loops, and one that calls a
# kernel to that kernel's body, which the type-level grammar below does not
# encode. Its native body is compiled as `prepare` lowers it, so its values are
# the prepared kernel's, and the cut calls it as its only operation
# (`_RuleRegion`). The body reads only the inputs the plan reads, so
# `reverse_residuals` still names exactly those.
# The structure lists the plan's top-level recipes, so the reverse staging
# still retains an intermediate (a plate's output, say) rather than
# recomputing it from the inputs.
function _rule_region_cut(p::Plan, name::Symbol)
    g = p.graph
    read = _input_ids(g, p.recipes)
    union!(read, (canon_id(g, v.id) for v in p.want))
    have = Value[v for v in p.have if canon_id(g, v.id) in read]
    region_plan = _partial_subplan(p, have, p.want, p.recipes)
    ast, constants, callables, _ = _lower_with_ops(region_plan)
    region = _RuleRegion{name}(compile(ast), constants, _native_table(ast, callables), region_plan)
    names = _varnames(p)
    nm(v) = names[canon_id(g, v.id)]
    signature = _tuple(nm(v) for v in p.have)
    arguments = _tuple(nm(v) for v in have)
    outputs = _tuple(nm(v) for v in p.want)
    ret = length(outputs) == 1 ? only(outputs) : outputs
    cut_spec = (signature, ((ret, 1, arguments),), ret)
    recipes = _tuple(
        (length(r.outputs) == 1 ? nm(only(r.outputs)) : _tuple(map(nm, r.outputs)),
         0, _tuple(_unique(map(nm, r.inputs))))
        for r in p.recipes)
    (cut_spec, (region,), (signature, recipes, ret))
end

"""
    _RuleRegion{Name}

The operation of a rule cut whose graph runs a plate, a scan or an embedded
kernel (`_rule_region_cut`): the cut's compiled native body and the table it
reads, plus its source plan for source backends. Native calls never read the
plan; keeping it outside the execution tables preserves their concrete types.
"""
struct _RuleRegion{Name,F,C,O,P<:Union{Plan,Nothing}}
    f::F
    constants::C
    callables::O
    # Source backends translate the same mathematical region. The compiled
    # native body's embedded execution copies deliberately omit their plans,
    # and a rule as plain data for a device has none (`_without_plans`).
    plan::P
end
_RuleRegion{Name}(f::F, constants::C, callables::O, plan::P) where {Name,F,C,O,P} =
    _RuleRegion{Name,F,C,O,P}(f, constants, callables, plan)

# Embedded native bodies keep only execution state, just as PreparedKernel
# does. The source plan belongs to the authored callable, not to each copy in
# a compiled body, and planning identities must not distinguish native code.
Base.@nospecializeinfer function _execution_copy_object(c::_ExecutionCopier,
                                                        @nospecialize(r::_RuleRegion))
    _kernel_new_instance(typeof(r),
        (_execution_copy(c, r.f), _execution_copy(c, r.constants),
         _execution_copy(c, r.callables), _EXECUTION_PLAN))
end

@generated function (region::_RuleRegion{Name,F})(args::Vararg{Any,N}) where {Name,F,N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N]
    _native_body_call_expr(F, :(getfield(region, :f)),
                           Any[:(getfield(region, :constants)),
                               :(getfield(region, :callables)), forwarded...])
end

# Encode a lowered `function (__constants__, __callables__, x::T...)
# name = (__callables__[i])(names...); ...; return ... end` as type-level
# data. Anything outside that grammar is a lowering this slice does not cover
# and is refused explicitly.
function _encode_cut_body(ast::Expr, name::Symbol, generator::Symbol)
    unsupported(what) = throw(ArgumentError(
        "$(generator)($(name)): the lowered cut contains $(what), " *
        "which the rule generator does not encode: $(_text_of(ast))"))
    ast.head === :function || unsupported("a non-function expression")
    signature = ast.args[1]
    (signature isa Expr && signature.head === :tuple && length(signature.args) >= 2 &&
     signature.args[1] === _CONSTANTS_ARG && signature.args[2] === _CALLABLES_ARG) ||
        unsupported("an unexpected signature")
    names = map(signature.args[3:end]) do arg
        arg isa Expr && arg.head === :(::) && arg.args[1] isa Symbol && return arg.args[1]
        arg isa Symbol && return arg
        unsupported("the argument $(_text_of(arg))")
    end
    body = Any[]
    ret = nothing
    for statement in ast.args[2].args
        statement isa LineNumberNode && continue
        if statement isa Expr && statement.head === :local
            declaration = only(statement.args)
            declaration isa Expr && declaration.head === :(::) ||
                unsupported("the local declaration $(_text_of(statement))")
            push!(body, (declaration.args[1], :local, (Val(declaration.args[2]),)))
            continue
        end
        if statement isa Expr && statement.head === :call &&
           statement.args[1] === GlobalRef(@__MODULE__, :_input_check) &&
           statement.args[2] isa QuoteNode && _authored_check(statement.args[2].value)
            arguments = Tuple(statement.args[3:end])
            all(x -> x isa Symbol, arguments) || unsupported("the authored check $(_text_of(statement))")
            push!(body, (nothing, Val(typeof(statement.args[2].value)), arguments))
            continue
        end
        if statement isa Expr && statement.head === :return
            ret === nothing || unsupported("a second return")
            value = statement.args[1]
            if value isa Symbol
                ret = value
            elseif value isa Expr && value.head === :tuple && all(x -> x isa Symbol, value.args)
                ret = Tuple(value.args)
            else
                unsupported("the return value $(_text_of(value))")
            end
            continue
        end
        ret === nothing || unsupported("a statement after the return")
        (statement isa Expr && statement.head === :(=)) ||
            unsupported("the statement $(_text_of(statement))")
        lhs = statement.args[1]
        output = if lhs isa Symbol
            lhs
        elseif lhs isa Expr && lhs.head === :tuple &&
                !isempty(lhs.args) && all(x -> x isa Symbol, lhs.args)
            Tuple(lhs.args)
        else
            unsupported("the assignment target $(_text_of(lhs))")
        end
        call = statement.args[2]
        (call isa Expr && call.head === :call &&
         _callable_slot(call.args[1]) !== nothing) || unsupported("the statement $(_text_of(statement))")
        arguments = map(call.args[2:end]) do arg
            (arg isa Symbol || arg isa Number) && return arg
            unsupported("the call argument $(_text_of(arg))")
        end
        push!(body, (output, call.args[1].args[2], Tuple(arguments)))
    end
    ret === nothing && unsupported("no return statement")
    (Tuple(names), Tuple(body), ret)
end

# ------------------------------------------------------------------------
# Vector rules: one graph with authored forward and reverse branches.
#
# The scalar slice above derives both AD directions from named partials. For
# array-valued primitives the graph authors the directions itself, as in
# `examples/manual_derivative_rule.jl`: direction ports feed a tangent output
# (the JVP branch) and a covector port feeds cotangent outputs (the VJP
# branch). The generator prepares the primal cut, the forward cut over every
# direction, and one reverse cut per activity pattern that wants only the
# active cotangents; the residual environment a reverse cut needs is read off
# its lowered body (the inputs it actually references), so an adapter retains
# exactly those values across the primal/cotangent staging boundary. Nothing
# derives one direction from the other: both are authored mathematics.
#
# Cross-stage liveness. That recompute form rebuilds every covector-independent
# intermediate from the inputs. For reverse mode the generator also plans a
# two-stage split per activity pattern. It first selects recipes for the
# primal and active cotangents together, then retains the covector-independent
# frontier needed by that selected reverse. If that joint plan requires the
# covector to produce the primal, it retains the independent staging instead.
# Backend adapters stage through
# `stage_primal`/`stage_reverse`; `reverse_cut` stays for callers that hold the
# inputs and want the self-contained VJP (the ODE backsolve adjoint).

"""
    DerivativeRule{Name,N,Inputs}

Callable produced by [`derivative_rule`](@ref) from one pure-math graph with
authored forward and/or reverse branches. Calling it with the `N` inputs runs
the primal cut. [`forward_cut`](@ref) runs the JVP branch over every direction,
[`reverse_cut`](@ref) runs the VJP branch of one activity pattern, and
[`reverse_residuals`](@ref) says which inputs that cut reads. Backend
extensions stage those cuts into their rule protocols. The callable's fields
are the cuts' operation tables and `lane`, the primal cut lowered for a
position residual (`_lane_kernel`), or `nothing`. `Result` records
the primal's inferred result type for the graph's declared input types, when
both are concrete (`_promote_op`), or is `nothing`.
"""
struct DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,
                      Result,Differentiable} <: Function
    primal_ops::PO
    forward_ops::FO
    reverse_ops::RO
    staged_ops::SO
    lane::LO
end

_rule_result(::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,
                              Result}) where {Name,N,Inputs,Primal,Forward,Reverse,
                                              Staged,PO,FO,RO,SO,LO,Result} = Result

# A rule's result type for its graph's declared input types, inferred when the
# rule is built (`_rule_result_type`). A kernel calling the rule queries that
# type (`_promote_op`), and inferring it there, deep inside a large kernel such
# as a position residual, can stop short of a constant once the rule's cut
# calls prepared children: the query then ran at every cell (snag
# `rule-plate-splic-728756b1`). Other argument types are inferred as before.
@inline @generated function _promote_op(f::DerivativeRule{Name,N,Inputs,Primal,Forward,
        Reverse,Staged,PO,FO,RO,SO,LO,Result}, types::Vararg{Type,K}) where
        {Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,Result,K}
    # Each argument is `Type{T}` for a type the caller's inference knows.
    known(A) = A isa DataType && A.name === Type.body.name
    if Result !== nothing && all(known, types) &&
            Tuple{map(A -> A.parameters[1], types)...} == Result.parameters[1]
        return Result.parameters[2]
    end
    _promote_op_body(K)
end

# A position residual calls the rule's primal cut through its lane kernel
# (`_lane_call`), so the cut's plates, scans and dotted calls reuse their
# buffers there. Every other call, AD included, runs the cuts above.
_lane_callee(rule::DerivativeRule) = getfield(rule, :lane)

function Base.show(io::IO,
        ::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse}) where
        {Name,N,Inputs,Primal,Forward,Reverse}
    branches = String[]
    Forward === nothing || push!(branches, "forward")
    Reverse === nothing || push!(branches, "reverse")
    print(io, "DerivativeRule(:", Name, "; inputs = ", Inputs, ", branches = ",
          join(branches, "+"), ")")
end

@generated function (rule::DerivativeRule{Name,N,Inputs,Primal})(
        args::Vararg{Any,N}) where {Name,N,Inputs,Primal}
    _rule_body_expr(Primal, :(getfield(rule, :primal_ops)))
end

"""
    rule_inputs(rule) -> Tuple{Vararg{Symbol}}

The input port names of a generated rule, in signature order.
"""
rule_inputs(::ScalarDerivativeRule{Name,N,Inputs}) where {Name,N,Inputs} = Inputs
rule_inputs(::DerivativeRule{Name,N,Inputs}) where {Name,N,Inputs} = Inputs

# Keep activity in the type: large rule types may skip value-level constant
# propagation, but adapters must still select one concrete staged tape.
_rule_activity(::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged,
        PO,FO,RO,SO,LO,Result,D}) where
        {Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,Result,D} = Val(D)

@generated function _derivative_inputs(::Val{D}, args::Tuple) where {D}
    Expr(:tuple, (:(getfield(args, $i)) for i in 1:length(args.parameters)
                  if D & (1 << (i - 1)) != 0)...)
end

function _rule_activity_error(operation, name, inputs, cuts, mask)
    (1 <= mask <= length(cuts)) ||
        return "$(operation): activity mask $(mask) is out of range"
    cuts[mask] !== nothing && return nothing
    data = Tuple(inputs[i] for i in eachindex(inputs)
                 if mask & (1 << (i - 1)) != 0 && cuts[1 << (i - 1)] === nothing)
    "$(operation): rule $(name) cannot differentiate data-only inputs $(data)"
end

"""
    has_forward_branch(rule::DerivativeRule) -> Bool
    has_reverse_branch(rule::DerivativeRule) -> Bool
"""
has_forward_branch(::DerivativeRule{Name,N,Inputs,Primal,Forward}) where
    {Name,N,Inputs,Primal,Forward} = Forward !== nothing
has_reverse_branch(::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse}) where
    {Name,N,Inputs,Primal,Forward,Reverse} = Reverse !== nothing

"""
    forward_cut(rule::DerivativeRule, inputs..., directions...) -> (y, ẏ)

Run the graph's JVP branch: the primal together with the tangent for the
given directions (one per differentiable input, in input order; an inactive
differentiable input takes a zero direction). Data-only inputs have no
direction argument. Requires the rule to have a forward branch.
"""
@generated function forward_cut(
        rule::DerivativeRule{Name,N,Inputs,Primal,Forward},
        args::Vararg{Any,M}) where {Name,N,Inputs,Primal,Forward,M}
    Forward === nothing && return :(throw(ArgumentError(
        "forward_cut: rule " * $(string(Name)) * " has no forward branch")))
    directions = length(Forward[1]) - N
    M == N + directions || return :(throw(ArgumentError(
        "forward_cut: expected " * $(string(N)) * " inputs followed by " *
        $(string(directions)) * " directions, got " * $(string(M)) * " arguments")))
    _rule_body_expr(Forward, :(getfield(rule, :forward_ops)))
end

"""
    reverse_residuals(rule::DerivativeRule, ::Val{mask}) -> NTuple{N,Bool}

Which inputs the reverse cut of activity `mask` (bit `i` set when input `i` is
active) reads; an adapter retains exactly those across the primal/cotangent
staging boundary and may pass `nothing` for the others.
"""
@generated function reverse_residuals(
        ::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse},
        ::Val{M}) where {Name,N,Inputs,Primal,Forward,Reverse,M}
    Reverse === nothing && return :(throw(ArgumentError(
        "reverse_residuals: rule " * $(string(Name)) * " has no reverse branch")))
    error = _rule_activity_error(:reverse_residuals, Name, Inputs, Reverse, M)
    error === nothing || return :(throw(ArgumentError($error)))
    Reverse[M][4]
end

# Check the actual tuple length in the emitted code. Inference can reach a
# generated function through a splat whose arity it does not know.
function _checked_reverse_body(body, n, cut, inputs)
    message = "$cut: expected $n $inputs followed by the covector, got "
    quote
        length(args) == $(n + 1) ||
            throw(ArgumentError($message * string(length(args)) * " arguments"))
        $body
    end
end

"""
    reverse_cut(rule::DerivativeRule, ::Val{mask}, inputs..., covector)
        -> (cotangents of the active inputs, in input order)

Run the graph's VJP branch for one activity pattern. Inputs the cut does not
read (see [`reverse_residuals`](@ref)) may be passed as `nothing`; any other
value is checked against the input's declaration. Always
returns a tuple. Requires the rule to have a reverse branch and at least one
active input. Bits retain their original input positions; selecting a
data-only input is an error.
"""
@generated function reverse_cut(
        rule::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse}, ::Val{M},
        args...) where {Name,N,Inputs,Primal,Forward,Reverse,M}
    Reverse === nothing && return :(throw(ArgumentError(
        "reverse_cut: rule " * $(string(Name)) * " has no reverse branch")))
    error = _rule_activity_error(:reverse_cut, Name, Inputs, Reverse, M)
    body = if error === nothing
        # An input the cut does not read, passed as `nothing`, is omitted: its
        # authored check has no value to check. A supplied value is checked.
        signature, residuals = Reverse[M][1], Reverse[M][4]
        omitted = Tuple(signature[i] for i in 1:min(N, length(args))
                        if !residuals[i] && args[i] === Nothing)
        _rule_body_expr(Reverse[M], :(getfield(getfield(rule, :reverse_ops), $M));
                        tuple_return = true, omitted)
    else
        :(throw(ArgumentError($error)))
    end
    _checked_reverse_body(body, N, "reverse_cut", "inputs")
end

"""
    stage_residuals(rule::DerivativeRule, ::Val{mask}) -> Tuple{Vararg{Symbol}}

The residual environment of the staged reverse branch for activity `mask`:
the covector-independent values its selected VJP reads — inputs (in signature
order), the primal output, or graph
intermediates (a stable residual such as a shared `exp`). [`stage_primal`](@ref)
computes them once; [`stage_reverse`](@ref) reads them instead of recomputing
the intermediates from the inputs.
"""
function stage_residuals(
        ::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged},
        ::Val{M}) where {Name,N,Inputs,Primal,Forward,Reverse,Staged,M}
    Staged === nothing && throw(ArgumentError(
        "stage_residuals: rule " * string(Name) * " has no reverse branch"))
    error = _rule_activity_error(:stage_residuals, Name, Inputs, Staged, M)
    error === nothing || throw(ArgumentError(error))
    Staged[M][3]
end

# Where each staged residual comes from: an input index, `0` for the primal
# output, `-1` for another graph intermediate (adapters decide what to copy).
# The generator records them by value (`staged[4]`), not by name.
function _stage_residual_sources(
        rule::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged},
        mask::Val{M}) where {Name,N,Inputs,Primal,Forward,Reverse,Staged,M}
    stage_residuals(rule, mask) # refuses a rule or mask without a staging
    Staged[M][4]
end

# The stage cut's own names for its primal output and residuals, in the order
# `stage_primal` returns them. The stage cut is lowered from its own plan, so
# it can name a value differently from the residual's graph name: a plate
# region names an authored `y` whose spliced child also has a `y` as `y_4`.
# The names follow from the sources: an input is that position of the cut's
# signature, and the cut returns the primal, then the other residuals in order.
function _stage_return(staged)
    stage_spec, sources = staged[1], staged[4]
    signature, ret = stage_spec[1], stage_spec[3]
    outputs = ret isa Symbol ? (ret,) : ret
    names = Symbol[outputs[1]]
    extra = 1
    for source in sources
        if source > 0
            push!(names, signature[source])
        elseif source == 0
            push!(names, outputs[1])
        else
            extra += 1
            push!(names, outputs[extra])
        end
    end
    Tuple(names)
end

"""
    stage_primal(rule::DerivativeRule, ::Val{mask}, inputs...) -> (y, residuals)

First stage of reverse mode for activity `mask`: the primal output together
with the residual tuple named by [`stage_residuals`](@ref), computed by one cut
of the graph (shared intermediates are computed once).
"""
@generated function stage_primal(
        rule::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged}, ::Val{M},
        args::Vararg{Any,K}) where {Name,N,Inputs,Primal,Forward,Reverse,Staged,M,K}
    Staged === nothing && return :(throw(ArgumentError(
        "stage_primal: rule " * $(string(Name)) * " has no reverse branch")))
    K == N || return :(throw(ArgumentError(
        "stage_primal: expected " * $(string(N)) * " inputs, got " * $(string(K)))))
    error = _rule_activity_error(:stage_primal, Name, Inputs, Staged, M)
    error === nothing || return :(throw(ArgumentError($error)))
    stage_spec = Staged[M][1]
    names = _stage_return(Staged[M])
    primal, residuals = first(names), Base.tail(names)
    block, localof = _rule_body_expr_mapped(stage_spec,
        :(getfield(getfield(getfield(rule, :staged_ops), $M), 1)))
    block.args[end] = Expr(:return, Expr(:tuple, localof[primal],
        Expr(:tuple, map(name -> localof[name], residuals)...)))
    block
end

"""
    stage_reverse(rule::DerivativeRule, ::Val{mask}, residuals::Tuple, covector)
        -> (cotangents of the active inputs, in input order)

Second stage of reverse mode: the VJP branch for activity `mask`, planned from
the residuals returned by [`stage_primal`](@ref) and the output covector.
Equal to [`reverse_cut`](@ref) on the same inputs, without recomputing the
retained intermediates.
"""
stage_reverse(rule::DerivativeRule, mask::Val, residuals::Tuple, covector) =
    _stage_reverse_call(rule, mask, residuals..., covector)

@generated function _stage_reverse_call(
        rule::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged}, ::Val{M},
        args...) where {Name,N,Inputs,Primal,Forward,Reverse,Staged,M}
    Staged === nothing && return :(throw(ArgumentError(
        "stage_reverse: rule " * $(string(Name)) * " has no reverse branch")))
    error = _rule_activity_error(:stage_reverse, Name, Inputs, Staged, M)
    error === nothing || return :(throw(ArgumentError($error)))
    _, back_spec, frontier = Staged[M]
    body = _rule_body_expr(back_spec,
        :(getfield(getfield(getfield(rule, :staged_ops), $M), 2)); tuple_return = true)
    _checked_reverse_body(body, length(frontier), "stage_reverse", "residuals")
end

"""
    derivative_rule(graph::KernelSpec; primal, directions, tangent, covector,
                    cotangents, name) -> DerivativeRule

Generate an RK-owned callable from one pure-math graph that authors its own
derivative branches. The graph's HAVE ports are the function's inputs plus,
optionally, one direction port per input and one covector port; its WANT
ports include the primal output and, matching the supplied branches, the
tangent output and one cotangent output per input.

Calling the returned rule evaluates the primal cut. The forward branch (`directions` +
`tangent`) and the reverse branch (`covector` + `cotangents`) are each
optional, but at least one must be given; every AD adapter is generated from
the cuts of this one graph, attached to the returned callable. Inputs are the
HAVE ports that are neither directions nor the covector, in HAVE order.

Each mapping must name every input in that order. A literal `nothing` entry
declares a data-only input, with no corresponding graph port, for example
`cotangents = (x = :x_bar, geometry = nothing)` and
`directions = (x = :x_dot, geometry = nothing)`. When both branches are given,
their data-only declarations must agree. Data still participates in the
primal and any derivative that reads it; requesting its derivative is an
error. Enzyme callers pass it as `Const`, and ChainRules pullbacks return
`NoTangent()` for it. A symbol naming a graph output that returns `nothing`
does not declare a data-only input.

The graph may hold plates, scans and embedded kernels, in any branch. A cut
that runs one is compiled from its native lowering, so its values are those
of `prepare(graph; have, want)`. In a position residual
(`vectorize`, `prepare_batched`) the primal cut fills lane buffers like the
same mathematics spliced into the caller.

Reverse staging selects the primal and active cotangents together using the
graph's declared recipe costs, then splits that selected plan at the covector
boundary. This can reuse a joint producer that an independently selected VJP
would miss. Costs do not model tape storage or measured execution time. If the
selected primal needs the covector, staging keeps the independent cuts.
"""
function derivative_rule(spec::KernelSpec; primal::Symbol,
        directions = nothing, tangent = nothing, covector = nothing,
        cotangents = nothing, name::Symbol = :derivative_rule)
    haves = Tuple(spec.have_names)::Tuple{Vararg{Symbol}}
    wants = Tuple(spec.want_names)::Tuple{Vararg{Symbol}}
    fail(msg) = throw(ArgumentError("derivative_rule($(name)): " * msg))
    primal in wants || fail("primal port :$(primal) is not a WANT port; WANT ports are $(_text_of(wants))")
    has_forward = directions !== nothing || tangent !== nothing
    has_reverse = covector !== nothing || cotangents !== nothing
    has_forward || has_reverse || fail(
        "give a forward branch (directions + tangent), a reverse branch " *
        "(covector + cotangents), or both")
    if has_forward
        (directions isa NamedTuple && tangent isa Symbol) || fail(
            "a forward branch needs both `directions::NamedTuple` and `tangent::Symbol`")
        _symbol_in(tangent, wants) || fail("tangent port :$(tangent) is not a WANT port; WANT ports are $(_text_of(wants))")
        tangent === primal && fail("tangent port :$(tangent) is the primal port")
    end
    if has_reverse
        (covector isa Symbol && cotangents isa NamedTuple) || fail(
            "a reverse branch needs both `covector::Symbol` and `cotangents::NamedTuple`")
        _symbol_in(covector, haves) || fail("covector port :$(covector) is not a HAVE port; HAVE ports are $(_text_of(haves))")
    end
    direction_names = has_forward ? _tuple(d for d in values(directions) if d !== nothing) : ()
    inputs = _tuple(h for h in haves if !_any_of(d -> d === h, direction_names) && h !== covector)
    isempty(inputs) && fail("no input port remains once directions and the covector are removed from $(_text_of(haves))")
    N = length(inputs)
    if has_forward
        keys(directions) === inputs || fail(
            "directions must name every input in signature order $(_text_of(inputs)); got $(_text_of(keys(directions)))")
        for (input, direction) in pairs(directions)
            direction === nothing && continue
            direction isa Symbol || fail("the direction for :$(input) must be a HAVE port name or nothing, got $(repr(direction))")
            _symbol_in(direction, haves) || fail("direction port :$(direction) (for :$(input)) is not a HAVE port; HAVE ports are $(_text_of(haves))")
        end
        length(Set{Symbol}(direction_names)) == length(direction_names) || fail("direction ports must be distinct; got $(_text_of(direction_names))")
    end
    if has_reverse
        keys(cotangents) === inputs || fail(
            "cotangents must name every input in signature order $(_text_of(inputs)); got $(_text_of(keys(cotangents)))")
        for (input, cotangent) in pairs(cotangents)
            cotangent === nothing && continue
            cotangent isa Symbol || fail("the cotangent for :$(input) must be a WANT port name or nothing, got $(repr(cotangent))")
            _symbol_in(cotangent, wants) || fail("cotangent port :$(cotangent) (for :$(input)) is not a WANT port; WANT ports are $(_text_of(wants))")
            cotangent === primal && fail("cotangent port :$(cotangent) (for :$(input)) is the primal port")
        end
        cotangent_names = _tuple(c for c in values(cotangents) if c !== nothing)
        length(Set{Symbol}(cotangent_names)) == length(cotangent_names) || fail("cotangent ports must be distinct; got $(_text_of(cotangent_names))")
    end
    if has_forward && has_reverse
        map(isnothing, values(directions)) == map(isnothing, values(cotangents)) ||
            fail("directions and cotangents must declare the same data-only inputs with nothing")
    end
    mapping = has_forward ? directions : cotangents
    differentiable = _activity_mask(map(!isnothing, values(mapping)), 1)
    generator = :derivative_rule
    cut(have, want) = _derivative_cut_lowering(spec, name, have, want; generator)
    # An ordinary call of the rule in another target's code is this cut's code.
    primal_spec, primal_ops = _derivative_cut_lowering(spec, name, inputs, primal;
                                                       generator, keeps_source = true)
    forward_spec, forward_ops = has_forward ?
        cut((inputs..., direction_names...), (primal, tangent)) : (nothing, nothing)
    reverse = if has_reverse
        _ntuple(2^N - 1) do mask
            mask & ~differentiable == 0 || return nothing
            active = _tuple(cotangents[i] for i in 1:N if (mask >> (i - 1)) & 1 == 1)
            want = length(active) == 1 ? active[1] : active
            cut_spec, ops, structure = cut((inputs..., covector), want)
            used = _cut_referenced_names(cut_spec)
            # By position: the cut names its inputs in its own signature.
            residuals = Tuple(name in used for name in _slice(cut_spec[1], 1:N))
            ((cut_spec[1], cut_spec[2], cut_spec[3], residuals), ops, structure)
        end
    else
        nothing
    end
    reverse_specs = reverse === nothing ? nothing : map(r -> r === nothing ? nothing : first(r), reverse)
    reverse_ops = reverse === nothing ? nothing : map(r -> r === nothing ? nothing : r[2], reverse)
    staged = if has_reverse
        _ntuple(2^N - 1) do mask
            mask & ~differentiable == 0 || return nothing
            active = _tuple(cotangents[i] for i in 1:N if (mask >> (i - 1)) & 1 == 1)
            joint = _derivative_joint_stages(spec, name, inputs, primal, covector,
                                              active; generator)
            joint === nothing || return joint
            # A joint alternative that needs the seed to produce the primal
            # cannot run in the augmented forward stage. Keep the existing
            # independently executable staging for that graph.
            frontier = _reverse_frontier(reverse[mask][3], covector, inputs)
            extra = _tuple(n for n in frontier if !(n in inputs) && n !== primal)
            stage_want = isempty(extra) ? primal : (primal, extra...)
            stage_spec, stage_ops = cut(inputs, stage_want)
            want = length(active) == 1 ? active[1] : active
            back_spec, back_ops = cut((frontier..., covector), want)
            sources = map(frontier) do n
                index = findfirst(==(n), inputs)
                index !== nothing ? index : n === primal ? 0 : -1
            end
            ((stage_spec, back_spec, frontier, sources), (stage_ops, back_ops))
        end
    else
        nothing
    end
    staged_specs = staged === nothing ? nothing : map(s -> s === nothing ? nothing : first(s), staged)
    staged_ops = staged === nothing ? nothing : map(s -> s === nothing ? nothing : last(s), staged)
    lane = _lane_kernel(_owned_inputs(_partial_apply(plan(spec; have = inputs, want = primal), ())))
    rule(Result) = DerivativeRule{name,N,inputs,primal_spec,forward_spec,reverse_specs,
                                  staged_specs,typeof(primal_ops),typeof(forward_ops),
                                  typeof(reverse_ops),typeof(staged_ops),typeof(lane),
                                  Result,differentiable}(
        primal_ops, forward_ops, reverse_ops, staged_ops, lane)
    rule(_rule_result_type(rule(nothing), spec, inputs))
end

# Select the primal and requested cotangents together before fixing the tape
# boundary. A reverse-only optimum can hide a producer that shares its work
# with the primal. Split the selected recipes by seed dependence, preserving
# their producer choices in both stages instead of replanning each half.
function _derivative_joint_stages(spec::KernelSpec, name::Symbol, inputs,
                                  primal::Symbol, covector::Symbol, active;
                                  generator::Symbol)
    p = plan(spec; have = (inputs..., covector), want = (primal, active...))
    g = p.graph
    seed = last(p.have)
    forward_inputs = p.have[1:end-1]
    input_ids = Set(canon_id(g, v.id) for v in forward_inputs)
    prefix, residual, available = _partial_split(p, input_ids)
    value = first(p.want)
    canon_id(g, value.id) in available || return nothing

    cotangents = p.want[2:end]
    reverse_plan = _partial_subplan(p, p.have, cotangents, p.recipes)
    boundary = _partial_constants(reverse_plan, available, residual)
    # The public residual order keeps input ports in signature order, then
    # intermediates in first-use order, as `_reverse_frontier` does.
    frontier_ids = Set(canon_id(g, v.id) for v in boundary)
    frontier = Value[v for v in forward_inputs if canon_id(g, v.id) in frontier_ids]
    append!(frontier, (v for v in boundary
                        if !(canon_id(g, v.id) in input_ids)))
    stage_want = Value[value]
    append!(stage_want, (v for v in frontier if !(canon_id(g, v.id) in input_ids) &&
                        canon_id(g, v.id) != canon_id(g, value.id)))

    forward_plan = _partial_subplan(p, forward_inputs, stage_want, prefix)
    backward_plan = _partial_subplan(p, Value[frontier..., seed], cotangents, residual)
    stage_spec, stage_ops, _ = _derivative_plan_lowering(forward_plan, name; generator)
    back_spec, back_ops, _ = _derivative_plan_lowering(backward_plan, name; generator)
    residual_names = Tuple(v.name for v in frontier)
    # Identify each residual by value, not by name: the stage cut's lowering
    # names its own values (`_stage_return`).
    sources = Tuple(begin
            id = canon_id(g, v.id)
            index = findfirst(u -> canon_id(g, u.id) == id, forward_inputs)
            index !== nothing ? index : id == canon_id(g, value.id) ? 0 : -1
        end for v in frontier)
    ((stage_spec, back_spec, residual_names, sources), (stage_ops, back_ops))
end

# `Tuple{Tuple{declared input types...}, inferred primal result type}`, or `nothing`
# unless every input port declares a concrete type and inference proves a
# concrete result.
function _rule_result_type(rule::DerivativeRule, spec::KernelSpec, inputs)
    types = map(name -> valtype(spec.ports[name]), inputs)
    all(isconcretetype, types) || return nothing
    R = Core.Compiler.return_type(rule, Tuple{types...})
    isconcretetype(R) ? Tuple{Tuple{types...},R} : nothing
end

# The covector-independent frontier of a lowered reverse cut: every value its
# covector-dependent statements read (and any cotangent that does not depend on
# the covector at all, e.g. an authored zero), inputs first in signature order,
# then other graph values in order of first use.
function _reverse_frontier(cut_spec, covector::Symbol, inputs)
    _, body, ret = cut_spec[1], cut_spec[2], cut_spec[3]
    dependent = Set{Symbol}((covector,))
    read = Symbol[]
    note!(name) = name isa Symbol && !(name in dependent) && !(name in read) &&
        push!(read, name)
    for (output, _, arguments) in body
        _any_of(a -> a isa Symbol && a in dependent, arguments) || continue
        # Every result of a joint recipe depends on the recipe's arguments.
        # Record the names separately so none becomes a false residual that
        # preparation tries to compute before the covector is available.
        output === nothing || union!(dependent, output isa Symbol ? (output,) : output)
        for a in arguments
            note!(a)
        end
    end
    for a in (ret isa Symbol ? (ret,) : ret)
        note!(a)
    end
    (Tuple(n for n in inputs if n in read)...,
     Tuple(n for n in read if !(n in inputs))...)
end

# Every name a lowered cut computes from: call arguments and returned values.
# An authored check step reads its value's type only; an input the cut merely
# checks is no residual, and `reverse_cut` omits its check for `nothing`.
function _cut_referenced_names(spec)
    _, body, ret = spec[1], spec[2], spec[3]
    used = Set{Symbol}()
    for (output, _, arguments) in body, argument in arguments
        output === nothing && continue
        argument isa Symbol && push!(used, argument)
    end
    if ret isa Symbol
        push!(used, ret)
    else
        for name in ret; push!(used, name); end
    end
    used
end
