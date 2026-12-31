# Preparation-time type-stability check.
#
# RK tries to prepare programs in which every value infers a concrete type. A
# client function whose result Julia infers as a non-concrete type (`Any`, an
# abstract type, a `Union`, or an array of such elements) breaks that from the
# inside: every recipe and plate cell that reads the value dispatches
# dynamically on each evaluation, and native reverse-mode AD can return
# an incorrect gradient or refuse the program during compilation (snag
# `joint-nlme-enzym-f8d3cb5f`, where one `Any` result made every downstream
# plate dynamic). By default preparation does not fail on such a kernel. It
# warns once per value, naming the value and the recipe that computes it (user
# decision
# `ReactiveKernels:snag.joint-nlme-enzym-f8d3cb5f/decisions/2026-10-12T20-13-15-811-1hui2qi`,
# principle review `…/2026-10-12T20-09-11-062-114x8kz`). A project or a call
# opts into refusing it instead, `type_stability = :error`: a warning scrolls
# past in a long log (snag `type-stability-c-7eeae56d`, user decision
# `ReactiveKernels:snag.type-stability-c-7eeae56d/decisions/2026-10-27T20-42-40-959-1jkb0is`).
#
# The check walks the plan's recipes in execution order from concrete input
# types, inferring each recipe's output types with `promote_op` and recursing
# into plate cells, scan steps and embedded kernels. A recipe whose inputs are
# all concrete but whose output is not is the source of the instability; values
# computed from it, and values computed from an input whose type is not known,
# are not reported.

# Whether a value of type `T` is concretely typed: a concrete type whose array
# elements are concretely typed too (`Vector{Any}` is a concrete container of
# dynamically typed elements).
_concrete_value_type(@nospecialize(T)) =
    T isa DataType && isconcretetype(T) &&
    (!(T <: AbstractArray) || _concrete_value_type(eltype(T)))
# A type used as a value (`T = eltype(x)`) is a singleton of `Type{T}`.
_concrete_value_type(::Type{Type{T}}) where {T} = true

# The value types of a plan, keyed by canonical value id: the HAVE ports'
# `argument_types`, then each recipe's outputs in execution order.
# `recipe_types(recipe, input_types)` gives a recipe's output types from its
# input types, where an unknown input is `Any`.
function _plan_value_types(recipe_types, p::Plan, argument_types)
    types = _have_types(p, argument_types)
    for recipe in p.recipes
        input_types = _input_list(v -> get(types, canon_id(p.graph, v.id), Any), recipe.inputs)
        for (output, T) in zip(recipe.outputs, recipe_types(recipe, input_types))
            types[canon_id(p.graph, output.id)] = T
        end
    end
    types
end

# The per-output types of a recipe whose operation returns `T`: a multi-output
# operation can destructure a tuple or a named tuple in field order.
function _recipe_output_types(recipe::Recipe, @nospecialize(T))
    n = length(recipe.outputs)
    n == 1 && return (T,)
    positional = T isa DataType && (T <: Tuple ||
        (T <: NamedTuple && isconcretetype(T) && fieldcount(T) >= n))
    _ntuple(i -> positional ? fieldtype(T, i) : Any, n)
end

# The step operand types of a scan without `history` from its argument types
# `(init, operand...)`: the carry seed, one element of each iterated sequence,
# then the shared operands (`_scan_step_input_types` emits the same types as
# expressions for the generated body).
function _scan_step_argument_types(::_AuthoredScanOp{K,A}, types) where {K,A}
    iterated = [i for i in 2:length(types) if !(i in A)]
    shared = [i for i in 2:length(types) if i in A]
    Any[types[1], (eltype(types[i]) for i in iterated)..., types[shared]...]
end

# The result vector type of a scan without `history` whose step output type
# is `output`.
_scan_result_type(op::_AuthoredScanOp, types, @nospecialize(output)) =
    Vector{_scan_includes_init(op) ? promote_type(types[1], output) : output}

"""
    _UninferredValue

A value of a prepared plan whose inferred type is not concrete although every
input of the recipe that computes it is. `path` names the plate, scan or
embedded-kernel values that enclose the recipe, outermost first.
"""
struct _UninferredValue
    path::Vector{Symbol}
    recipe::Recipe
    value::Value
    input_types::Vector{Any}
    inferred::Any
end

# Julia 1.10 and 1.11 can discard inference for an abstract signature when
# writing a package image. precompile(f, types) can reject such a signature,
# and forcing compilation of the method can throw on Julia 1.10. Keep
# the inference Julia already did, with its own dependencies and world bounds.
@static if hasfield(Core.MethodInstance, :precompiled)
    Base.@nospecializeinfer function _retain_query_inference(@nospecialize(signature))
        world = _task_world()
        matches = Base._methods_by_ftype(signature, -1, world)
        matches === nothing && return
        CC = Core.Compiler
        cache = CC.code_cache(CC.NativeInterpreter(world))
        result = Union{}
        for match in matches
            # return_type can stop before visiting all the matches. Never
            # create a specialization for a method it didn't reach.
            mi = CC.specialize_method(match::Core.MethodMatch; preexisting = true)
            mi === nothing && break
            code = CC.get(cache, mi, nothing)
            code === nothing && break
            if !Base.isdispatchtuple(mi.specTypes)
                @atomic mi.precompiled = true
            end
            result = CC.tmerge(result, code.rettype)
            result === Any && break
        end
        nothing
    end
end

# Only preparation asks here. The generated program's _promote_op keeps its
# direct call to Base._return_type, which the compiler can fold away.
Base.@nospecializeinfer function _preparation_return_type(
        @nospecialize(op), @nospecialize(tt::DataType))
    T = Base._return_type(op, tt)
    @static if hasfield(Core.MethodInstance, :precompiled)
        if ccall(:jl_generating_output, Cint, ()) != 0 && !Base.isdispatchtuple(tt) &&
                !(op isa Core.Builtin)
            _retain_query_inference(Base.signature_type(op, tt))
        end
    end
    T
end

# The type of a recipe's result inferred from its input types, or
# `nothing` when inference proves no result (the call always throws, or no
# method is visible in this world): such a value is not reported.
# One instance for every operation type: a program's audit types thousands of
# distinct operation types, and a per-type instance of this query was 8 s of
# the atlas `problem` stage (2001 instances). `Base._return_type` is the
# inference `_promote_op` performs, without a generated wrapper per type.
# The impossible argument is looked for by a loop (`_any_of`): `any` over a
# list of unknown type asks `Base._any`, which SparseArrays extends, and a
# caller that passes such a list would be dropped from the package image.
Base.@nospecializeinfer function _inferred_recipe_type(@nospecialize(op), input_types)
    _any_of(T -> T === Union{}, input_types) && return nothing
    T = _preparation_return_type(op, Core.apply_type(Tuple, input_types...))
    T === Union{} ? nothing : T
end

# Every native body honors source-typed locals, including scalar bodies and
# plate cells. The legacy `declares` argument remains for internal callers;
# inferred Value metadata never adds an assignment conversion or assertion.
function _declared_value_type(::Bool, recipe::Recipe, value::Value, inferred = Any)
    T = _assigned_type(recipe, value)
    T === Any && return inferred
    isconcretetype(T) && return T
    assigned = _inferred_recipe_type(_declared_body_value, (Type{T}, inferred))
    assigned === nothing ? Union{} : assigned
end

# Append the uninferred values of plan `p` over HAVE types `argument_types` to
# `found` and return the plan's value types after authored local assignments.
# This value walk does not certify internal calls: the unchanged executable
# audit separately checks the prepared body and its callees.
function _uninferred_values!(found::Vector{_UninferredValue}, p::Plan,
                             argument_types, path::Vector{Symbol}, declares::Bool)
    _plan_value_types(p, argument_types) do recipe, input_types
        # No assignment happens when an operand's computation never returns.
        # In particular, a concrete local declaration must not revive it.
        any(T -> T === Union{}, input_types) &&
            return map(_ -> Union{}, recipe.outputs)
        if !all(_concrete_value_type, input_types)
            return map(v -> _declared_value_type(declares, recipe, v), recipe.outputs)
        end
        # Bound data has its own runtime type; it is an input, not inferred.
        recipe.op isa _BoundConstant && return (typeof(recipe.op.value),)
        before = length(found)
        T = _value_audit_recipe_type!(found, recipe.op, input_types,
                                      [path; first(recipe.outputs).name])
        T === Union{} && return map(_ -> Union{}, recipe.outputs)
        T === nothing &&
            return map(v -> _declared_value_type(declares, recipe, v), recipe.outputs)
        map(recipe.outputs, _recipe_output_types(recipe, T)) do value, inferred
            assigned = _declared_value_type(declares, recipe, value, inferred)
            assigned === Union{} && return assigned
            _concrete_value_type(assigned) && return assigned
            length(found) == before && push!(found, _UninferredValue(
                path, recipe, value, input_types, assigned))
            assigned
        end
    end
end

# The result type of operation `op` from concrete input types, after checking
# the body it encloses (a plate cell, a scan step or an embedded kernel) under
# `path`. An enclosing operation's result is typed from its body's walk, as
# its generated body types it, never by inferring the operation's own call:
# that call is a semantic fallback the lowering does not run, and inferring it
# for a wide plate (34 operands) took minutes and tens of gigabytes. `nothing`
# leaves the result unknown.
Base.@nospecializeinfer _checked_recipe_type!(found, @nospecialize(op), input_types, path) =
    _inferred_recipe_type(op, input_types)

# Preserve proven nonreturning results for the value walk without changing the
# result convention used by lowering analyses. The generic operation query's
# `nothing` means inference proved bottom. The structured operations below
# instead use `nothing` for unavailable lowering/type evidence; a plate or scan
# can also return on an empty domain even when its cell or step never returns.
Base.@nospecializeinfer function _value_audit_recipe_type!(
        found, @nospecialize(op), input_types, path)
    T = _checked_recipe_type!(found, op, input_types, path)
    T === nothing ? Union{} : T
end
Base.@nospecializeinfer _value_audit_recipe_type!(found,
        @nospecialize(op::Union{_AuthoredPlateOp,_AuthoredPlateCellOp,
                               _AuthoredScanOp}), input_types, path) =
    _checked_recipe_type!(found, op, input_types, path)
# An embedded kernel must compute every WANT before returning. Preserve a
# proven-bottom WANT for the value walk, while keeping an unknown WANT unknown
# and retaining the existing result convention for other lowering queries.
Base.@nospecializeinfer _value_audit_recipe_type!(found,
        @nospecialize(op::PreparedKernel), input_types, path) =
    _checked_recipe_type!(found, op, input_types, path; preserve_bottom = true)

# The element type of a plate's result: the cell's inferred result, or its
# declared type (`_plate_result_eltype`), as the generated body types the
# buffer (`_plate_body_types!`).
# One instance for every plate and scan type (`@nospecialize`, `getfield`),
# as for ordinary operations above (276 instances of the typed methods on
# the atlas).
Base.@nospecializeinfer function _checked_plate_element!(
        found, @nospecialize(op::_AuthoredPlateOp), input_types, path)
    A = (typeof(op)::DataType).parameters[2]
    cell_types = Any[_plate_argument_type(T, position in A)
                     for (position, T) in enumerate(input_types)]
    body = getfield(getfield(op, :kernel), :plan)
    types = _uninferred_values!(found, body, cell_types, path, false)
    want = only(body.want)
    _plate_result_eltype(get(types, canon_id(body.graph, want.id), Any), valtype(want))
end

# A plate's pointwise buffer as the native lowering allocates it:
# `_plate_similar_output` over the first batched argument whose type is an
# axis, the element type and the `_plate_broadcast_shape` of the batched
# arguments' axes. A batched argument whose type does not decide whether it is
# an axis leaves the marker to run time, and the result unknown. The shape is
# inferred through RK's fold rather than Base's `combine_axes`, whose splat
# recursion took minutes to infer over a 34-operand plate.
Base.@nospecializeinfer function _checked_recipe_type!(
        found, @nospecialize(op::_AuthoredPlateOp), input_types, path)
    A = (typeof(op)::DataType).parameters[2]
    element = _checked_plate_element!(found, op, input_types, path)
    _concrete_value_type(element) || return nothing
    batched = Any[]
    for (position, T) in enumerate(input_types)
        position in A || push!(batched, T)
    end
    marker = nothing
    for T in batched
        class = _static_plate_axis_class(T)
        class === :ambiguous && return nothing
        class === :axis && (marker = T; break)
    end
    marker === nothing && return element
    # The generated body's nested type query shares this same allocation
    # inference; neither path infers the wide semantic-fallback operation.
    T = _plate_array_type(element, Val(A), input_types...)
    _concrete_value_type(T) ? T : nothing
end

Base.@nospecializeinfer function _checked_recipe_type!(
        found, @nospecialize(op::_AuthoredPlateCellOp), input_types, path)
    element = _checked_plate_element!(found, getfield(op, :plate), input_types[2:end], path)
    _concrete_value_type(element) ? element : nothing
end

Base.@nospecializeinfer function _checked_recipe_type!(
        found, @nospecialize(op::_AuthoredScanOp), input_types, path)
    # A history scan's result holds values of the fill's type, or the
    # leading entries' element type.
    _scan_has_history(op) && return _scan_history_result_type(input_types[end])
    step = getfield(getfield(op, :kernel), :plan)
    types = _uninferred_values!(found, step,
        _scan_step_argument_types(op, input_types), path,
        _owns_array_regions(step))
    output = get(types, canon_id(step.graph, step.want[2].id), Any)
    _concrete_value_type(output) ? _scan_result_type(op, input_types, output) : nothing
end

# An embedded kernel returns its single WANT, or a tuple of its WANTs.
Base.@nospecializeinfer function _checked_recipe_type!(
        found, @nospecialize(op::PreparedKernel), input_types, path;
        preserve_bottom::Bool = false)
    p = getfield(op, :plan)
    types = _uninferred_values!(found, p, input_types, path,
                                _owns_array_regions(p))
    wants = Any[get(types, canon_id(p.graph, v.id), Any) for v in p.want]
    preserve_bottom && any(T -> T === Union{}, wants) && return Union{}
    all(_concrete_value_type, wants) || return nothing
    length(wants) == 1 ? only(wants) : Tuple{wants...}
end

"""
    _uninferred_values(kernel, argument_types) -> Vector{_UninferredValue}

The values of a prepared kernel whose types are not inferred concretely when
its HAVE ports have `argument_types`, one per recipe that introduces such a
type. HAVE ports whose types are not concrete leave what they reach unchecked.
"""
Base.@nospecializeinfer function _uninferred_values(@nospecialize(kernel), argument_types)
    p = getfield(kernel, :plan)::Plan
    found = _UninferredValue[]
    length(p.have) == length(argument_types) || return found
    program, key = _clean_walk_key(kernel, argument_types)
    program !== nothing && _walked_clean(program, key) && return found
    _uninferred_values!(found, p, collect(Any, argument_types), Symbol[],
                        _owns_array_regions(p))
    program !== nothing && isempty(found) && _record_clean_walk!(program, key)
    found
end

# The kernels whose value walk found nothing, per program and argument types.
# Every kernel of one bound template holds the template's `ast` object, and
# the template key fixes their plan up to its constants (`_bound_rebind`,
# `_nonalloc_rebind`). The walk reads a constant only by its type
# (`_BoundConstant`), and the kernel's type holds that type. So a kernel of
# the same type that holds the same `ast` object, given the same argument
# types in the same world, walks clean too, and its walk is not repeated. It
# ran twice in each warm `@rkppl` sampler preparation: once in the
# non-allocating check and once in `prepare_ad` (todo `1p0mbg6`). A walk that
# finds values is never kept: it runs again to report them. The keys of one
# AST are held weakly, `objectid(ast) => [(weak AST, keys)]`, and swept now
# and then as `_AD_NA_PROGRAMS`'s are; `__init__` forgets those an image kept.
const _CLEAN_VALUE_WALKS = Dict{UInt,Vector{Tuple{WeakRef,Set{Any}}}}()
const _CLEAN_VALUE_WALKS_LOCK = ReentrantLock()
const _CLEAN_VALUE_WALKS_ADDED = Ref(0)

# A generator (`_in_generator`) may not wait for this table's lock and walks each time.
Base.@nospecializeinfer function _clean_walk_key(@nospecialize(kernel), argument_types)
    _in_generator() && return nothing, nothing
    program = hasfield(typeof(kernel), :ast) ? getfield(kernel, :ast) : nothing
    program isa Expr || return nothing, nothing
    program, (typeof(kernel), Tuple(argument_types), Base.get_world_counter())
end

function _walked_clean(program::Expr, @nospecialize(key))
    @lock _CLEAN_VALUE_WALKS_LOCK begin
        for (ref, keys) in get(_CLEAN_VALUE_WALKS, objectid(program), ())
            ref.value === program && return key in keys
        end
        false
    end
end

function _record_clean_walk!(program::Expr, @nospecialize(key))
    @lock _CLEAN_VALUE_WALKS_LOCK begin
        bucket = get!(Vector{Tuple{WeakRef,Set{Any}}}, _CLEAN_VALUE_WALKS, objectid(program))
        for (ref, keys) in bucket
            ref.value === program && return (push!(keys, key); nothing)
        end
        push!(bucket, (WeakRef(program), Set{Any}((key,))))
        if (_CLEAN_VALUE_WALKS_ADDED[] += 1) % 256 == 0
            for (k, b) in _CLEAN_VALUE_WALKS
                filter!(e -> e[1].value !== nothing, b)
                isempty(b) && delete!(_CLEAN_VALUE_WALKS, k)
            end
        end
    end
    nothing
end

# The value as the author knows it: an anonymous cell result is the cell value
# of its plate.
function _uninferred_value_label(u::_UninferredValue)
    enclosing = "`" * join(string.(reverse(u.path)), "` within `") * "`"
    u.value.name === _KERNEL_PLATE_VALUE_PORT && !isempty(u.path) &&
        return "The cell value of " * enclosing
    isempty(u.path) ? "`$(u.value.name)`" : "`$(u.value.name)` in the body of $enclosing"
end

# The recipe computing the value; a cell value's recipe is the cell's result
# expression.
function _uninferred_recipe_text(u::_UninferredValue)
    line = _recipe_line(u.recipe)
    prefix = "$(_KERNEL_PLATE_VALUE_PORT) = "
    u.value.name === _KERNEL_PLATE_VALUE_PORT && startswith(line, prefix) ?
        line[ncodeunits(prefix)+1:end] : line
end

const _TYPE_STABILITY_WARNING_BYTES = 8192
const _TYPE_STABILITY_WARNING_DETAIL =
    "\nWarning details summarized. For the complete diagnostics, prepare with " *
    "`type_stability = :error` and inspect the caught `TypeInstabilityError.messages`."

# Warning formatting has its own budget; the audit and refusal keep all details.
# In particular, do not build a megabyte-sized type string just to shorten it.
_diagnostic_text(x, ::Nothing; limit = 512) =
    x isa AbstractString ? String(x) : sprint(print, x)
function _diagnostic_text(x, summarized::Base.RefValue{Bool}; limit = 512)
    if x isa AbstractString
        ncodeunits(x) <= limit && return String(x)
        marker = " … [$(ncodeunits(x)) bytes summarized] … "
        head = (limit - ncodeunits(marker)) ÷ 2
        tail = limit - ncodeunits(marker) - head
        summarized[] = true
        return x[1:prevind(x, thisind(x, head + 1))] * marker *
               x[nextind(x, ncodeunits(x) - tail):end]
    end
    io = IOBuffer(maxsize = limit + 1)
    print(io, x)
    bytes = take!(io)
    length(bytes) <= limit && return String(bytes)
    summarized[] = true
    # A full buffer can end inside a UTF-8 character. Exclude that character
    # together with the tail reserved for the explicit summary marker.
    text = String(bytes)
    marker = " … [details summarized]"
    stop = thisind(text, limit - ncodeunits(marker) + 1)
    text[1:prevind(text, stop)] * marker
end

function _diagnostic_join(f, items, label, summarized; limit = nothing, delim = "\n")
    if summarized === nothing
        return join((f(item) for item in items), delim)
    end
    if limit === nothing
        lines, bytes = String[], 0
        for item in items
            line = f(item)::String
            bytes += ncodeunits(line) + ncodeunits(delim)
            bytes > _TYPE_STABILITY_WARNING_BYTES && break
            push!(lines, line)
        end
        length(lines) == length(items) && return join(lines, delim)
        limit = 4
    end
    length(items) <= limit && return join((f(item) for item in items), delim)
    summarized[] = true
    head = limit ÷ 2
    join(Any[_runtime_map(f, items[1:head])...,
             "  … $(length(items) - limit) $label summarized …",
             _runtime_map(f, items[end-(limit-head)+1:end])...], delim)
end

function _type_stability_warning(message, summarized)
    !summarized[] && ncodeunits(message) <= _TYPE_STABILITY_WARNING_BYTES && return message
    message = _diagnostic_text(message, summarized;
        limit = _TYPE_STABILITY_WARNING_BYTES - ncodeunits(_TYPE_STABILITY_WARNING_DETAIL))
    summarized[] ? message * _TYPE_STABILITY_WARNING_DETAIL : message
end

const _AD_INSTABILITY_WARNING =
    "Native reverse-mode AD may refuse the prepared program or return an incorrect gradient."

# `gradient_kernel` refuses a call that writes into an array it is given. Of a field declared
# with an abstract type it knows only that type, not the methods of the value that stands there.
const _OPEN_FIELD_WARNING =
    " A gradient from `gradient_kernel` can be wrong too, without an error: it cannot see which " *
    "type stands in a field declared with an abstract type, so it can miss a method of that type " *
    "that writes into an array the kernel reads. Declare the field with its full type, such as " *
    "`Vector{Float64}`, or with a type parameter of the struct."
# A field has a name. An entry of a tuple has a number, and a captured variable that is assigned
# again is the `contents` of a `Core.Box`: for neither is there a field to declare.
_reads_open_field(f::_CodeFinding) =
    f.kind === :root && occursin(r"getfield\([^,]+, :(?!contents\))", f.statement)

function _uninferred_value_message(u::_UninferredValue; summarized = nothing, detail_limit = 512)
    # Print types without inferring `string(::Any)` over the untyped vector:
    # LibGit2's `string(::GitShortHash)` invalidates that specialization
    # (`construction_iteration.jl`).
    text(x) = _diagnostic_text(x, summarized; limit = detail_limit)
    inputs = _diagnostic_join(text, u.input_types, "input types", summarized; delim = ", ")
    start = "ReactiveKernels: $(text(_uninferred_value_label(u))) is not concretely typed. " *
        "Its recipe `$(text(_uninferred_recipe_text(u)))` infers `$(text(u.inferred))` from " *
        "input types ($inputs). "
    if _several_number_types(u.inferred)
        # `xi > 0 ? xi : 0`. The two types can also come from a container or a helper,
        # and Julia may split so small a union without a dispatch.
        types = _diagnostic_join(T -> "`$(text(T))`", Base.uniontypes(u.inferred), "types", summarized; delim = " or ")
        return start * "It can return $types, so its type is known only during the call. " *
            "$_AD_INSTABILITY_WARNING If a branch returns `0` where the other returns `xi`, " *
            "write `zero(xi)` to give both results the same type."
    end
    start * "Recipes and plate cells that read it dispatch " *
    "at run time on every evaluation. $_AD_INSTABILITY_WARNING " *
    "Make the called function's result inferable, or " *
    "assert its type inside that function (`f(args...) = (...)::T`)."
end

_several_number_types(@nospecialize(T)) =
    T isa Union && all(S -> S <: Number && isconcretetype(S), Base.uniontypes(T))

"""
    TypeInstabilityError(messages)

Thrown by a preparation checked with `type_stability = :error` when the
prepared program is not type stable at the checked `type_stability_level`.
`messages` holds the complete diagnostics, including details summarized in
the warnings of the default `type_stability = :warn`: a value whose type the
program does not infer concretely, a method whose code holds non-concrete values or calls
dispatched at run time, or, at `type_stability_level = :all` with native
Enzyme, a derivative Enzyme compiles for the program whose code dispatches at
run time, differentiates a call at run time, or boxes a value (see
[`ad_derivative_report`](@ref)).
"""
struct TypeInstabilityError <: Exception
    messages::Vector{String}
end

function Base.showerror(io::IO, e::TypeInstabilityError)
    n = length(e.messages)
    print(io, "TypeInstabilityError: the prepared program is not type stable (",
          n, n == 1 ? " finding" : " findings",
          "), and this preparation is checked with `type_stability = :error`.")
    foreach(message -> print(io, "\n\n", message), e.messages)
end

# The type-stability settings. Each is a keyword of `prepare`, `prepare!` and
# every `prepare_ad*`, and a ReactiveKernels preference of the same name; its
# first choice is the default.
#
# - `type_stability`: what preparation does with a finding. `:warn` logs it
#   once per process and continues; `:error` refuses the preparation (snag
#   `type-stability-c-7eeae56d`, user decision `1jkb0is`).
# - `type_stability_level`: how far preparation checks (user decision
#   `ReactiveKernels:snag.type-stability-c-7eeae56d/decisions/2026-10-27T21-12-20-388-04ks7hd`:
#   "everything", in levels "either everything rk, or everything everything").
#   `:values` infers the type of every value of the program. `:rk` also audits
#   the code RK prepares, its generated body and the functions it calls from
#   RK's packages (`_rk_repository_module`); every other
#   function is a leaf, whose
#   call must be dispatched statically and return a concrete type. `:all` also
#   audits every function that code calls, except Julia's own (Base, Core and
#   the standard libraries), which stay leaves.
_type_stability_choices(::Val{:type_stability}) = (:warn, :error)
_type_stability_choices(::Val{:type_stability_level}) = (:all, :rk, :values)
_type_stability_choices(::Val{:cell_locality}) = (:warn, :error, :ignore)
# - `branch_arms`: which arms of a data-bound plate branch a binding prepares
#   (snag `sampler-type-dif-ea945700`, user decision `0rxpyqg`: opt-in).
#   `:taken`, the default, prepares a plate per arm some lane takes, so the
#   program follows which arms a binding's lanes take. `:all` prepares every
#   arm, over no lanes for an arm none takes, so one program serves every
#   binding, and differentiates a plate program over many cells through its
#   call (`_inline_plate_programs`); a small censored model pays per call for
#   its arms no lane takes. Data that fail a computation only live conditions
#   guard keep it in its arm, and so prepare a program of their own
#   (`_GuardedOp`, partial_evaluation.jl).
_type_stability_choices(::Val{:branch_arms}) = (:taken, :all)
# - `ad_allocations`: what a native-Enzyme `prepare_ad*` does with allocations
#   in the derivative Enzyme compiles for the prepared program (snag
#   `rk-ad-pass-type-b179e693`, user decision
#   `ReactiveKernels:snag.rk-ad-pass-type-b179e693/decisions/2026-11-17T22-00-23-356-1auv5ma`).
#   `:ignore`, the default, only lists them in `ad_derivative_report`; `:warn`
#   logs them once per process; `:error` refuses the preparation
#   (`DerivativeAllocationError`). Remaining allocations are intermediate
#   results, not errors (principle `zero-gradient-allocations`), so this is an
#   opt-in for a consumer that asserts an allocation-free derivative.
_type_stability_choices(::Val{:ad_allocations}) = (:ignore, :warn, :error)
# - `unbound_names`: what preparation does with a name the kernel's own code
#   reads and its module does not define (`_check_unbound_names`,
#   unbound_names.jl). `:warn`, the default, logs it once per process; `:error`
#   refuses the preparation (`UnboundNameError`).
_type_stability_choices(::Val{:unbound_names}) = (:warn, :error)

function _type_stability_choice(setting::Val{S}, value) where {S}
    choices = _type_stability_choices(setting)
    value isa Symbol && value in choices && return value
    throw(ArgumentError("`$S` must be one of $(join(repr.(choices), ", ")); " *
                        "got $(repr(value))"))
end

# The project's preferences (`[ReactiveKernels] type_stability = "error"` in its
# `LocalPreferences.toml`), read at the first preparation of a process: a read
# takes tens of microseconds, as long as rebinding a small bound kernel. They
# are not compiled in, so a new session picks up a change without recompiling.
# `__init__` forgets values read while an image was generated.
const _TYPE_STABILITY_PREFERENCES =
    ntuple(_ -> _PreferenceCache{Symbol}(nothing), 6)
_type_stability_preference_cache(::Val{:type_stability}) = _TYPE_STABILITY_PREFERENCES[1]
_type_stability_preference_cache(::Val{:type_stability_level}) =
    _TYPE_STABILITY_PREFERENCES[2]
# The cell-locality preference (`cell_locality`, plate_partition.jl) is read
# and cached the same way.
_type_stability_preference_cache(::Val{:cell_locality}) = _TYPE_STABILITY_PREFERENCES[3]
_cell_locality_preference() = _type_stability_preference(Val(:cell_locality))
_type_stability_preference_cache(::Val{:branch_arms}) = _TYPE_STABILITY_PREFERENCES[4]
_type_stability_preference_cache(::Val{:ad_allocations}) = _TYPE_STABILITY_PREFERENCES[5]
_type_stability_preference_cache(::Val{:unbound_names}) = _TYPE_STABILITY_PREFERENCES[6]

function _type_stability_preference(setting::Val{S}) where {S}
    _cached_preference(_type_stability_preference_cache(setting)) do
        choices = string.(_type_stability_choices(setting))
        value = _load_preference(string(S), first(choices))
        value in choices || throw(ArgumentError(
            "the ReactiveKernels preference `$S` must be one of " *
            "$(join(repr.(choices), ", ")); got $(repr(value))"))
        Symbol(value)
    end
end

# The task-local keys of the settings a call's keywords give the preparations it
# makes, nested ones included (a child kernel's, a bound residual's).
_type_stability_scope(::Val{:type_stability}) = :ReactiveKernels_type_stability
_type_stability_scope(::Val{:type_stability_level}) = :ReactiveKernels_type_stability_level
_type_stability_scope(::Val{:branch_arms}) = :ReactiveKernels_branch_arms
_type_stability_scope(::Val{:ad_allocations}) = :ReactiveKernels_ad_allocations
_type_stability_scope(::Val{:unbound_names}) = :ReactiveKernels_unbound_names

# A setting of the preparation in progress: the innermost enclosing keyword,
# else the preference.
_type_stability_setting(setting::Val) = get(() -> _type_stability_preference(setting),
                                            task_local_storage(),
                                            _type_stability_scope(setting))
_type_stability() = _type_stability_setting(Val(:type_stability))
_type_stability_level() = _type_stability_setting(Val(:type_stability_level))
_branch_arms() = _type_stability_setting(Val(:branch_arms))
_ad_allocations() = _type_stability_setting(Val(:ad_allocations))
_unbound_names() = _type_stability_setting(Val(:unbound_names))
_all_branch_arms() = _branch_arms() === :all
# `f()` with every preparation inside it given `branch_arms`; `nothing` keeps
# the enclosing setting.
_with_branch_arms(f, value) = _with_type_stability_setting(f, Val(:branch_arms), value)
# `f()` with every preparation inside it given `unbound_names`, likewise.
_with_unbound_names(f, value) = _with_type_stability_setting(f, Val(:unbound_names), value)

# `f()` with every preparation inside it checked with the given settings;
# `nothing` keeps the enclosing one. `allocations` is the `ad_allocations`
# setting every `prepare_ad*` takes.
_with_type_stability(f, mode, level, allocations = nothing) =
    _with_type_stability_setting(Val(:type_stability), mode) do
        _with_type_stability_setting(Val(:type_stability_level), level) do
            _with_type_stability_setting(f, Val(:ad_allocations), allocations)
        end
    end
_with_type_stability_setting(f, ::Val, ::Nothing) = f()
_with_type_stability_setting(f, setting::Val, value) =
    task_local_storage(f, _type_stability_scope(setting),
                       _type_stability_choice(setting, value))

# Julia's own modules: Base, Core and the standard libraries.
function _julia_own_module(m::Module)
    root = _module_root(m)
    (root === Base || root === Core) && return true
    path = pathof(root)
    path !== nothing && startswith(path, Sys.STDLIB)
end

# ReactiveKernels' own packages, by Julia's identity of each: the core, the
# packages of `packages/`, and ReactiveKernelsPPL, which has a repository of its
# own (nsiccha/ReactiveKernelsPPL.jl, decision `1uhlp4d`, snag
# `rkppl-split-repo-7fedbaff`). A package is ReactiveKernels' by this identity
# wherever it is installed, so one model emits one module text everywhere. This
# is a list because an installed package does not see the directories beside it
# in its repository; `test_jax_named_helpers.jl` compares it with them.
const _RK_PACKAGES = (
    "ReactiveKernels" => "78e9f072-d36b-4c73-b7a3-751b0eb26cf9",
    "ReactiveKernelsJAX" => "fa048812-0f9d-4efb-96ab-a06c7e29b4a8",
    "ReactiveKernelsCpp" => "7aed6336-22ab-4d7f-8166-6ae0ccaa516a",
    "ReactiveKernelsJS" => "3b2df419-72fe-4a56-9440-54492fa0891f",
    "ReactiveKernelsFlatPPL" => "1f8f89e9-96c1-4952-82ad-0a68024c30c4",
    "ReactiveKernelsWGSL" => "ebcbc221-fc8e-4a23-af16-b327e8475fd7",
    "ReactiveKernelsDerivatives" => "fa88d159-6ba8-4c00-a26d-76e1401565a9",
    "ReactiveKernelsDistributionKernels" => "4b169cd9-fc12-43fd-ba39-43e54ed8db7a",
    "ReactiveKernelsKernelExamples" => "c1a917b0-63b1-4b16-afa9-60dbf16f95f3",
    "ReactiveKernelsBatchingExamples" => "00050de8-5ab0-44ad-ad08-8f6b0ddc01dd",
    "ReactiveKernelsPPLExamples" => "a4d4be3d-45c5-49cc-80d7-34e606a16bce",
    "ReactiveKernelsCompatibilityExamples" => "b8c154ef-4cb8-413d-9282-0e653aa014e1",
    "ReactiveKernelsPPL" => "e266ea2a-6817-46cd-8bec-6238f0035f44",
)
const _RK_PACKAGE_UUIDS = Set{Base.UUID}(Base.UUID(last(package)) for package in _RK_PACKAGES)

# Whether `id` is one of ReactiveKernels' packages or an extension of one.
# Julia identifies a package's extension by its name and
# `uuid5(<package's UUID>, <extension's name>)`, so an extension is known by
# its own identity, without its package's Project.toml: an extension
# ReactiveKernelsPPL declares in its own repository is ReactiveKernels' as
# one under `packages/` is.
function _rk_repository_package(id::Base.PkgId)
    uuid = id.uuid
    uuid === nothing && return false
    uuid in _RK_PACKAGE_UUIDS ||
        any(package -> Base.uuid5(package, id.name) == uuid, _RK_PACKAGE_UUIDS)
end
_rk_repository_module(m::Module) = _rk_repository_package(Base.PkgId(_module_root(m)))

# `_rk_repository_module` is RK's one test of "RK's own": the `:rk` audit
# recurses into exactly these packages, and `jax_source` names their helpers
# as internal. Any other package is a consumer, whatever its name
# (ReactiveKernelMethods' `ReactiveKernels*` packages among them).

# The callees the code audit of a level recurses into.
_code_recursion(::Val{:rk}) = m::Method ->
    _rk_repository_module(m.module) || nameof(m.module) === :RuntimeGeneratedFunctions
_code_recursion(::Val{:all}) = m::Method -> !_julia_own_module(m.module)

# The code findings of `f` over `argument_types` at `level`; none at `:values`,
# or where an argument type is not concrete, which leaves inference nothing to
# check.
#
# The audit infers the call's signature, `f`'s type and the argument types, in
# the latest world, and reads nothing else of `f` or its arguments, so one
# signature at one level has one answer in one world. Each binding of a bound
# template is a kernel of the same type (`_bound_rebind`, `_nonalloc_rebind`),
# and a sampler preparation audited the non-allocating program and its
# differentiated call again for every binding: 20-35 ms each for the Wren
# announcement models, almost all of a sampler preparation on a shared build.
# So the findings are kept per level and signature, as `_inferred_return_type`
# keeps return types: any other world empties the table, and nothing is kept
# while Julia writes a package image, whose world is not the loaded process's.
_level_code_findings(::Val{:values}, f, argument_types) = _CodeFinding[]
function _level_code_findings(level::Val, @nospecialize(f), argument_types)
    all(isconcretetype, argument_types) || return _CodeFinding[]
    argtypes = Tuple(argument_types)
    retained = ccall(:jl_generating_output, Cint, ()) == 0
    retained || return _code_findings(f, argtypes; recurse = _code_recursion(level))
    world = Base.get_world_counter()
    key = Tuple{typeof(level), Base.signature_type(f, argtypes)}
    hit = @lock _CODE_FINDINGS_LOCK begin
        _CODE_FINDINGS_WORLD[] == world ? get(_CODE_FINDINGS, key, nothing) : nothing
    end
    hit === nothing || return copy(hit::Vector{_CodeFinding})
    found = _code_findings(f, argtypes; recurse = _code_recursion(level))
    @lock _CODE_FINDINGS_LOCK begin
        if _CODE_FINDINGS_WORLD[] != world || length(_CODE_FINDINGS) >= _CODE_FINDINGS_LIMIT
            empty!(_CODE_FINDINGS)
            _CODE_FINDINGS_WORLD[] = world
        end
        _CODE_FINDINGS[key] = found
    end
    copy(found)
end
const _CODE_FINDINGS = IdDict{Any,Any}()
const _CODE_FINDINGS_WORLD = Ref{UInt}(0)
const _CODE_FINDINGS_LOCK = ReentrantLock()
const _CODE_FINDINGS_LIMIT = 1024
Base.@nospecializeinfer _level_code_findings(level::Symbol, @nospecialize(f), argument_types) =
    _level_code_findings(Val(level), f, argument_types)

# A finding that starts an instability: a value whose operands are concretely
# typed, or a call dispatched at run time. Other findings follow from one.
_code_source(f::_CodeFinding) = f.kind === :root || f.kind === :dynamic

# The code findings grouped by the method they are in and the calls that reach
# it (one group per signature the method is audited for), in the order the
# audit met them.
function _code_findings_by_method(found)
    groups = Pair{String,Vector{_CodeFinding}}[]
    for f in found
        index = findfirst(groups) do (method, members)
            method == f.method && first(members).calls == f.calls
        end
        index === nothing ? push!(groups, f.method => [f]) : push!(last(groups[index]), f)
    end
    groups
end

function _code_method_description(method::String)
    method == "call" && return "The prepared program's entry call"
    occursin("generated_callfunc", method) &&
        return "The body ReactiveKernels generated for the prepared program"
    "`$method`"
end

# The values of the program whose statements hold a call, as the source
# scopes of its frames name them (`_source_scope`), innermost first: the value
# whose statement makes the call, in the body of the value that encloses it.
function _code_call_values(call::_CodeCall; summarized = nothing, detail_limit = 512,
                           item_limit = nothing)
    detail(x) = _diagnostic_text(x, summarized; limit = detail_limit)
    values = String[]
    for frame in call.location
        label = _marker_label(frame)
        label === nothing || label == _SOURCE_MARKER_PROGRAM || push!(values, label::String)
    end
    isempty(values) && return String[]
    text = "`$(detail(first(values)))`"
    length(values) > 1 &&
        (text *= " in the body of " * _diagnostic_join(
            v -> "`$(detail(v))`", values[2:end],
            "enclosing values", summarized; limit = item_limit, delim = " within "))
    ["      computing $text"]
end

# The calls that reach a finding's method from the prepared program, outermost
# first: each call's statement, the program's value it computes, the argument
# types it passes where the signature it calls is wider, and where it is
# written.
function _code_calls_text(calls; summarized = nothing, detail_limit = 512,
                          item_limit = nothing)
    isempty(calls) && return ""
    text(x) = _diagnostic_text(x, summarized; limit = detail_limit)
    lines = _diagnostic_join(calls, "calls", summarized; limit = item_limit) do call
        join(["  - in $(text(lowercasefirst(_code_method_description(call.method)))): " *
              "`$(text(call.statement))`";
              _code_call_values(call; summarized, detail_limit, item_limit);
              isempty(call.arguments) ? String[] :
                  ["      called with `$(text(call.arguments))`"];
              isempty(call.location) ? String[] :
                  [_diagnostic_join(frame -> "      at $(text(frame))", call.location,
                                    "source frames", summarized; limit = item_limit)]], "\n")
    end
    "\nThe prepared program reaches it through these calls, outermost first:\n" *
    lines
end

function _code_finding_message(method::String, found; summarized = nothing,
                               detail_limit = 512, item_limit = nothing)
    text(x) = _diagnostic_text(x, summarized; limit = detail_limit)
    sources = filter(_code_source, found)
    shown = isempty(sources) ? found : sources
    lines = _diagnostic_join(shown, "findings", summarized; limit = item_limit) do f
        what = f.kind === :dynamic ? "is a call dispatched at run time" :
            "infers `$(text(f.type))`"
        join(["  - %$(f.index) $what: `$(text(f.statement))`";
              isempty(f.location) ? String[] :
                  [_diagnostic_join(frame -> "      at $(text(frame))", f.location,
                                    "source frames", summarized; limit = item_limit)]], "\n")
    end
    following = length(found) - length(shown)
    follow = following == 1 ? "1 further value follows" :
        "$following further values follow"
    "ReactiveKernels: $(text(_code_method_description(method))) is not type stable:\n" *
    lines * (following == 0 ? "" : "\n  and $follow from these.") *
    _code_calls_text(first(found).calls; summarized, detail_limit, item_limit) *
    "\nEvery evaluation pays for the dynamic dispatch. $_AD_INSTABILITY_WARNING" *
    (any(_reads_open_field, found) ? _OPEN_FIELD_WARNING : "") * " Make that code type stable. " *
    "`type_stability_level = :values` checks only the types of the program's values."
end

# Warning identity is source provenance, not specialization: fresh generated
# function hashes and concrete argument types must not repeat the same warning.
# Statement positions distinguish separate calls even on the same source line
# (and bodies with missing debug locations). Full signatures remain in errors.
_code_warning_id(method, found) =
    (:code_finding, method,
     map(c -> (c.method, c.index, c.location), first(found).calls),
     map(f -> (f.kind, f.index, f.location), found))

function _code_finding_warning(method, found)
    summarized = Ref(false)
    message = ""
    # Keep the selected findings and calls, including their summary counts,
    # by tightening the per-field budget before applying the final byte bound.
    for (detail_limit, item_limit) in ((_TYPE_STABILITY_WARNING_BYTES, nothing),
                                     (512, nothing), (256, 4), (128, 4), (64, 4))
        message = _code_finding_message(method, found; summarized, detail_limit, item_limit)
        ncodeunits(message) + (summarized[] ? ncodeunits(_TYPE_STABILITY_WARNING_DETAIL) : 0) <=
            _TYPE_STABILITY_WARNING_BYTES && break
    end
    _type_stability_warning(message, summarized)
end

function _uninferred_value_warning(u)
    summarized = Ref(false)
    message = _uninferred_value_message(u; summarized, detail_limit = _TYPE_STABILITY_WARNING_BYTES)
    if ncodeunits(message) + (summarized[] ? ncodeunits(_TYPE_STABILITY_WARNING_DETAIL) : 0) >
       _TYPE_STABILITY_WARNING_BYTES
        message = _uninferred_value_message(u; summarized)
    end
    _type_stability_warning(message, summarized)
end

_report_type_stability(values, code, mode::Symbol) =
    _report_type_stability(values, code, Val(mode))

function _report_type_stability(values, code, ::Val{:warn})
    for u in values
        @warn _uninferred_value_warning(u) _group = :type_stability maxlog = 1 _id = (
            :uninferred_value, u.path, u.value.name, _uninferred_recipe_text(u))
    end
    for (method, found) in _code_findings_by_method(code)
        id = _code_warning_id(method, found)
        @warn _code_finding_warning(method, found) _group = :type_stability maxlog = 1 _id = id
    end
end

function _report_type_stability(values, code, ::Val{:error})
    messages = [map(_uninferred_value_message, values);
                [_code_finding_message(method, found)
                 for (method, found) in _code_findings_by_method(code)]]
    isempty(messages) || throw(TypeInstabilityError(messages))
end

# Check `kernel` over `argument_types` with the settings of the preparation in
# progress: the type of every value, and at `:rk` and `:all` the code of the
# prepared program. Warn once per process for each finding and continue, or
# refuse the preparation, naming every finding. The check reads only the
# kernel's plan and calls it through inference, so it compiles once rather than
# once per prepared kernel type.
Base.@nospecializeinfer function _check_uninferred_values(@nospecialize(kernel), argument_types)
    mode, level = _type_stability(), _type_stability_level()
    values = _uninferred_values(kernel, argument_types)
    code = _level_code_findings(level, kernel, argument_types)
    _report_type_stability(values, code, mode)
    nothing
end

# Prepared kernels whose HAVE ports have concrete declared types are checked
# from those declarations.
Base.@nospecializeinfer _check_uninferred_values(@nospecialize(kernel)) =
    _check_uninferred_values(kernel, _runtime_map(valtype, (getfield(kernel, :plan)::Plan).have))
