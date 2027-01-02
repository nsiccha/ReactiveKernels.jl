# An independent indexed store whose branches select on the sign of a prepared
# entry. Build one scalar program per authored arm, then map each over precisely
# the entries that select it. The same emitted module accepts arbitrary counts.
_jax_map_statements(x) = x isa Expr && x.head === :block ?
    Any[a for a in x.args if !(a isa LineNumberNode)] : Any[x]
_jax_map_assignment(x) = Meta.isexpr(x, :(=), 2)

# A local may own an array across branches and iterations. Verify its whole
# lexical lifetime: the constructor binds it once, indexed writes keep it
# local, and only the function result can publish it. A reshape, closure,
# alias, argument to another call or rebinding makes the proof fail.
function _jax_private_array_uses(ex, name, constructor; top=true, tail=true)
    !_kernel_mentions(ex, name) && return true
    ex === name && return tail
    ex isa Expr || return false
    if ex.head === :block
        statements = _jax_map_statements(ex)
        return all(enumerate(statements)) do (i, st)
            _jax_private_array_uses(st, name, constructor; top, tail=tail && i == length(statements))
        end
    elseif ex.head === :return
        return length(ex.args) == 1 && ex.args[1] === name
    elseif ex.head === :for || ex.head === :if
        return !_kernel_mentions(first(ex.args), name) &&
            all(st -> _jax_private_array_uses(st, name, constructor; top=false, tail=false),
                ex.args[2:end])
    elseif _jax_map_assignment(ex)
        lhs, rhs = ex.args
        lhs === name && return top && rhs === constructor && !_kernel_mentions(rhs, name)
        return Meta.isexpr(lhs, :ref) && first(lhs.args) === name &&
            !any(i -> _kernel_mentions(i, name), lhs.args[2:end]) && !_kernel_mentions(rhs, name)
    end
    false
end

# These Base methods allocate new storage. Check the resolved method and
# operand types, including through a Julia helper whose entire lowered body
# forwards its arguments to such a constructor.
function _jax_dense_constructor(f, types)
    (f === fill || f === zeros || f === ones) || return false
    given = Any[types...]
    dims = f === fill ? given[2:end] : given
    length(dims) in (1, 2) && all(==(Int), dims) || return false
    f === fill && !(first(types) <: _JaxBranchReal && isprimitivetype(first(types))) && return false
    which(f, Tuple{types...}).module === Base
end

# The length arguments of a call that allocates a new `Array` of numbers with
# one entry per index (`fill`, `zeros`, `ones`, also with an element type or a
# tuple of lengths, `similar`, `copy`, and the array type called with `undef`), or
# `nothing` for another call.
function _jax_fresh_lengths(f, values)
    dims = _jax_dimension_values
    integers(ds) = !isempty(ds) && _all_of(d -> d.T === Int, ds) ? ds : nothing
    base(types) = try
        which(f, Tuple{types...}).module === Base
    catch
        false
    end
    types = Any[_jax_argument_type(v) for v in values]
    _all_of(t -> t isa Type, types) || return nothing
    if f isa Type && f <: Array
        return !isempty(types) && first(types) === UndefInitializer ? integers(dims(values[2:end])) : nothing
    elseif f === fill
        return length(values) >= 2 && base(types) ? integers(dims(values[2:end])) : nothing
    elseif f === zeros || f === ones
        typed = !isempty(values) && _jax_type_of_value(first(values)) !== nothing
        return base(types) ? integers(dims(values[1+typed:end])) : nothing
    elseif (f === similar || f === copy) && !isempty(values) && types[1] <: Array && base(types)
        x, rest = values[1], values[2:end]
        !isempty(rest) && _jax_type_of_value(first(rest)) !== nothing && (rest = rest[2:end])
        isempty(rest) || return integers(dims(rest))
        whole = _py_atom(x.code)
        padded = isempty(x.extent) ? 0 : _jax_padded_axes(x)
        return [padded & (1 << (k - 1)) == 0 ? _PyVal(whole * ".shape[" * string(k - 1) * "]", Int, true) :
                                               _PyVal(x.extent, Int) for k in 1:ndims(types[1])]
    end
    nothing
end

function _jax_record_private_array!(ctx, name, constructor, f, values, padded)
    frame = _jax_frame()
    frame !== nothing && frame.function_body &&
        frame.lets == 0 && !_symbol_in(name, frame.names) && !_symbol_haskey(ctx.locals, name) || return
    fresh!(lengths) = (frame.fresh_arrays[name::Symbol] = constructor;
                       frame.fresh_lengths[name::Symbol] = [n.code for n in lengths]; nothing)
    lengths = _jax_fresh_lengths(f, values)
    lengths === nothing || fresh!(lengths)
    types = Any[_jax_argument_type(v) for v in values]
    _all_of(t -> t isa Type && isconcretetype(t), types) || return
    if !_jax_dense_constructor(f, types)
        f isa Function && Base.issingletontype(typeof(f)) || return
        infos = try
            _jax_lowered_code(f, types)
        catch
            return
        end
        length(infos) == 1 || return
        call = _jax_lowered_step(only(infos))
        Meta.isexpr(call, :call) || return
        callee = first(call.args)
        callee isa GlobalRef && isdefined(callee.mod, callee.name) && isconst(callee.mod, callee.name) || return
        operands = call.args[2:end]
        _all_of(x -> x isa Core.SlotNumber && 2 <= x.id <= length(types) + 1, operands) || return
        allocate = getglobal(callee.mod, callee.name)
        _jax_dense_constructor(allocate, Any[types[x.id - 1] for x in operands]) || return
        fresh!(_jax_fresh_lengths(allocate, _vector(x -> values[x.id - 1], _PyVal, operands)))
    end
    ctx.scope === frame.scope && _jax_private_array_uses(frame.source, name, constructor) &&
        push!(frame.private_arrays, name)
end

# The entries of a view are a value of their own in the module: a store into another
# name of the array comes with a statement that hands it on (`_jax_complete_writes`).
# So a loop may fill `v = view(a, :, j)` as it fills an array that `v` alone names.
function _jax_record_view!(ctx, ex, v::_PyVal)
    frame = _jax_frame()
    ctx.host === nothing && ctx.target !== nothing && first(ctx.target) === ex &&
        v.T isa Type && v.T <: Union{Vector,Matrix} && isempty(v.extent) &&
        frame !== nothing && frame.function_body && frame.lets == 0 || return v
    name = last(ctx.target)::Symbol
    name in frame.names || haskey(ctx.locals, name) && !haskey(frame.fresh_arrays, name) && return v
    frame.fresh_arrays[name] = ex
    frame.fresh_lengths[name] = [_py_atom(v.code) * ".shape[" * string(k - 1) * "]" for k in 1:ndims(v.T)]
    v
end

# The body of a macro call that leaves its values as they are (`@inbounds`).
_jax_unwrapped(ex) = Meta.isexpr(ex, :macrocall) && _jax_transparent_macro(ex) ?
    _jax_unwrapped(last(ex.args)) : ex
function _jax_transparent_macro(ex)
    name = first(ex.args)
    _symbol_in(name isa GlobalRef ? name.name : name, _JAX_TRANSPARENT_MACROS)
end

# `size(A)`, `size(A, d)`, `length(A)`, `axes(A, d)`, `eachindex(A)` of an
# array local: its shape, which no store changes.
function _jax_shape_query(ctx, ex, mentioned)
    Meta.isexpr(ex, :call) && length(ex.args) in (2, 3) && ex.args[2] isa Symbol && mentioned(ex.args[2]) &&
        _jax_call_callee(ctx, first(ex.args)) in (size, length, axes, eachindex) &&
        all(a -> a isa Integer, ex.args[3:end])
end

# Whether `ex` uses the array `name` only as the target of indexed stores and
# for its shape: it neither reads an entry nor shares the array.
function _jax_only_stores(ctx, ex, name)
    _kernel_mentions(ex, name) || return true
    ex isa Expr || return false
    ex.head in (:let, :function, :->, :quote, :inert, :return) && return false
    _jax_shape_query(ctx, ex, ==(name)) && return true
    parts = _jax_map_assignment(ex) && Meta.isexpr(ex.args[1], :ref) && ex.args[1].args[1] === name ?
        [ex.args[1].args[2:end]; ex.args[2]] : ex.args
    all(a -> _jax_only_stores(ctx, a, name), parts)
end

# A copy can also precede consumption of its output by another call. For a
# loop preceded by its allocation, prove that the array has been neither read
# nor shared before the loop: until then only indexed stores and shape queries
# name it. Subsequent uses cannot introduce a dependency between the loop's
# iterations. This also covers a temporary freshly allocated in each iteration
# of an enclosing loop, and a slice that a mapped loop's step owns.
function _jax_unescaped_array(ctx, name, body)
    frame = _jax_frame()
    frame !== nothing && frame.function_body || return false
    _symbol_haskey(frame.owned_rows, name) && return true
    frame.lets == 0 && _symbol_haskey(frame.fresh_arrays, name) || return false
    constructor = frame.fresh_arrays[name]
    function before_loop(ex, allocated=false)
        ex isa Expr && ex.head in (:block, :for, :while, :if, :elseif) || return nothing
        for st in (ex.head === :block ? _jax_map_statements(ex) : ex.args)
            st = _jax_unwrapped(st)
            if _jax_map_assignment(st) && st.args[1] === name && st.args[2] === constructor
                allocated = true
            elseif Meta.isexpr(st, :for, 2) && st.args[2] === body
                return allocated && _jax_only_stores(ctx, st.args[1], name)
            else
                # A guard runs at most once. An enclosing loop can publish
                # the array after this loop in an earlier iteration, so there
                # either no statement does, or a fresh allocation must occur
                # inside that loop's body.
                inherit = Meta.isexpr(st, :block) || Meta.isexpr(st, :if) || Meta.isexpr(st, :elseif)
                stores = _jax_only_stores(ctx, st, name)
                found = before_loop(st, allocated && (inherit || stores))
                found === nothing || return found
                stores || (allocated = false)
            end
        end
        nothing
    end
    before_loop(frame.source) === true
end

# The translated statements replace the authored ones in the frame's source
# where an equivalent spelling is translated instead (a nest of loops, a body
# without `continue`), so a proof about a loop finds it there.
function _jax_respell_source!(ctx, authored, respelled)
    ctx.host === nothing || return nothing
    frame = _jax_frame()
    frame === nothing || (frame.source = _jax_replace_node(frame.source, authored, respelled))
    nothing
end
function _jax_replace_node(ex, old, new)
    ex === old && return new
    ex isa Expr || return ex
    args = Any[_jax_replace_node(a, old, new) for a in ex.args]
    all(k -> args[k] === ex.args[k], eachindex(args)) ? ex : Expr(ex.head, args...)
end

function _jax_plain_copy_array(ctx, value)
    value !== nothing && value.T isa Type && value.T <: Array &&
        eltype(value.T) <: _JaxBranchReal &&
        isempty(value.extent) && !_jax_slots(value) && !(value.origin isa _JaxRowView || _jax_stored_row(value))
end

# A read-only reshape of a dense array still reads later writes to its
# parent. The sequential loop must reshape the current carry for each read,
# even though the alias's shape was established before the loop.
function _jax_readonly_reshape_use(ex, alias, parent)
    ex isa Expr || return ex !== alias
    if ex.head in (:let, :function, :->, :macrocall)
        return !_kernel_mentions(ex, alias) && !_kernel_mentions(ex, parent)
    elseif Meta.isexpr(ex, :ref) && first(ex.args) === alias
        return all(a -> !_kernel_mentions(a, alias), ex.args[2:end])
    elseif (_jax_map_assignment(ex) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex)) &&
            _kernel_mentions(first(ex.args), alias)
        return false
    end
    all(a -> _jax_readonly_reshape_use(a, alias, parent), ex.args)
end

function _jax_record_matrix_reshape!(ctx, alias, ex, parent)
    frame = _jax_frame()
    frame !== nothing && ctx.scope === frame.scope && !_symbol_haskey(ctx.locals, alias) || return
    array = _symbol_get(ctx.locals, parent, nothing)
    _jax_plain_copy_array(ctx, array) && isprimitivetype(eltype(array.T)) || return
    statements = _jax_map_statements(frame.source)
    at = findfirst(st -> _jax_map_assignment(st) && st.args[1] === alias && st.args[2] === ex, statements)
    at === nothing && return
    rebound, written = Set{Symbol}(), Set{Symbol}()
    for i in at+1:length(statements)
        st = statements[i]
        _jax_readonly_reshape_use(st, alias, parent) || return
        _jax_write_targets!(rebound, written, st)
    end
    _symbol_in(parent, written) && !_symbol_in(parent, rebound) &&
        (frame.matrix_reshape_sources[alias::Symbol] = parent)
end

function _jax_read_reshaped_matrix(ctx, name, value)
    frame = _jax_frame()
    frame === nothing && return value
    parent = get(frame.matrix_reshape_sources, name, nothing)
    parent === nothing && return value
    _PyVal("jnp.reshape(" * ctx.locals[parent].code * ", " * value.code *
           ".shape, order=\"F\")", value.T)
end

function _jax_check_copy_index!(ctx, index, first, last, message)
    interval = _jax_static_integer_bounds(index)
    if interval !== nothing
        lo, hi = interval
        _jax_emit!(ctx, "if not (" * (first::String) * " <= " * lo * " and " * hi * " <= " * (last::String) * "):")
        ctx.scope.indent += 1
    end
    valid = _PyVal("((" * index.code * " >= " * (first::String) * ") & (" * index.code * " <= " * (last::String) * "))", Bool)
    _jax_masked_check(ctx, valid, repr(message))
    interval === nothing || (ctx.scope.indent -= 1)
end

# Recover a bound for the offset using the same primitive integer operations
# that the scalar emitter produced. Other expressions stay inside the loop.
function _jax_copy_integer(ctx, ex, operands)
    ex isa Int && return _jax_literal(ex)
    ex isa Symbol && return get(operands, ex, nothing)
    Meta.isexpr(ex, :call) && _symbol_in(first(ex.args), (:+, :-, :*)) || return nothing
    args = map(x -> _jax_copy_integer(ctx, x, operands), ex.args[2:end])
    _any_of(isnothing, args) && return nothing
    _jax_call(ctx, getfield(Base, first(ex.args)), _PyVal[args...])
end

function _jax_copy_offset(ctx, index, var)
    Meta.isexpr(index, :call) && last(index.args) === var &&
        _jax_map_scalar_expr(ctx, index, Set([var])) || return nothing
    # Translate through the ordinary scalar dispatch, including wrappers.
    # Only a pure sum ending in the induction variable is a contiguous copy.
    scope = _JaxScope(ctx.scope)
    inner = _JaxContext(ctx.mod, scope, ctx.recipe, ctx.source_module, copy(ctx.locals), ctx.captures;
                        caller = ctx)
    inner.traced_branches = ctx.traced_branches
    item = _jax_identifier(scope.used, :copy_index)
    inner.locals[var] = _PyVal(item, Int)
    before = _JAX_EFFECTS[]
    result = _jax_expr(inner, index)
    result.T === Int && isempty(scope.lines) && _JAX_EFFECTS[] == before || return nothing
    parsed = Meta.parse(result.code; raise=false)
    Meta.isexpr(parsed, :call) && length(parsed.args) >= 3 &&
        first(parsed.args) === :+ && last(parsed.args) === Symbol(item) || return nothing
    terms = parsed.args[2:end-1]
    operands = Dict(Symbol(v.code) => v for v in values(ctx.locals) if v.T === Int)
    _jax_copy_integer(ctx, length(terms) == 1 ? only(terms) : Expr(:call, :+, terms...), operands)
end

# Resolve the authored comparison through the normal scalar emitter. A wrapper
# can implement Base's comparison too. Only a single pure comparison of the
# entry against zero qualifies, including the semantics of unordered values.
function _jax_map_sign(ctx, condition, op, entry, T)
    Meta.isexpr(condition, :call) && length(condition.args) >= 3 &&
        condition.args[end-1] === entry && condition.args[end] isa Real &&
        iszero(condition.args[end]) || return false
    scope = _JaxScope(ctx.scope)
    inner = _JaxContext(ctx.mod, scope, ctx.recipe, ctx.source_module, copy(ctx.locals), ctx.captures;
                        caller = ctx)
    inner.traced_branches = ctx.traced_branches
    variable = _jax_identifier(scope.used, :map_entry)
    inner.locals[entry] = _PyVal(variable, T)
    before = _JAX_EFFECTS[]
    result = _jax_expr(inner, condition)
    isempty(scope.lines) && _JAX_EFFECTS[] == before &&
        result.code in (variable * " " * string(op) * " 0", variable * " " * string(op) * " 0.0")
end

# Numerical straight-line expressions only. Arrays other than the one
# selected entry, writes in a call's arguments and nested control flow are
# outside this independence proof.
function _jax_map_scalar_expr(ctx, x, locals)
    x isa Symbol && return x in locals || haskey(ctx.locals, x) && _jax_is_scalar(ctx.locals[x].T)
    x isa Number && return true
    x isa QuoteNode && return x.value isa Union{Number,Symbol,Type}
    x isa GlobalRef && return isdefined(x.mod, x.name) &&
        getfield(x.mod, x.name) isa Union{Number,Function,Type}
    Meta.isexpr(x, :call) || return false
    # Typed singleton constructors occur in dispatch wrappers for arithmetic.
    # A closure or an indexed callee can capture a mutable array.
    head = first(x.args)
    f = if Meta.isexpr(head, :., 2) && head.args[1] isa Module && head.args[2] isa QuoteNode
        mod, name = head.args[1], head.args[2].value
        name isa Symbol && isdefined(mod, name) ? getglobal(mod, name) : nothing
    else
        _jax_call_callee(ctx, head)
    end
    (f isa Union{Function,Type} || length(x.args) == 1 && Meta.isexpr(head, :curly)) || return false
    all(a -> _jax_map_scalar_expr(ctx, a, locals), x.args[2:end])
end

function _jax_map_bindings(ctx, statements, names)
    for st in statements
        _jax_map_assignment(st) || return false
        lhs, rhs = st.args
        lhs isa Symbol && !(lhs in names) && !haskey(ctx.locals, lhs) || return false
        _jax_map_scalar_expr(ctx, rhs, names) || return false
        push!(names, lhs)
    end
    true
end

function _jax_signed_map(ctx, i, body, lo, hi)
    statements = _jax_map_statements(body)
    length(statements) >= 2 && _jax_map_assignment(first(statements)) || return nothing
    entry, read = first(statements).args
    entry isa Symbol || return nothing
    !haskey(ctx.locals, entry) && Meta.isexpr(read, :ref, 2) && read.args[2] === i || return nothing
    source = _symbol_get(ctx.locals, read.args[1], nothing)
    source === nothing && return nothing
    _jax_lane_number_vector(source) || return nothing
    key = get(ctx.scope.prepared_keys, source.code, nothing)
    key === nothing && return nothing
    branch = last(statements)
    Meta.isexpr(branch, :if, 3) && _jax_map_sign(ctx, branch.args[1], :>, entry, eltype(source.T)) || return nothing
    negative = branch.args[3]
    Meta.isexpr(negative, :elseif) || return nothing
    conditions = _jax_map_statements(negative.args[1])
    length(conditions) == 1 && _jax_map_sign(ctx, only(conditions), :<, entry, eltype(source.T)) || return nothing
    length(negative.args) == 2 || return nothing
    prefix = statements[2:end-1]
    names = Set{Symbol}((entry::Symbol,))
    _jax_map_bindings(ctx, prefix, names) || return nothing
    arms = _jax_map_statements.((branch.args[2], negative.args[2]))
    out = nothing
    for arm in arms
        isempty(arm) && return nothing
        allowed = copy(names)
        _jax_map_bindings(ctx, arm[1:end-1], allowed) || return nothing
        st = arm[end]
        _jax_map_assignment(st) || return nothing
        lhs, rhs = st.args
        Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === i && lhs.args[1] isa Symbol &&
            _jax_map_scalar_expr(ctx, rhs, allowed) || return nothing
        out === nothing || lhs.args[1] === out || return nothing
        out = lhs.args[1]
    end
    original = _symbol_get(ctx.locals, out, nothing)
    original === nothing && return nothing
    _jax_lane_number_vector(original) && !_jax_slots(original) || return nothing
    outer = ctx.scope
    saved = copy(ctx.locals)
    functions = Pair{String,Vector{String}}[]
    before = _JAX_EFFECTS[]
    effects_mark = _jax_effects_mark()
    facts = length(_JAX_FACTS)
    try
        for (j, arm) in enumerate(arms)
            f = _jax_fresh(ctx, :mapped_arm)
            inner = _JaxScope(outer)
            inner.indent = outer.indent + 2
            item = _jax_identifier(inner.used, entry)
            ctx.scope = inner
            ctx.locals = copy(saved)
            ctx.locals[entry] = _PyVal(item, eltype(source.T))
            # Each arm maps only the entries of its sign (`_rk_sign_groups`),
            # so a check its sign implies cannot fail (`sqrt(-x)` for `x < 0`).
            resize!(_JAX_FACTS, facts)
            push!(_JAX_FACTS, (inner, item * (j == 1 ? " > 0" : " < 0")))
            _jax_statements(ctx, prefix; value=false)
            # The default arm leaves the old slot intact. Dropping its
            # unused prefix is safe only for total scalar arithmetic.
            all(line -> occursin(r"^ *[A-Za-z_][A-Za-z_0-9]* = [A-Za-z_0-9. ()+*\-]+$", line) &&
                        !occursin(r"[A-Za-z_0-9] *\(|\*\*", line), inner.lines) || return nothing
            _jax_statements(ctx, arm[1:end-1]; value=false)
            v = _jax_expr(ctx, arm[end].args[2])
            _jax_is_scalar(v.T) || return nothing
            stored = _jax_stored(ctx, eltype(original.T), v)
            _jax_emit!(ctx, "return " * stored.code)
            _JAX_EFFECTS[] == before || return nothing
            push!(functions, f => ["    "^(outer.indent + 1) * "def " * f * "(" * item * "):"; inner.lines])
            ctx.scope = outer
        end
    finally
        ctx.scope = outer
        ctx.locals = saved
        _jax_restore_effects!(effects_mark)
        resize!(_JAX_FACTS, facts)
    end
    schedule = _jax_prepared_bound!(ctx, :sign_groups, key)
    result = _jax_fresh(ctx, :mapped)
    _jax_emit!(ctx, "if " * hi.code * " == " * source.code * ".shape[0] == " * original.code * ".shape[0]:")
    outer.indent += 1
    parts = String[]
    for (j, (f, lines)) in enumerate(functions)
        append!(outer.lines, lines)
        indices = schedule * "[" * string(j-1) * "]"
        # An absent arm does not even trace its body.
        part = _jax_fresh(ctx, :mapped_part)
        _jax_emit!(ctx, part * " = jax.vmap(" * f * ")(" * source.code * "[" * indices *
                       "]) if " * indices * ".shape[0] else " * original.code * "[:0]")
        push!(parts, part)
    end
    push!(parts, original.code * "[" * schedule * "[2]]")
    _jax_emit!(ctx, result * " = jnp.concatenate((" * join(parts, ", ") * "))[" * schedule * "[3]]")
    outer.indent -= 1
    # The authored range can cover a prefix or exceed either vector. Keep
    # the usual loop, with its original bounds and index semantics, then.
    _jax_emit!(ctx, "else:")
    outer.indent += 1
    try
        _jax_sequential_range(ctx, i, body, lo, hi)
        _jax_emit!(ctx, result * " = " * ctx.locals[out::Symbol].code)
    finally
        outer.indent -= 1
    end
    ctx.locals[out::Symbol] = _PyVal(result, original.T)
    _PyVal("None", Nothing, true)
end

# Copy an aligned prefix, fill a diagonal, or write a contiguous strip into
# a privately allocated array. Match the store before emitting any code.
function _jax_prefix_store(ctx, var, body, hi)
    hi.T isa Type && hi.T <: Integer && hi.T !== Bool || return nothing
    vars = Symbol[var]
    stops = String[hi.code]
    shape_width = false
    statements = _jax_map_statements(body)
    length(statements) == 1 || return nothing
    store = only(statements)
    if Meta.isexpr(store, :for, 2)
        binding, inner = store.args
        Meta.isexpr(binding, :(=), 2) || return nothing
        index, range = binding.args
        index isa Symbol && index !== var && Meta.isexpr(range, :call, 3) &&
            range.args[1] === :(:) && range.args[2] === 1 || return nothing
        stop = range.args[3]
        stop === var && return nothing
        width = stop isa Int ? _jax_literal(stop) : _symbol_get(ctx.locals, stop, nothing)
        width !== nothing && width.static && width.T === Int || return nothing
        shape_width = !(stop isa Int)
        push!(vars, index)
        push!(stops, width.code)
        statements = _jax_map_statements(inner)
        length(statements) == 1 || return nothing
        store = only(statements)
    end
    _jax_map_assignment(store) || return nothing
    lhs, rhs = store.args
    Meta.isexpr(lhs, :ref) && first(lhs.args) isa Symbol || return nothing
    name, indices = lhs.args[1]::Symbol, lhs.args[2:end]
    dest = get(ctx.locals, name, nothing)
    _jax_plain_copy_array(ctx, dest) && ndims(dest.T) == length(indices) || return nothing
    frame = _jax_frame()
    private = frame !== nothing && (name in frame.private_arrays || _jax_unescaped_array(ctx, name, body)) &&
        hi.T === Int && isprimitivetype(eltype(dest.T))
    shape_width && !private && return nothing
    row = nothing
    source_index = nothing
    source_axis = 0
    offset = nothing
    diagonal = length(vars) == 1 && indices == Any[var, var] &&
        rhs isa Number && typeof(rhs) === eltype(dest.T)
    if diagonal
        axes = [0, 1]
        bounds = String[hi.code * " <= " * dest.code * ".shape[" * string(ax) * "]" for ax in axes]
        positions = "jnp.arange(" * hi.code * ")"
        selection = positions * ", " * positions
        value = (_jax_literal(rhs)::_PyVal).code
    else
        Meta.isexpr(rhs, :ref) || return nothing
        source_indices = rhs.args[2:end]
        source = first(rhs.args)
        source isa Symbol || return nothing
        source in vars && return nothing
        # Reads through this reshape must see writes to its parent in order.
        frame !== nothing && haskey(frame.matrix_reshape_sources, source) && return nothing
        src = get(ctx.locals, source, nothing)
        _jax_plain_copy_array(ctx, src) && ndims(src.T) == length(source_indices) &&
            eltype(src.T) === eltype(dest.T) || return nothing
        lanes = Any[vars...]
        if private && length(vars) == length(indices) == 1 && indices == lanes &&
           length(source_indices) == 2 && count(a -> a === var, source_indices) == 1
            source_axis = source_indices[1] === var ? 1 : 0
            at = source_indices[source_axis + 1]
            source_index = at isa Int ? _jax_literal(at) : _symbol_get(ctx.locals, at, nothing)
            source_index !== nothing && source_index.T === Int || return nothing
            bounds = [hi.code * " <= " * dest.code * ".shape[0]",
                      hi.code * " <= " * src.code * ".shape[" * string(1 - source_axis) * "]",
                      src.code * ".shape[" * string(source_axis) * "] > 0"]
        elseif source_indices != lanes
            return nothing
        elseif indices == lanes
            bounds = String[]
            for (ax, stop) in enumerate(stops), v in (dest, src)
                push!(bounds, stop * " <= " * v.code * ".shape[" * string(ax - 1) * "]")
            end
        elseif private && length(vars) == length(indices) == 1 && source !== name
            offset = _jax_copy_offset(ctx, only(indices), var)
            offset === nothing && return nothing
            bounds = [hi.code * " <= " * v.code * ".shape[0]" for v in (src, dest)]
        else
            private && length(vars) == 1 && length(indices) == 2 &&
                indices[2] === var && indices[1] !== var || return nothing
            at = first(indices)
            row = at isa Int ? _jax_literal(at) : _symbol_get(ctx.locals, at, nothing)
            row !== nothing && row.T === Int || return nothing
            bounds = [hi.code * " <= " * dest.code * ".shape[1]",
                      hi.code * " <= " * src.code * ".shape[0]", dest.code * ".shape[0] > 0"]
        end
        selection = join((":" * stop for stop in stops), ", ")
        source_selection = if source_index === nothing
            selection
        elseif source_axis == 0
            _jax_minus_one(source_index) * ", " * selection
        else
            selection * ", " * _jax_minus_one(source_index)
        end
        value = src.code * "[" * source_selection * "]"
    end

    # Python resolves shape tests at trace time. On an inactive Julia branch
    # an impossible range must only raise when that branch is selected.
    result = _jax_fresh(ctx, :block)
    _jax_emit!(ctx, "if " * join((stop * " <= 0" for stop in stops), " or ") * ":")
    _jax_emit!(ctx, "    " * result * " = " * dest.code)
    if !diagonal && !private && length(vars) > 1
        # Reshapes can share storage with a different leading dimension. Such
        # a copy can read a preceding store as the authored rows advance.
        _jax_emit!(ctx, "elif " * dest.code * ".shape[0] != " * src.code * ".shape[0] and " * join(bounds, " and ") * ":")
        ctx.scope.indent += 1
        _jax_sequential_range(ctx, var, body, _jax_literal(1), hi)
        _jax_emit!(ctx, result * " = " * ctx.locals[name].code)
        ctx.scope.indent -= 1
    end
    _jax_emit!(ctx, "elif " * join(bounds, " and ") * ":")
    if source_index !== nothing
        ctx.scope.indent += 1
        _jax_check_copy_index!(ctx, source_index, "1", src.code * ".shape[" * string(source_axis) * "]",
                               "BoundsError: copy source index exceeds array dimensions")
        ctx.scope.indent -= 1
    end
    if offset !== nothing
        ctx.scope.indent += 1
        _jax_check_copy_index!(ctx, offset, "0", dest.code * ".shape[0] - " * hi.code,
                               "BoundsError: block exceeds array dimensions")
        _jax_emit!(ctx, result * " = jax.lax.dynamic_update_slice(" * dest.code * ", " * value *
            ", (" * (offset.code::String) * ",))")
        ctx.scope.indent -= 1
    elseif row === nothing
        _jax_emit!(ctx, "    " * result * " = " * dest.code * ".at[" * selection * "].set(" * value * ")")
    else
        ctx.scope.indent += 1
        _jax_check_copy_index!(ctx, row, "1", dest.code * ".shape[0]", "BoundsError: row exceeds array dimensions")
        offset = _jax_minus_one(row)
        _jax_emit!(ctx, result * " = jax.lax.dynamic_update_slice(" * dest.code * ", " *
            src.code * "[None, :" * hi.code * "], (" * offset * ", jnp.zeros_like(" * offset * ")))")
        ctx.scope.indent -= 1
    end
    _jax_emit!(ctx, "else:")
    ctx.scope.indent += 1
    _jax_masked_check(ctx, _PyVal("False", Bool), repr("BoundsError: block exceeds array dimensions"))
    _jax_emit!(ctx, result * " = " * dest.code)
    ctx.scope.indent -= 1
    ctx.locals[name] = _PyVal(result, dest.T, false, "", "", 0, _jax_kept_array(dest))
    _PyVal("None", Nothing, true)
end

# A loop whose steps are independent runs them side by side: `jax.vmap` over
# its indices, whether the length is known while JAX traces or is a padded
# row's. Each step only writes its own slice of fresh arrays, the entries at
# its index along one axis, and carries nothing else. It takes those slices as
# arguments: a partially written slice keeps its original entries, even if a
# constructor argument has since changed. No scatter or repeated allocation.
#
# The steps still run one after another, through the same step function, where
# the module knows while JAX traces that this is needed or better:
# - An array's shape makes a check of some step fail. The first failure must
#   be the loop's, and `jax.vmap` runs a check for all steps at once.
# - On a CPU, a step has a loop of its own. If data decide how long that loop
#   runs, a map repeats it for every step until the last has finished: on one
#   core up to 11 times the loop's time, on a GPU less than a tenth of it. If
#   the inner loop is mapped, mapping both makes arrays larger than the cache:
#   on one core twice the time for 100 chains, where the inner map alone took
#   the loops' time (and a tenth of it for one chain).
const _JAX_STEPS = """
def _rk_steps(run, arrays, axes, steps, ordered):
    # `run(step, slices)` for the steps 1 to `steps`, side by side or, if
    # `ordered`, one after another. It returns the slices it leaves, which are
    # joined along `axes`, and its checks.
    if ordered:
        rows = tuple(jnp.moveaxis(array, axis, 0) for array, axis in zip(arrays, axes))
        rows, checks = jax.lax.map(lambda item: run(*item), (jnp.arange(1, steps + 1), rows))
        return tuple(jnp.moveaxis(new, 0, axis) for new, axis in zip(rows, axes)), checks
    return jax.vmap(run, in_axes=(0, axes), out_axes=(axes, 0))(jnp.arange(1, steps + 1), arrays)
"""
const _JAX_MAPPED_ROWS = """
def _rk_mapped_rows(position, arrays, axes, steps, reach=None, ordered=False):
    # The independent steps 1 to `steps` of a loop. A step takes its slice of
    # each array along `axes` and returns the slices it leaves. A step past
    # `reach`, the end of a padded row, leaves them as they are.
    if steps == 0:
        return arrays

    def run(step, rows):
        def taken(rows):
            return tuple(jnp.asarray(new, row.dtype) for new, row in zip(position(step, rows), rows))
        if reach is None:
            return taken(rows), ()
        return jax.lax.cond(step <= reach, taken, lambda rows: rows, rows), ()
    return _rk_steps(run, arrays, axes, steps, ordered)[0]
"""
# Under `jax.vmap` every step runs a check before any step runs the next one,
# where the loop finishes a step first. So steps that can fail different checks
# return them, and the loop's first failure is found among them.
const _JAX_CHECKED_ROWS = """
def _rk_checked_rows(position, arrays, axes, steps, count, reach=None, ordered=False):
    # As _rk_mapped_rows, for steps that also return their `count` runtime
    # checks (None for one that holds in every step). Returns each check too:
    # it fails only if it is the first that fails in the loop's order, by step
    # and then by check.
    if steps == 0:
        return arrays, (None,) * count

    def run(step, rows):
        def taken(rows):
            new, checks = position(step, rows)
            return tuple(jnp.asarray(n, row.dtype) for n, row in zip(new, rows)), checks

        def skipped(rows):
            checks = jax.eval_shape(taken, rows)[1]
            return rows, jax.tree.map(lambda c: jnp.ones(c.shape, c.dtype), checks)
        if reach is None:
            return taken(rows)
        return jax.lax.cond(step <= reach, taken, skipped, rows)
    rows, checks = _rk_steps(run, arrays, axes, steps, ordered)
    held = [k for k, check in enumerate(checks) if check is not None]
    if not held:
        return rows, checks
    failed = jnp.logical_not(jnp.stack([checks[k] for k in held], axis=1)).ravel()
    first = jnp.where(jnp.any(failed), jnp.argmax(failed) % len(held), len(held))
    return rows, tuple(first != held.index(k) if k in held else None for k in range(count))
"""
# A recurrence, `y[t] = a * y[t - 1] + x[t]`: a step also reads the slices that the last few
# steps left. Or a loop that carries a value and stores it, `s = a * s + x[t]; y[t] = s`. If
# the loop carried the whole array instead, each step's derivative would be as long as the array.
const _JAX_RECURRING_ROWS = """
def _rk_recurring_rows(position, arrays, axes, steps, before, state):
    # The steps 1 to `steps` of a loop, one after another. As _rk_mapped_rows, but a step
    # also takes, for each array, the slices of the steps before it, the last one last, and
    # the `state` that the loop carries. `before()` gives the slices before the first step.
    if steps == 0:
        return arrays, state

    def run(carry, item):
        before, state = carry
        new, state = position(*item, before, state)
        new = tuple(jnp.asarray(n, row.dtype) for n, row in zip(new, item[1]))
        return (tuple(b[1:] + (n,) if b else b for b, n in zip(before, new)), state), new
    rows = tuple(jnp.moveaxis(array, axis, 0) for array, axis in zip(arrays, axes))
    (_, state), rows = jax.lax.scan(run, (before(), state), (jnp.arange(1, steps + 1), rows))
    return tuple(jnp.moveaxis(new, 0, axis) for new, axis in zip(rows, axes)), state
"""

# The name a loop's body indexes with: its variable, or the position's name in
# a loop over `enumerate`.
_jax_loop_index(var::Symbol) = var
_jax_loop_index(var) = nothing
function _jax_loop_index(e::_JaxLoopElement)
    names, parts = e.target, e.element
    Meta.isexpr(names, :tuple) && Meta.isexpr(parts, :tuple) && length(names.args) == length(parts.args) ||
        return nothing
    k = findfirst(k -> parts.args[k] === e.position && names.args[k] isa Symbol, eachindex(parts.args))
    k === nothing ? nothing : names.args[k]
end

# A length's Python code as an expression of the names that define it: a local
# (`n = x.shape[0]`) as its definition, and a vector's `x.size` as its shape's
# entry. A name is bound once in a scope and its nested ones, so lengths of
# equal text are equal, and a rebound Julia local has another name.
function _jax_length_code(ctx, spelled::AbstractString)
    code = String(spelled)
    while occursin(r"^[A-Za-z_]\w*$", code)
        definition = _jax_definition(ctx.scope, code)::Union{Nothing,SubString{String}}
        (definition === nothing || definition == code) && break
        code = String(definition)
    end
    # An entry of a tuple written out: `(x.size, 2)[0]`.
    m = match(r"^\(([^()]*?),?\)\[(\d+)\]$", code)
    if m !== nothing
        parts = split(m[1]::SubString{String}, ", ")
        k = parse(Int, m[2]) + 1
        k <= length(parts) && return _jax_length_code(ctx, parts[k])
    end
    m = match(r"^([A-Za-z_]\w*)\.size$", code)
    m !== nothing && any(v -> v.code == m[1] && _jax_is_array(v.T) && _jax_rank(v.T) == 1, values(ctx.locals)) ?
        m[1] * ".shape[0]" : code
end
# What `name = <code>`, the one statement that binds `name` in a function's own
# lines, binds it to.
function _jax_definition(scope, name)
    prefix = name * " = "
    while scope !== nothing
        found = findall(line -> startswith(lstrip(line), prefix), scope.lines)
        if !isempty(found)
            line = scope.lines[last(found)]
            margin = "    "^scope.indent
            length(found) == 1 && startswith(line, margin * prefix) || return nothing
            return chopprefix(line, margin * prefix)
        end
        scope = scope.parent
    end
    nothing
end
# Whether the loop end `hi` is the length of an axis with these spellings.
# `eachindex(x, y)` ends at the least of its arguments' lengths.
function _jax_covers(ctx, hi::AbstractString, lengths)
    m = match(r"^min\(([^()]*)\)$", hi)
    ends = m === nothing ? [hi] : split(m[1], ", ")
    known = Set{String}(_vector(n -> _jax_length_code(ctx, n), String, lengths))
    all(n -> (_jax_length_code(ctx, n)::String) in known, ends)
end

# The arrays the loop's steps write, each with the axis along which a step
# writes only the entries at its own index, or `nothing` without a proof that
# the steps are independent and that they span the axis. With `carried`, the
# locals without this proof are added to it instead, and the steps may depend
# on each other through these and through the entries up to `back` steps behind.
function _jax_row_arrays(ctx::_JaxContext, var, body, hi; back::Int = 0, carried = nothing)
    index = _jax_loop_index(var)
    frame = _jax_frame()
    index !== nothing && frame !== nothing && frame.function_body || return nothing
    assigned = _jax_carried_names!(ctx, Set{Symbol}(), body)
    any(in(assigned), _jax_loop_targets(var)) && return nothing
    if carried !== nothing
        assigned = _jax_slot_aliases!(ctx, _jax_loop_carried_names(ctx, body))
    end
    names = sort!([n for n in assigned if haskey(ctx.locals, n)])
    arrays = Tuple{Symbol,Int}[]
    for n in names
        axis = _jax_row_axis(ctx, n, body, hi, index, back)
        if axis !== nothing
            push!(arrays, (n, axis))
        elseif carried === nothing
            return nothing
        else
            push!(carried, n)
        end
    end
    isempty(arrays) ? nothing : arrays
end
function _jax_row_axis(ctx, n, body, hi, index, back)
    v = ctx.locals[n]
    v.T isa Type && v.T <: Union{Vector,Matrix} && isprimitivetype(eltype(v.T)) &&
        _jax_plain_copy_array(ctx, _PyVal(v.code, v.T, false, "", "", 0, v.origin)) &&
        _jax_unescaped_array(ctx, n, body) || return nothing
    axes = Dict(n => collect(1:ndims(v.T)))
    _jax_row_writes!(ctx, axes, body, index, back) || return nothing
    lengths = _jax_axis_spellings(ctx, n)
    spanned(axis) = v.padded & ~(1 << (axis - 1)) == 0 && _jax_covers(ctx, hi.code, lengths[axis])
    k = findfirst(spanned, axes[n])
    k === nothing ? nothing : axes[n][k]
end
# Every known spelling of each axis's length of an array the proof covers.
function _jax_axis_spellings(ctx, name)
    frame, v = _jax_frame(), ctx.locals[name]
    owned = get(frame.owned_rows, name, nothing)
    _vector(Vector{String}, 1:(ndims(v.T)::Int)) do k
        push!(owned === nothing ? String[frame.fresh_lengths[name][k]] : copy(owned[k]),
              v.padded & (1 << (k - 1)) == 0 ? _py_atom(v.code) * ".shape[" * string(k - 1) * "]" : v.extent)
    end
end

# Whether `ex` reads and writes the arrays only at `var` in one index position, the
# same in every access to an array (`A[var] = v`, `A[c, var] += v`, `A[:, var] .= v`),
# otherwise asks only for their shape, never rebinds `var` and leaves the loop only at
# its end. `axes` keeps each array's possible positions. A step may also read the entries
# up to `back` steps behind its own, `A[var - 1]`.
function _jax_row_writes!(ctx, axes::Dict{Symbol,Vector{Int}}, ex, var::Symbol, back::Int = 0)
    ex isa Symbol && return !haskey(axes, ex)
    ex isa Expr || return true
    ex.head in (:quote, :inert) && return true
    # An anonymous function that names none of the arrays only computes a value.
    ex.head === :-> && return !_any_of(A -> _kernel_mentions(ex, A), keys(axes))
    ex.head in (:break, :continue, :return, :let, :function, :global, :symbolicgoto, :symboliclabel) && return false
    ex.head === :macrocall &&
        return _jax_transparent_macro(ex) && _jax_row_writes!(ctx, axes, last(ex.args), var, back)
    _jax_shape_query(ctx, ex, n -> _symbol_haskey(axes, n)) && return true
    parts = ex.args
    _jax_map_assignment(ex) && first(parts) === var && return false
    # A store is at the step's own entry.
    back > 0 && _kernel_assignment_head(ex.head) && !_jax_row_writes!(ctx, axes, first(parts), var) && return false
    # `A[i] .= v` writes into the entry, which has to be an array.
    _jax_dotted_store(ex) && Meta.isexpr(first(parts), :ref, 2) && _symbol_haskey(axes, first(first(parts).args)) && return false
    if ex.head === :ref && _symbol_haskey(axes, first(parts))
        array = first(parts)::Symbol
        indices, positions = parts[2:end], axes[array]
        # One index per axis: `A[i]` of a matrix counts through its columns.
        length(indices) == ndims(ctx.locals[array].T) || return false
        filter!(k -> indices[k] === var || _jax_steps_back(ctx, indices[k], var) in 1:back, positions)
        isempty(positions) && return false
        parts = indices
    end
    _all_of(a -> _jax_row_writes!(ctx, axes, a, var, back), parts)
end
# The literal `k` of an index `var - k`, or 0.
_jax_steps_back(ctx, ex, var) =
    Meta.isexpr(ex, :call, 3) && ex.args[2] === var && ex.args[3] isa Int &&
        _jax_call_callee(ctx, ex.args[1]) === (-) ? ex.args[3] : 0

# The value an array of element type `E` stores, for a step's own entry of it
# (`_jax_stored`).
struct _JaxRowStore{E} <: Function end
function _jax_call_positional(ctx::_JaxContext, ::_JaxRowStore{E}, args::Vector{_PyVal}) where {E}
    v = only(args)
    S = _jax_eltype(v.T)
    _jax_is_scalar(v.T) && S isa Type && isconcretetype(S) && S <: _JaxBranchReal ||
        _jax_error("storing a `", v.T, "` in one entry", _jax_where(ctx))
    stored = _jax_stored(ctx, E, v)
    _PyVal(stored.code, E, stored.static)
end

# `ex` with the step's slice `rows[A]` for each `A[..., var, ...]` it reads or writes:
# `row[...]` without that index, or `row` where the slice is a single entry. An earlier
# step's slice gets a name in `before`, by its array and the number of steps back.
function _jax_row_rewrite(ctx, ex, rows, var, before)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    again(a) = _jax_row_rewrite(ctx, a, rows, var, before)
    if (_jax_map_assignment(ex) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 &&
       Meta.isexpr(ex.args[1], :ref, 2) && _symbol_haskey(rows, ex.args[1].args[1])
        array = ex.args[1].args[1]::Symbol
        # A single entry, which takes the array's element type.
        row, value = again(ex.args[1]), again(ex.args[2])
        ex.head === :(=) || (value = Expr(:call, _JAX_UPDATING[ex.head], row, value))
        return Expr(:(=), row, Expr(:call, _JaxRowStore{eltype(ctx.locals[array].T)}(), value))
    end
    if ex.head === :ref && _symbol_haskey(rows, ex.args[1])
        read = ex.args[1]::Symbol
        row, axis = rows[read]::Tuple{Symbol,Int}
        back = _jax_steps_back(ctx, ex.args[axis+1], var)::Int
        back > 0 && (row = get!(() -> gensym(read), before, (read, back)))
        rest = Any[again(a) for a in ex.args[setdiff(2:end, axis + 1)]]
        return isempty(rest) ? row : Expr(:ref, row, rest...)
    end
    args = Any[again(a) for a in ex.args]
    all(k -> args[k] === ex.args[k], eachindex(args)) ? ex : Expr(ex.head, args...)
end

# A loop whose steps depend on each other, but only through what the loop carries and the last
# entries of the arrays it stores. A local that a step gives a wider type is carried as that.
function _jax_recurring_rows(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal)
    locals = copy(ctx.locals)
    result = _jax_settled_carry(() -> _jax_mapped_rows(ctx, var, body, lo, hi; recurring = true), ctx, body)
    result === nothing && (empty!(ctx.locals); merge!(ctx.locals, locals))
    result
end
function _jax_mapped_rows(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal; recurring::Bool = false)
    ctx.host === nothing && ctx.mod.layout !== :chains && hi.T === Int || return nothing
    # The entries before the first step's, which keep what they have.
    skipped = something(tryparse(Int, lo.code), 0) - 1
    skipped >= 0 || return nothing
    padded = _jax_padded_stop(lo, hi)
    padded && skipped > 0 && return nothing
    padded || lo.static && hi.static || return nothing
    recurring && padded && return nothing
    carried = Symbol[]
    arrays = recurring ? _jax_row_arrays(ctx, var, body, hi; back = skipped, carried) :
        _jax_row_arrays(ctx, var, body, hi)
    arrays === nothing && return nothing
    steps = padded ? _jax_trip_bound(ctx, lo, hi) :
        skipped == 0 ? hi.code : "max(" * _py_infix("-", [hi.code, string(skipped)]) * ", 0)"
    initial = _PyVal[ctx.locals[A] for (A, _) in arrays]
    rows = Dict{Symbol,Tuple{Symbol,Int}}(A => (gensym(A), axis) for (A, axis) in arrays)
    before = Dict{Tuple{Symbol,Int},Symbol}()
    rewritten = _jax_row_rewrite(ctx, body, rows, _jax_loop_index(var), before)
    recurring && isempty(before) && isempty(carried) && return nothing
    frame, outer = _jax_frame(), ctx.scope
    nested = !isempty(frame.owned_rows)
    owned = _vector(((A, axis),) -> first(rows[A]) => deleteat!(_jax_axis_spellings(ctx, A), axis),
                    Pair{Symbol,Vector{Vector{String}}}, arrays)
    emitted = length(outer.lines)
    effects_mark = _jax_effects_mark()
    saved, unbound, source = copy(ctx.locals), copy(ctx.unbound), frame.source
    carry_in = _PyVal[_jax_carry_value(ctx, ctx.locals[n]) for n in carried]
    fname = _jax_fresh(ctx, :position)
    step = _jax_fresh(ctx, padded || skipped > 0 ? :step : _jax_loop_hint(var))
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    buffers = _jax_fresh(ctx, :rows)
    push!(inner.used, step, buffers)
    earlier, state = recurring ? (_jax_fresh(ctx, :before), _jax_fresh(ctx, :state)) : ("", "")
    recurring && push!(inner.used, earlier, state)
    carry_out, state_names = _PyVal[], String[]
    ctx.scope = inner
    result = try
        frame.source = _jax_replace_node(source, body, rewritten)
        merge!(frame.owned_rows, Dict(owned))
        # The first line, which `_jax_loop_checks!` extends.
        append!(state_names, String[_jax_identifier(inner.used, n) for n in carried])
        isempty(carried) ||
            _jax_emit!(ctx, _jax_tuple_code([_PyVal(n, Any) for n in state_names]) * " = " * state)
        for (n, name, v) in _zip(carried, state_names, carry_in)
            ctx.locals[n] = _jax_carried_local(ctx, name, v)
        end
        names = String[_jax_identifier(inner.used, A) for (A, _) in arrays]
        _jax_emit!(ctx, "(" * join(names, ", ") * (length(names) == 1 ? ",)" : ")") * " = " * buffers)
        for ((A, _), name, v) in _zip(arrays, names, initial)
            E = eltype(v.T)
            ctx.locals[first(rows[A])] = _PyVal(name, ndims(v.T) == 1 ? E : Vector{E}, false, "", "", 0,
                                                ndims(v.T) == 1 ? nothing : _jax_carried_origin(v))
            for ((B, back), name) in sort!(collect(before); by = first)
                B === A || continue
                slice = string(earlier, "[", findfirst(a -> first(a) === A, arrays) - 1, "][-", back, "]")
                ctx.locals[name] = _PyVal(slice, ndims(v.T) == 1 ? E : Vector{E})
            end
        end
        take_step(index) = _jax_with_data_reach(padded) do
            _jax_bind_loop!(ctx, var, _jax_range_index(index, lo, hi))
            _jax_hide_body_locals!(ctx, rewritten, _jax_loop_targets(var))
            _jax_statements(ctx, _jax_map_statements(rewritten); value = false)
            _jax_carry_widens(ctx, carried, carry_in)
        end
        if padded
            kept = _jax_fresh(ctx, :kept)
            _jax_emit!(ctx, kept * " = " * _py_infix("<=", [step, hi.code]))
            index = _jax_fresh(ctx, _jax_loop_hint(var))
            _jax_emit!(ctx, index * " = jnp.minimum(" * step * ", " * hi.code * ")")
            _jax_with_guard(() -> take_step(index), inner, kept)
        elseif skipped > 0
            index = _jax_fresh(ctx, _jax_loop_hint(var))
            _jax_emit!(ctx, index * " = " * step * " + " * string(skipped))
            take_step(index)
        else
            take_step(step)
        end
        returned = String[ctx.locals[first(rows[A])].code for (A, _) in arrays]
        returned = "(" * join(returned, ", ") * (length(returned) == 1 ? ",)" : ")")
        append!(carry_out, _vector(((n, v),) -> _jax_carried_left(ctx, ctx.locals[n], v), _PyVal, _zip(carried, carry_in)))
        any(_jax_translation_only, carry_out) &&
            _jax_error("carrying a callable or type across a loop has no JAX translation", _jax_where(ctx))
        # `earlier` is a parameter of the step, unknown after the loop.
        checks = recurring ? _jax_loop_checks!(ctx, inner, state_names, state, [earlier * " = None"]) :
            _jax_step_checks!(ctx, inner, nested, hi.code)
        # A padded row is a plate cell's. Its plate reports each check over all
        # its cells, so the map still serves where the order is not known.
        recurring ? (returned, checks, "") :
            checks === nothing ? (padded ? (returned, Tuple{String,String}[], "") : nothing) :
            (returned, checks[1], padded ? "" : _jax_ordered_steps(ctx, inner.lines, checks[2]))
    catch e
        # A body the slices do not translate keeps the sequential loop.
        e isa JAXEmissionError || rethrow()
        nothing
    finally
        _each(row -> delete!(frame.owned_rows, first(row)), owned)
        frame.source = source
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
        ctx.unbound = unbound
    end
    if result === nothing
        resize!(outer.lines, emitted)
        _jax_restore_effects!(effects_mark)
        return nothing
    end
    returned, checks, ordered = result
    push!(outer.lines, "    "^outer.indent * "def " * fname * "(" * step * ", " * buffers *
                       (recurring ? ", " * earlier * ", " * state : "") * "):")
    append!(outer.lines, inner.lines)
    tuple_code(parts) = "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
    # Of a recurring loop, the checks that its state carries.
    failing, checks = recurring ? (checks, Tuple{String,String}[]) : (nothing, checks)
    failing === nothing || push!(carry_out, failing.failed)
    push!(outer.lines, "    "^inner.indent * "return " *
        (recurring ? "(" * returned * ", " * tuple_code([v.code for v in carry_out]) * ")" :
         isempty(checks) ? returned : "(" * returned * ", " * tuple_code(first.(checks)) * ")"))
    # The part of an array that the steps write, or that they leave as it is.
    part(v, axis, range) = _py_atom(v.code) * "[" * ":, "^(axis - 1) * range * "]"
    taken = String[skipped == 0 ? v.code : part(v, axis, string(skipped) * ":") for ((_, axis), v) in _zip(arrays, initial)]
    # The slices before the first step, as many as the steps read back.
    function first_slices((A, axis), v)
        reach = maximum((back for (B, back) in keys(before) if B === A); init = 0)
        tuple_code([part(v, axis, string(skipped - back)) for back in reach:-1:1])
    end
    call = "(" * join([fname; tuple_code(taken); tuple_code([axis - 1 for (_, axis) in arrays]);
                       steps; isempty(checks) ? String[] : string(length(checks));
                       recurring ? "lambda: " * tuple_code([first_slices(a, v) for (a, v) in _zip(arrays, initial)]) : String[];
                       recurring ? tuple_code([v.code for v in [carry_in; _jax_checks_start(failing)]]) : String[];
                       padded ? hi.code : String[];
                       isempty(ordered) ? String[] : "ordered=" * ordered], ", ") * ")"
    mapped = _jax_fresh(ctx, :mapped_rows)
    recurring || _jax_helper!(ctx, "_rk_steps", _JAX_STEPS)
    if recurring
        left = _jax_fresh(ctx, :loop_state)
        _jax_emit!(ctx, mapped * ", " * left * " = " *
                        _jax_helper!(ctx, "_rk_recurring_rows", _JAX_RECURRING_ROWS) * call)
        _jax_report_checks!(ctx, failing, left * "[-1]")
        for (k, (n, v)) in enumerate(_zip(carried, carry_in))
            ctx.locals[n] = _jax_loop_carried(ctx, left, k, v, carry_out[k])
        end
    elseif isempty(checks)
        _jax_emit!(ctx, mapped * " = " * _jax_helper!(ctx, "_rk_mapped_rows", _JAX_MAPPED_ROWS) * call)
    else
        held = _jax_fresh(ctx, :step_checks)
        _jax_emit!(ctx, mapped * ", " * held * " = " *
                        _jax_helper!(ctx, "_rk_checked_rows", _JAX_CHECKED_ROWS) * call)
        for (k, (_, check)) in enumerate(checks)
            holds = held * "[" * string(k - 1) * "]"
            _jax_emit!(ctx, "if " * holds * " is not None: " * replace(check, _JAX_HOLDS => holds))
        end
    end
    if skipped > 0
        # `mapped` gets its second value below: the comprehension reads a name with one.
        steps_made = mapped
        joined = ["jnp.concatenate((" * part(v, axis, ":" * string(skipped)) * ", " * steps_made * "[" * string(k - 1) *
                  "]), axis=" * string(axis - 1) * ")" for (k, ((_, axis), v)) in enumerate(_zip(arrays, initial))]
        mapped = _jax_fresh(ctx, :loop_rows)
        _jax_emit!(ctx, mapped * " = " * tuple_code(joined))
    end
    for (k, ((A, _), v)) in enumerate(_zip(arrays, initial))
        ctx.locals[A] = _jax_loop_carried(ctx, mapped, k, v)
    end
    _PyVal("None", Nothing, true)
end

# A loop whose steps only write one entry each through an index, which no step reads otherwise:
# all steps are one operation. `A[index[k]] += x[k]` adds terms. `A[index[k]] = x[k]` replaces
# entries, and `A[index[k], :] = X[k, :]` rows, where the last of several steps for a place counts.
const _JAX_ADD_ENTRIES = """
def _rk_add_entries(out, index, values):
    # Adds `values` to the entries of `out` at `index` (from 0), where an entry may occur more
    # than once. A GPU starts every step of a loop on its own, so there one scatter adds them all.
    # On a CPU the loop is the faster one, above all under `jax.vmap`.
    # Sizes that do not fit are an error that a check reports, or in a branch that does not run.
    if out.size == 0 or index.size == 0 or jnp.ndim(values) and values.size != index.size:
        return out

    def in_turn(out, index, values):
        return jax.lax.fori_loop(0, index.size, lambda k, o: o.at[index[k]].add(values[k]), out)

    def at_once(out, index, values):
        return out.at[index].add(values)
    values = jnp.broadcast_to(jnp.asarray(values, out.dtype), index.shape)
    return jax.lax.platform_dependent(out, index, values, cpu=in_turn, default=at_once)
"""
const _JAX_REPLACE_ENTRIES = """
def _rk_replace_entries(out, at, axis, values):
    # Stores `values` in `out[at]`, where `at[axis]` has the place of each step of a loop on that
    # axis (from 0). Of several steps for one place the last one counts, as in the loop: JAX does
    # not say which of them `.set` keeps. A GPU starts every step of a loop on its own, so there
    # one scatter stores them all. On a CPU the loop is the faster one.
    index, size = at[axis], out.shape[axis]
    if jnp.ndim(values) == 0:
        values = jnp.broadcast_to(jnp.asarray(values, out.dtype), index.shape)
    along = min(axis, values.ndim - 1)
    # Sizes that do not fit are an error that a check reports, or in a branch that does not run.
    if out.size == 0 or index.size == 0 or values.shape[along] != index.size:
        return out

    def store(out, index, value, **options):
        return out.at[(*at[:axis], index, *at[axis + 1:])].set(value, **options)

    def in_turn(out, index, values):
        def step(k, out):
            return store(out, index[k], jax.lax.dynamic_index_in_dim(values, k, along, keepdims=False))
        return jax.lax.fori_loop(0, index.size, step, out)

    def at_once(out, index, values):
        steps = jnp.arange(index.size, dtype=jnp.int32 if size + index.size < 2**31 else jnp.int64)
        index = index.astype(steps.dtype)
        last = jnp.zeros(size, steps.dtype).at[index].max(steps)
        # An earlier step for the same place stores behind the end instead, which is dropped.
        index = jnp.where(last[index] == steps, index, size + steps)
        return store(out, index, values, mode="drop", unique_indices=True)
    return jax.lax.platform_dependent(out, index, values, cpu=in_turn, default=at_once)
"""
function _jax_loop_stores(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal)
    var isa Symbol && ctx.host === nothing && ctx.mod.layout !== :chains && lo.static && hi.static || return nothing
    # A variable of a narrower type, in `0x01:n`, wraps around in products such as `k * k`.
    lo.origin isa NamedTuple && get(lo.origin, :range_eltype, Int) !== Int && return nothing
    stored, nonempty = _jax_stored_entry(ctx, var, body), _jax_nonempty(lo.code, hi.code)
    (stored === nothing || nonempty === false) && return nothing
    store() = _jax_store_entries!(ctx, var, stored, lo, hi, nonempty)
    # A loop without steps checks no index, also none that all its steps share.
    nonempty isa String && _jax_shared_index(Expr(:tuple, Expr(:ref, stored[1], stored[2]...), stored[3]), var) ?
        _jax_with_lane(store, ctx.scope, nonempty) : store()
end
# Whether `ex` has an index that is the same in every step, `j` in `A[k, j]`.
_jax_shared_index(ex, var) = ex isa Expr && _any_of(a -> _jax_shared_index(a, var) ||
    ex.head === :ref && a !== ex.args[1] && !_kernel_mentions(a, var) && !_jax_written_colon(a), ex.args)
function _jax_store_entries!(ctx::_JaxContext, var::Symbol, stored, lo::_PyVal, hi::_PyVal, nonempty)
    # Looked up with an unknown type, a name is compared by `isequal`, which other packages extend.
    name, indices, value, adds = stored[1]::Symbol, stored[2], stored[3], stored[4]::Bool
    target, k = ctx.locals[name], findfirst(i -> _kernel_mentions(i, var), indices)::Int
    range, entries = gensym(:range), gensym(:entries)
    saved, emitted, mark = copy(ctx.locals), length(ctx.scope.lines), _jax_effects_mark()
    try
        # The code below reads the array more than once.
        target = _jax_bind!(ctx, name, target)
        ctx.locals[range] = _PyVal("jnp.arange(" * lo.code * ", " * _jax_plus_one(hi) * ")", UnitRange{Int}, true)
        steps(ex) = _jax_all_steps(ex, var, range, Expr(:call, :(:), lo, hi))
        at = indices[k] === var ? steps(var)[2] : begin
            places = ctx.locals[entries] = _jax_bind!(ctx, :entries, _jax_expr(ctx, first(steps(indices[k]))))
            I = _jax_eltype(places.T)
            I isa Type && I <: Integer && I !== Bool || _jax_error("an index of type `", I, "`", _jax_where(ctx))
            entries
        end
        lhs = Expr(:ref, name, (i == k ? at : index for (i, index) in enumerate(indices))...)
        indexed = _jax_index(ctx, target, lhs.args[2:end]; target = true)
        position = _jax_store_position(ctx, target, lhs, indexed)
        terms = _jax_expr(ctx, first(steps(value)))
        adds || return _jax_replace_entries!(ctx, name, target, lhs, k, indexed, position, value, terms, var, saved, nonempty)
        E, V = eltype(target.T), _jax_eltype(terms.T)
        E <: Union{Float32,Float64} && V isa Type && isconcretetype(V) && V <: _JaxBranchReal && promote_type(E, V) === E &&
            isempty(terms.extent) && (_jax_is_scalar(terms.T) || _jax_rank(terms.T) == 1) ||
            _jax_error("adding a `", terms.T, "` to entries of a `", target.T, "`", _jax_where(ctx))
        result = _jax_fresh(ctx, name)
        # Entries in a row, or in a row or column of a matrix, occur once each.
        _jax_emit!(ctx, result * " = " * (ndims(target.T) == 1 && !occursin(':', position) ?
            _jax_helper!(ctx, "_rk_add_entries", _JAX_ADD_ENTRIES) * "(" * target.code * ", " * position[2:end-1] * ", " * terms.code * ")" :
            _py_atom(target.code) * ".at" * position * ".add(" * terms.code * ")"))
        empty!(ctx.locals); merge!(ctx.locals, saved)
        ctx.locals[name] = _PyVal(result, target.T, false, "", "", 0, _jax_kept_array(target))
        return _PyVal("None", Nothing, true)
    catch e
        # What the whole range does not translate stays a loop.
        e isa JAXEmissionError || rethrow()
        empty!(ctx.locals); merge!(ctx.locals, saved)
        resize!(ctx.scope.lines, emitted)
        _jax_restore_effects!(mark)
        return nothing
    end
end
# The same for steps that replace: `terms` has a value for each step, or a row or column of `A`.
function _jax_replace_entries!(ctx, name::Symbol, target, lhs, k::Int, indexed, position, value, terms, var, saved, nonempty)
    E, V, slices = eltype(target.T), _jax_eltype(terms.T), _any_of(_jax_written_colon, lhs.args)
    isconcretetype(E) && V isa Type && isconcretetype(V) && V <: _JaxBranchReal &&
        (V === E || E <: AbstractFloat && promote_type(E, V) === E) && isempty(terms.extent) &&
        (slices ? _jax_rank(indexed.T) == _jax_rank(terms.T) == 2 : _jax_rank(terms.T) == Int(_kernel_mentions(value, var))) ||
        _jax_error("storing a `", terms.T, "` in entries of a `", target.T, "`", _jax_where(ctx))
    replacement = _jax_stored(ctx, E, terms)
    if slices
        # The steps of `A[index[k], :] = X[:, k]` are rows of `A` and columns of `X`.
        _kernel_mentions(value.args[k+1], var) ||
            (replacement = _PyVal(_py_atom(replacement.code) * ".T", replacement.T))
        position, replacement = _jax_assigned(ctx, target, position, lhs, indexed, replacement)
    end
    at = ndims(target.T) == 1 ? "(" * position[2:end-1] * ",)" : "jnp.s_" * position
    update = _jax_helper!(ctx, "_rk_replace_entries", _JAX_REPLACE_ENTRIES) * "(" *
        join((target.code, at, string(k - 1), replacement.code), ", ") * ")"
    update = _jax_empty_axis_write(ctx, target, indexed, update)
    result = _jax_fresh(ctx, name)
    _jax_emit_unless_empty!(ctx, result, occursin(" if ", update) ? "(" * update * ")" : update, target.code, nonempty)
    empty!(ctx.locals); merge!(ctx.locals, saved)
    ctx.locals[name] = _PyVal(result, target.T, false, "", "", 0, _jax_kept_array(target))
    _PyVal("None", Nothing, true)
end
# The array, the indices and the value of a step that only writes one entry, or one row or column,
# with the step's own locals written out, and whether it adds the value to the entry. `nothing` for
# any other step. One index has to move with the step.
function _jax_stored_entry(ctx, var, body)
    own = Dict{Symbol,Any}()
    written_out(ex) = ex isa Symbol ? get(own, ex, ex) : ex isa Expr && !(ex.head in (:quote, :inert)) ?
        Expr(ex.head, Any[written_out(a) for a in ex.args]...) : ex
    statements = Any[_jax_unwrapped(st) for st in _jax_map_statements(body)]
    isempty(statements) && return nothing
    # `n` and what the step's own local is, also where both arms of an `if` set it.
    function set_once(st)
        _jax_map_assignment(st) && st.args[1] isa Symbol && return st.args[1], st.args[2]
        Meta.isexpr(st, :if, 3) || return nothing, nothing
        arms = [_jax_map_statements(arm) for arm in st.args[2:3]]
        _all_of(arm -> length(arm) == 1, arms) || return nothing, nothing
        (n, a), (m, b) = set_once(only(arms[1])), set_once(only(arms[2]))
        n === m ? (n, Expr(:if, st.args[1], a, b)) : (nothing, nothing)
    end
    for st in statements[1:end-1]
        n, value = set_once(st)
        n === nothing || n === var || _symbol_haskey(ctx.locals, n) || _symbol_haskey(own, n) ? (return nothing) : (own[n] = written_out(value))
    end
    store = last(statements)
    store isa Expr && length(store.args) == 2 && Meta.isexpr(store.args[1], :ref) && store.args[1].args[1] isa Symbol || return nothing
    entry, value = written_out(store.args[1]), written_out(store.args[2])
    adds = store.head === :+=
    if store.head === :(=) && Meta.isexpr(value, :call, 3) && value.args[2] == entry && _jax_call_callee(ctx, value.args[1]) === (+)
        value, adds = value.args[3], true
    end
    adds || store.head === :(=) || return nothing
    name, indices = entry.args[1], entry.args[2:end]
    target = _symbol_get(ctx.locals, name, nothing)
    _jax_plain_copy_array(ctx, target) && ndims(target.T) == length(indices) || return nothing
    count(i -> _kernel_mentions(i, var), indices) == 1 || return nothing
    read = Any[indices; value]
    if !adds
        # A loop that replaces `A[k]` itself has no index to go through.
        _any_of(i -> i === var, indices) && return nothing
        if _any_of(_jax_written_colon, indices)
            # A row or a column of a matrix `A` takes one of another matrix.
            length(indices) == 2 && Meta.isexpr(value, :ref, 3) && value.args[1] isa Symbol && count(_jax_written_colon, value.args) == 1 &&
                count(i -> _kernel_mentions(i, var), value.args[2:3]) == 1 &&
                _jax_plain_copy_array(ctx, _symbol_get(ctx.locals, value.args[1], nothing)) || return nothing
            _jax_steps_alone(ctx, value.args[1], var, name) || return nothing
            read = filter!(!_jax_written_colon, Any[indices; value.args[2:3]])
        end
    end
    _all_of(ex -> _jax_steps_alone(ctx, ex, var, name) && _jax_step_number(ctx, ex, var), read) ?
        (name, indices, value, adds) : nothing
end
# Whether such an `ex` is one number in each step. With a vector `J`, `A[J, i[k]] = X[J, k]` stores
# several entries in one step, and `x[k] * J` is no number.
function _jax_step_number(ctx, ex, var)
    number(a) = _jax_step_number(ctx, a, var)
    (ex === var || ex isa Number) && return true
    ex isa Symbol && return _jax_is_scalar(ctx.locals[ex].T)
    if ex.head === :ref
        T = ctx.locals[ex.args[1]::Symbol].T
        return T isa Type && T <: AbstractArray && eltype(T) <: Number && _all_of(number, ex.args[2:end])
    elseif ex.head === :if
        # `c isa Number ? c : c[k]`: one of the two, for all steps.
        truth = _jax_expr(ctx, ex.args[1])
        return _jax_known_truth(truth) && number(ex.args[truth.code == "True" ? 2 : 3])
    end
    _all_of(number, ex.args[2:end])
end
# Whether `ex` reads locals other than `array`, entries that move with the step, and sums, differences
# and products of them: all that a step can fail with is an index out of bounds.
function _jax_steps_alone(ctx, ex, var, array)
    ex isa Union{Int,Float64,Float32} && return true
    alone(a) = _jax_steps_alone(ctx, a, var, array)
    if ex isa Symbol
        frame = _jax_frame()
        return ex === var || ex !== array && _symbol_haskey(ctx.locals, ex) &&
            !(frame !== nothing && haskey(frame.matrix_reshape_sources, ex))
    elseif Meta.isexpr(ex, :ref)
        return count(i -> _kernel_mentions(i, var), ex.args[2:end]) == 1 && ex.args[1] isa Symbol && _all_of(alone, ex.args)
    elseif Meta.isexpr(ex, :if, 3)
        condition = ex.args[1]
        return Meta.isexpr(condition, :call, 3) && _jax_call_callee(ctx, condition.args[1]) === isa &&
            !_kernel_mentions(condition, var) && !_kernel_mentions(condition, array) && _all_of(alone, ex.args[2:3])
    end
    Meta.isexpr(ex, :call) && _jax_adds_or_multiplies(_jax_call_callee(ctx, ex.args[1])) && _all_of(alone, ex.args[2:end])
end
_jax_adds_or_multiplies(f) = f === (+) || f === (-) || f === (*)
# `ex` for all steps together, with `range` for `var`, and as an index `whole`.
function _jax_all_steps(ex, var, range::Symbol, whole)
    ex === var && return range, whole
    _kernel_mentions(ex, var) || return ex, ex
    values = Any[_jax_all_steps(a, var, range, whole) for a in ex.args]
    # Not `first.(values)`: a broadcast whose element type inference does not know calls `similar`,
    # which other packages extend.
    all = ex.head === :ref ? Expr(:ref, ex.args[1], _vector(last, Any, values[2:end])...) :
        ex.head === :call ? Expr(:., ex.args[1], Expr(:tuple, _vector(first, Any, values[2:end])...)) :
        Expr(ex.head, _vector(first, Any, values)...)
    all, all
end

const _PY_CHECK_CALL = r"\b_rk_(?:check|reject)\("
const _PY_CHECK_STATEMENT = r"^( *)(?:if (.*): )?(_rk_check|_rk_reject)\((.*), (\"(?:[^\"\\]|\\.)*\")\)$"
# An access in a form for an empty axis (`_jax_empty_axis_select`,
# `_jax_note_read!`): the sizes it reads. One with its own check, and that
# check's message.
const _PY_SHAPE_TEST = r" if ((?:(?:len\([\w.\[\]]+\)|[\w.]+(?:\[\d+\])?) != 0(?: and )?)+) else "
const _PY_EMPTY_ACCESS = Regex(_PY_SHAPE_TEST.pattern * raw"_rk_empty_access\(")
# A reduction in its form for an array without entries (`_jax_empty_reduction!`).
const _PY_EMPTY_REDUCTION = Regex(_PY_SHAPE_TEST.pattern * raw"_rk_empty_reduction\(")
# Either of them, with the call that reports it.
const _PY_EMPTY_FORM = Regex(_PY_SHAPE_TEST.pattern * raw"(_rk_empty_(?:access|reduction)\()")
const _PY_EMPTY_MESSAGE = r"\"BoundsError: attempt to access an empty axis of (?:[^\"\\]|\\.)*\""
const _JAX_HOLDS = "<holds>"

# How a mapped step's runtime checks keep the loop's order: the checks that
# the step returns, each with its name there and the call that runs it on its
# result (`_JAX_HOLDS`), and the condition on the arrays' shapes under which
# the steps run in order (empty for none). Under `jax.vmap` each check covers
# all steps, so checks that fail alike can stay where they are. `nothing`
# where different checks of values are inside a nested function or a helper.
function _jax_step_checks!(ctx, step::_JaxScope, nested::Bool, hi::AbstractString)
    none = Tuple{String,String}[]
    values, shapes = _jax_failures(ctx, step.lines, hi)
    messages = union(values, last.(shapes))
    ordered = length(messages) > 1 ? join(unique("(" * first(c) * ")" for c in shapes), " or ") : ""
    needed = length(values) > 1
    needed || nested && !isempty(values) || return none, ordered
    at = findall(line -> occursin(_PY_CHECK_CALL, line), step.lines)
    statements = [match(_PY_CHECK_STATEMENT, step.lines[i]) for i in at]
    own = !isempty(at) && all(m -> m !== nothing && length(m[1]) == 4 * step.indent, statements) &&
        all(isempty, _jax_failures(ctx, step.lines[setdiff(eachindex(step.lines), at)], hi)) &&
        all(m -> isempty(_jax_empty_accesses(ctx, m[4], hi)), statements)
    own || return needed ? nothing : (none, ordered)
    checks = _vector(Tuple{String,String}, _zip(at, statements)) do (i, m)
        name = _jax_fresh(ctx, :holds)
        step.lines[i] = m[1] * name * " = jnp.all(" * m[4] * ")" *
                        (m[2] === nothing ? "" : " if " * m[2] * " else None")
        name, m[3] * "(" * _JAX_HOLDS * ", " * m[5] * ")"
    end
    checks, ""
end

# The failures that the lines of a mapped step, and the module's helpers they
# name, can report: each check's function and message, or its whole line where
# the message is not a literal. First those that values decide, then those
# that shapes decide while JAX traces, each after its condition, which reads
# only names from outside the step.
function _jax_failures(ctx, lines, hi::AbstractString)
    values = Set{Tuple{String,String}}()
    shapes = Tuple{String,Tuple{String,String}}[]
    outside(code) = _jax_reads_outside(lines, code)
    failure(m) = (String(m[3]), String(m[5]))
    for line in lines
        for (condition, message) in _jax_empty_accesses(ctx, line, hi)
            condition !== nothing && outside(condition) ? push!(shapes, (condition, ("_rk_check", message))) :
                push!(values, ("_rk_check", message))
        end
        # A reduction of an array of the step's own is not known here to be empty.
        for (condition, message) in _jax_empty_reductions(ctx, line, hi)
            outside(condition) && push!(shapes, (condition, ("_rk_check", message)))
        end
        occursin(_PY_CHECK_CALL, line) || continue
        m = match(_PY_CHECK_STATEMENT, line)
        if m === nothing || occursin(_PY_CHECK_CALL, m[4]) || m[2] !== nothing && occursin(_PY_CHECK_CALL, m[2])
            push!(values, ("", String(line)))
        elseif m[2] !== nothing && outside(m[2])
            push!(shapes, (String(m[2]), failure(m)))
        else
            push!(values, failure(m))
        end
    end
    for text in _jax_reached_helpers(ctx.mod, lines), line in eachsplit(text, '\n')
        occursin(r"_rk_empty_access\(", line) && push!(values, ("", String(line)))
        occursin(_PY_CHECK_CALL, line) || continue
        m = match(_PY_CHECK_STATEMENT, line)
        push!(values, m === nothing || occursin(_PY_CHECK_CALL, m[4]) ? ("", String(line)) : failure(m))
    end
    values, shapes
end
# The module's helpers that `lines` name, and those that they name, without
# the functions of the checks themselves.
function _jax_reached_helpers(mod, lines)
    defining = Dict{SubString{String},Vector{Int}}()
    for (i, text) in enumerate(mod.helpers), m in eachmatch(_PY_DEFINITION, text)
        push!(get!(Vector{Int}, defining, m[1]), i)
    end
    seen, pending = Int[], String[join(lines, "\n")]
    while !isempty(pending)
        for m in eachmatch(_PY_NAME, pop!(pending))
            m.match in ("_rk_check", "_rk_reject", "_rk_empty_access", "_rk_empty_reduction") && continue
            for i in get(defining, m.match, ())
                i in seen || (push!(seen, i); push!(pending, mod.helpers[i]))
            end
        end
    end
    mod.helpers[seen]
end
# `ordered`, the condition under which a mapped step's checks need the loop's
# order, or a CPU where the step has a loop of its own (`_JAX_STEPS`): one
# whose number of steps is data, or a mapped one.
const _PY_STEP_LOOP = r"\bwhile_loop\(|\b_rk_prefix_fori\(|\bdiffrax\.|\b_rk_(?:mapped|checked)_rows\("
function _jax_ordered_steps(ctx, lines, ordered::AbstractString)
    any(text -> occursin(_PY_STEP_LOOP, text), Iterators.flatten((lines, _jax_reached_helpers(ctx.mod, lines)))) ||
        return ordered
    cpu = "jax.default_backend() == \"cpu\""
    isempty(ordered) ? cpu : ordered * " or " * cpu
end
# Whether a line binds `name`: an assignment, or a function's parameter.
_jax_binds(lines, name) = any(lines) do line
    occursin(Regex("^\\s*\\(?(?:\\w+, )*" * name * "(?:, \\w+)*,?\\)? = "), line) ||
        occursin(Regex("(?:\\bdef \\w+\\(|\\blambda )[^:]*\\b" * name * "\\b"), line)
end
# Whether `code` reads only names that `lines` do not bind.
_jax_reads_outside(lines, code) =
    !any(m -> _jax_binds(lines, m.match), eachmatch(r"(?<![\w.])[A-Za-z_]\w*", code))

# The accesses in `line` that fail where an axis is empty: the condition for
# that (`nothing` where it is written otherwise) and the message. None for an
# axis as long as the loop that ends at `hi`, which has an entry in each step.
function _jax_empty_accesses(ctx, line, hi::AbstractString)
    found = Tuple{Union{Nothing,String},String}[]
    calls = count("_rk_empty_access(", line)
    calls == 0 && return found
    accesses = collect(eachmatch(_PY_EMPTY_ACCESS, line))
    messages = [String(m.match) for m in eachmatch(_PY_EMPTY_MESSAGE, line)]
    length(accesses) == length(messages) == calls ||
        return push!(found, (nothing, String(line)))
    for (m, message) in _zip(accesses, messages)
        sizes = [chopsuffix(part, " != 0") for part in split(m[1], " and ")]
        filter!(n -> !_jax_covers(ctx, hi, [n]), sizes)
        isempty(sizes) || push!(found, (join((n * " == 0" for n in sizes), " or "), message))
    end
    found
end
# The same for its reductions of an array without entries.
function _jax_empty_reductions(ctx, line, hi::AbstractString)
    found = Tuple{String,String}[]
    for m in eachmatch(_PY_EMPTY_REDUCTION, line)
        n = chopsuffix(m[1], " != 0")
        arguments, _ = _py_call_arguments(line, m.offset + ncodeunits(m.match), 3)
        _jax_covers(ctx, hi, [n]) || push!(found, (n * " == 0", String(arguments[3])))
    end
    found
end
