# Collections that data-only preparation builds before a model reads them
# (snag `cpp-translation-c96e811e`): `zip`, loops and comprehensions that
# destructure tuples, vectors of tuples and their order (`sort`, `sort!`,
# `sortperm`, `unique`, `searchsortedlast`, `by`), and `Dict` and `Set`
# (`cpp_tables.jl`).

# `zip(a, b, …)` of vectors or unit ranges, known while translating. As a
# value it is the vector of its tuples, which `collect` gives and a loop or a
# comprehension runs over; Julia's `Zip` reads the same entries lazily. Each
# part is held in a local where the call evaluates it (`_cpp_argument!`), so
# reading it again evaluates nothing twice.
struct _CppZip
    parts::Vector{_CppValue}
end
_cpp_zip_part(T) = T in _CPP_SCALAR_TYPES || T === String ||
    T <: Tuple && T isa DataType && !isempty(fieldtypes(T)) && all(_cpp_zip_part, fieldtypes(T))
function _cpp_zip(ctx, args)
    isempty(args) && _cpp_error(ctx, "`zip()` of nothing is not translated")
    parts = _CppValue[]
    for a in args
        v = _cpp_value(ctx, a)
        (_cpp_is_vector(v) || v.T <: AbstractUnitRange) && _cpp_zip_part(eltype(v.T)) ||
            _cpp_error(ctx, "`zip` of a ", v.T, " is not translated yet; of vectors of numbers or tuples ",
                       "and of unit ranges it is")
        push!(parts, _cpp_held_part(ctx, v))
    end
    _CppZip(parts)
end
_cpp_value(ctx, z::_CppZip) = _cpp_zip_vector(ctx, z)
function _cpp_zip_vector(ctx, z::_CppZip)
    E = Tuple{(eltype(p.T) for p in z.parts)...}
    type = _cpp_array_element(ctx, E)
    child = _cpp_subcontext(ctx)
    n, out, i = _cpp_name!(ctx, :zip_length), _cpp_name!(ctx, :zipped), _cpp_name!(ctx, :zip_position)
    lengths = join(("rk_cpp::length($(p.code))" for p in z.parts), ", ")
    _cpp_line!(child, "const int64_t $n = rk_cpp::min<int64_t>({$lengths});")
    _cpp_line!(child, "auto $out = rk_cpp::filled<$type>($n, $type{});")
    _cpp_line!(child, "for (int64_t $i = 1; $i <= $n; ++$i) {")
    entries = join(("rk_cpp::at($(p.code), $i)" for p in z.parts), ", ")
    _cpp_store!(child, out, i, "$type($entries)")
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    code = _cpp_wrap(ctx, child.lines, Vector{E})
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Vector{E}, true)
end
# `enumerate(x)` read as a value, outside a loop's own header
# (`_cpp_enumeration`): the zip of its positions and entries.
function _cpp_enumerate_value(ctx, x)
    x = _cpp_value(ctx, x)
    _cpp_is_vector(x) || x.T <: AbstractUnitRange || _cpp_error(ctx, "`enumerate` of a ", x.T,
        " is not translated yet; of a vector or a unit range it is")
    x = _cpp_held_part(ctx, x)
    _CppZip([_CppValue("rk_cpp::range{1, rk_cpp::length($(x.code))}", UnitRange{Int64}), x])
end
_cpp_held_part(ctx, v) = _cpp_is_local_name(ctx, v.code) || v.literal !== nothing ? v : _cpp_argument!(ctx, v, false)

# A loop variable or comprehension variable that destructures each entry,
# `for (a, b) in pairs`, as Julia's `local (a, b) = entry` in the body: the
# entry gets a name of its own, then each target its field.
_cpp_destructures(target) = Meta.isexpr(target, :tuple) && !isempty(target.args) &&
    all(x -> x isa Symbol || _cpp_destructures(x), target.args)
function _cpp_destructured_body(target, body)
    slot = gensym(:entry)
    bindings = Any[]
    for (k, name) in enumerate(target.args)
        if name isa Symbol
            push!(bindings, Expr(:local, Expr(:(=), name, Expr(:call, getindex, slot, k))))
        else
            inner, nested = _cpp_destructured_body(name, nothing)
            push!(bindings, Expr(:local, Expr(:(=), inner, Expr(:call, getindex, slot, k))))
            append!(bindings, nested.args[1:end-1])
        end
    end
    slot, Expr(:block, bindings..., body)
end
function _cpp_destructured_loop(ex)
    iterator = ex.args[1]
    Meta.isexpr(iterator, :(=), 2) && _cpp_destructures(iterator.args[1]) || return nothing
    slot, body = _cpp_destructured_body(iterator.args[1], ex.args[2])
    Expr(:for, Expr(:(=), slot, iterator.args[2]), body)
end
# A comprehension's destructured iterator: its element expression reads the
# fields in a `let` of their own.
function _cpp_destructured_generator(generator)
    any(x -> Meta.isexpr(x, :(=), 2) && _cpp_destructures(x.args[1]), generator.args[2:end]) || return generator
    body = generator.args[1]
    iterators = Any[]
    for iterator in generator.args[2:end]
        if Meta.isexpr(iterator, :(=), 2) && _cpp_destructures(iterator.args[1])
            slot, bound = _cpp_destructured_body(iterator.args[1], nothing)
            body = Expr(:let, Expr(:block, (b.args[1] for b in bound.args[1:end-1])...), body)
            push!(iterators, Expr(:(=), slot, iterator.args[2]))
        else
            push!(iterators, iterator)
        end
    end
    Expr(:generator, body, iterators...)
end

# Julia's `isless` of tuples compares field by field; the fields here are
# numbers, strings or tuples of them.
_cpp_order_element(T) = T in _CPP_SCALAR_TYPES || T === String ||
    T <: Tuple && T isa DataType && !isempty(fieldtypes(T)) && all(_cpp_order_element, fieldtypes(T))
function _cpp_tuple_order_less(ctx, A, B)
    fieldcount(A) == fieldcount(B) || _cpp_error(ctx, "ordering tuples of ", fieldcount(A), " and ",
        fieldcount(B), " fields is not translated yet; tuples of one length are")
    tests = String[]
    for i in 1:fieldcount(A)
        a, b = "std::get<$(i-1)>(a)", "std::get<$(i-1)>(b)"
        forward = _cpp_order_less(ctx, fieldtype(A, i), fieldtype(B, i))
        backward = _cpp_order_less(ctx, fieldtype(B, i), fieldtype(A, i))
        push!(tests, "if (($forward)($a, $b)) return true; if (($backward)($b, $a)) return false;")
    end
    "[](const $(_cpp_backend_type(ctx, A))& a, const $(_cpp_backend_type(ctx, B))& b) { " *
        join(tests, " ") * " return false; }"
end

# `sort(x; by)`, `sort!(x)`, `sort!(x; by)` and `sortperm(x; by)`: a stable
# order of the entries, or of their keys `by` gives (Julia's default sort is
# stable), each key computed once.
function _cpp_order_keys(ctx, x, by)
    by === identity && return x
    slot = gensym(:entry)
    keys = _cpp_value(ctx, _cpp_expr(ctx, Expr(:comprehension, Expr(:generator, Expr(:call, by, slot), Expr(:(=), slot, x)))))
    _cpp_orderable(keys) || _cpp_error(ctx, "the sort key `", eltype(keys.T), "` of `by` is not translated ",
        "yet; numbers, strings and tuples of them are")
    keys
end
function _cpp_order_call(ctx, f, args, kw)
    length(args) == 1 || return nothing
    by = identity
    for (key, value) in kw
        key === :by || _cpp_error(ctx, "`", f, "` with the keyword `", key, "` is not translated yet; `by` is")
        value isa Function || _cpp_error(ctx, "`by` must be a function known while translating")
        by = value
    end
    x = _cpp_value(ctx, only(args))
    _cpp_is_vector(x) && !(x.T <: AbstractRange) || _cpp_error(ctx, "`", f, "` of a ", x.T,
        " is not translated yet; of a vector it is")
    by === identity && !_cpp_orderable(x) && _cpp_error(ctx, "`", f, "` of a ", x.T, " is not translated yet; ",
        "of vectors of numbers, strings and tuples of them it is")
    keys = _cpp_order_keys(ctx, x, by)
    K = eltype(keys.T)
    _cpp_order_runtime!(ctx)
    child = _cpp_subcontext(ctx)
    input, order_keys, indices, n = (_cpp_name!(ctx, s) for s in (:order_input, :order_keys, :order_indices, :order_length))
    less = _cpp_order_less(ctx, K, K)
    _cpp_line!(child, "const auto& $order_keys = $(keys.code);")
    _cpp_line!(child, "auto $indices = rk_cpp::filled<int64_t>(rk_cpp::length($order_keys), 0);")
    _cpp_line!(child, "const int64_t $n = rk_cpp::order_indices<false>($order_keys, $indices, $less);")
    if f === sortperm
        i = _cpp_name!(ctx, :order_position)
        _cpp_line!(child, "for (int64_t $i = 0; $i < $n; ++$i) $indices.begin()[$i] += 1;")
        _cpp_line!(child, "return $indices;")
        code = _cpp_wrap(ctx, child.lines, Vector{Int64})
        push!(ctx.ownership.fresh, code)
        return _CppValue(code, Vector{Int64}, true)
    end
    type = _cpp_array_element(ctx, eltype(x.T))
    # A vector no name holds (`sort!(unique(v))`) is sorted as a new one.
    if f === sort! && !(x.code in ctx.ownership.fresh || x.code in ctx.ownership.temporaries)
        # Julia sorts the vector itself, which every name of it sees.
        x.owned === true && _cpp_is_local_name(ctx, x.code) ||
            _cpp_error(ctx, "`sort!` writes its vector, which is not permitted for a borrowed input; sort a copy ",
                       "(`sort(x)`)")
        _cpp_line!(child, "const auto $input = rk_cpp::copy($(x.code));")
        _cpp_line!(child, "rk_cpp::gather_ordered($input, $indices, $(x.code), $n);")
        _cpp_line!(ctx, _cpp_wrap(ctx, child.lines, Nothing) * ";")
        return x
    end
    out = _cpp_name!(ctx, :order_output)
    _cpp_line!(child, "const auto& $input = $(x.code);")
    _cpp_line!(child, "auto $out = rk_cpp::filled<$type>($n, $type{});")
    _cpp_line!(child, "rk_cpp::gather_ordered($input, $indices, $out, $n);")
    _cpp_line!(child, "return $out;")
    code = _cpp_wrap(ctx, child.lines, Vector{eltype(x.T)})
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Vector{eltype(x.T)}, true)
end

# `searchsortedlast(x, key)`: the last one-based position whose entry is not
# after `key` in Julia's `isless`, or 0.
function _cpp_search_last(ctx, x, key)
    T = eltype(x.T)
    _cpp_order_runtime!(ctx)
    reverse = _cpp_order_less(ctx, key.T, T)
    _CppValue("rk_cpp::search_last($(x.code), $(key.code), $reverse)", Int64)
end

# `Base.Fix2(f, x)`, as `>(0)` gives it: a function value capturing `x`
# (`_CppClosure`), which a call or a predicate argument (`all(>(0), v)`)
# lowers as it lowers `y -> f(y, x)`.
function _cpp_fixed_second(ctx, f, x)
    y, fixed = gensym(:operand), gensym(:fixed)
    source = Expr(:call, Expr(:., :Base, QuoteNode(:Fix2)), nameof(f), :_)
    _CppClosure(source, [y], Any[nothing], Expr(:call, f, y, fixed),
                ctx.source_module, ctx.captures, [fixed], Any[_cpp_captured!(ctx, x)])
end

# A local named function, `f(x, y) = body` or `function f(x, y) … end`: its
# name, parameters and body, or `nothing` for any other expression. Only
# positional parameters, each a name with or without a declared type.
function _cpp_named_function(ex)
    ex isa Expr && length(ex.args) == 2 || return nothing
    (ex.head === :(=) || ex.head === :function) && Meta.isexpr(ex.args[1], :call) || return nothing
    call = ex.args[1]
    call.args[1] isa Symbol || return nothing
    params = call.args[2:end]
    all(p -> p isa Symbol || Meta.isexpr(p, :(::), 2) && p.args[1] isa Symbol, params) || return nothing
    call.args[1], params, ex.args[2]
end
_cpp_param_name(p) = p isa Symbol ? p : p.args[1]

# A local named function is a closure of the names it reads (`_CppClosure`).
function _cpp_define_function!(ctx, ex)
    named = _cpp_named_function(ex)
    named === nothing && _cpp_error(ctx, "the local function `", _jax_strip_lnns(ex.args[1]), "` is not translated ",
        "yet; one of positional parameters, each a name with or without a declared type, is")
    name, params, body = named
    _cpp_bind_closure!(ctx, name, _cpp_closure(ctx, Expr(:(->), Expr(:tuple, params...), body)))
    nothing
end

# A local named function that changes a vector or table of the scope around it
# (`push!(out, x)`, `d[k] = v`) changes the caller's own: Julia's closure
# shares the variable. Each of its calls becomes, before any other analysis,
# its body in a `let` of its parameters, so the body runs where the caller's
# vectors grow (`cpp_growth.jl`) and every analysis sees what it reads and
# lengthens there. The arguments are evaluated first, in order.
struct _CppInlined
    params::Vector{Any}
    body::Any
    # The names the body reads or writes that it does not bind itself.
    free::Set{Symbol}
    # The binders around the definition, which a call keeps.
    depth::Int
end
_cpp_source_body(body) = _cpp_inline_local_functions(_cpp_split_properties(_kernel_native_broadcasts(body)))
function _cpp_inline_local_functions(body)
    _cpp_defines_function(body) || return body
    outer = union!(Set{Symbol}(_cpp_assigned_names!(Symbol[], body)), _cpp_declared_locals!(Symbol[], body))
    _cpp_inline_walk(body, Dict{Symbol,_CppInlined}(), Symbol[], true, outer)
end
_cpp_defines_function(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_cpp_named_function(ex) !== nothing || any(_cpp_defines_function, ex.args))

# The locals a scope of its own (`for`, `while`, `let`, a generator or a
# function) makes, where its enclosing scopes have the locals `outer`: what
# it binds, what it declares `local`, and what it assigns that is not already
# a local around it, as Julia's scope rules have it.
function _cpp_scope_locals(ex, outer)
    explicit, body = Symbol[], nothing
    if ex.head === :for
        specs = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        foreach(b -> Meta.isexpr(b, :(=), 2) && append!(explicit, _cpp_local_names(b.args[1])), specs)
        body = ex.args[2]
    elseif ex.head === :while
        body = ex.args[2]
    elseif ex.head === :let
        bindings = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        foreach(b -> append!(explicit, _cpp_local_names(b)), bindings)
        body = ex.args[2]
    elseif ex.head === :generator
        foreach(x -> Meta.isexpr(x, :(=), 2) && append!(explicit, _cpp_local_names(x.args[1])), ex.args[2:end])
        body = ex.args[1]
    elseif (named = _cpp_named_function(ex)) !== nothing
        append!(explicit, _cpp_param_name.(named[2]))
        body = named[3]
    elseif (literal = _cpp_function_literal(ex)) !== nothing
        append!(explicit, _jax_binder_names!(Set{Symbol}(), literal[1]))
        body = literal[2]
    end
    names = Set{Symbol}(explicit)
    body === nothing && return names
    union!(names, _cpp_declared_locals!(Symbol[], body))
    union!(names, setdiff(_cpp_assigned_names!(Symbol[], body), outer))
end
# The names a body declares `local` in its own scope.
function _cpp_declared_locals!(names, ex)
    ex isa Expr && !(ex.head in _CPP_SCOPE_HEADS) || return names
    ex.head === :local && foreach(d -> append!(names, _cpp_local_names(d)), ex.args)
    foreach(x -> _cpp_declared_locals!(names, x), ex.args)
    names
end
# The names `ex` assigns or binds anywhere, nested scopes included.
function _cpp_bound_names!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return names
    union!(names, ex.head in (:for, :while, :let, :generator, :(->), :function) ||
        _cpp_named_function(ex) !== nothing ? _cpp_scope_locals(ex, Set{Symbol}()) : ())
    ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && union!(names, _cpp_local_names(ex.args[1]))
    foreach(x -> _cpp_bound_names!(names, x), ex.args)
    names
end
# Whether `ex` leaves its function by `return`, outside a nested function.
_cpp_returns(ex) = ex isa Expr && !(ex.head in (:quote, :inert, :(->), :function)) &&
    (ex.head === :return || _cpp_named_function(ex) === nothing && any(_cpp_returns, ex.args))
# Whether `name` appears in `ex` other than as the function of a call.
_cpp_names_value(ex, name) = ex === name || ex isa Expr && !(ex.head in (:quote, :inert)) &&
    any(enumerate(ex.args)) do (i, x)
        ex.head === :call && i == 1 && x === name ? false : _cpp_names_value(x, name)
    end

# The definition `ex` as an inlined function, where it changes a name it does
# not bind and the rest of its block only calls it; `nothing` otherwise. One
# that assigns a local of the scopes around it (`outer`) is a closure, which
# refuses that (`_cpp_closure`).
function _cpp_inlined(ex, rest, depth, outer)
    named = _cpp_named_function(ex)
    named === nothing && return nothing
    name, params, body = named
    names = Set{Symbol}(_cpp_param_name.(params))
    bound = _cpp_bound_names!(Set{Symbol}(), body)
    isempty(intersect(setdiff(bound, names), outer)) || return nothing
    union!(bound, names)
    free = setdiff!(Set{Symbol}(_jax_symbols_read!(Symbol[], body, copy(names))), bound)
    changed = any(n -> n in free && (n in _cpp_pushed_names!(Set{Symbol}(), body) || _cpp_changes_table(body, n)),
                  free)
    changed || return nothing
    _cpp_mentions(body, (name,)) && return nothing
    _cpp_returns(body) && return nothing
    any(x -> _cpp_names_value(x, name), rest) && return nothing
    _CppInlined(params, body, free, depth)
end

# `binders` are the locals the scopes between the function's body and `ex`
# make, innermost last; `outer` all locals around `ex`.
function _cpp_inline_walk(ex, helpers, binders, statement, outer)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    if ex.head === :block
        helpers = copy(helpers)
        out = Any[]
        statements = ex.args
        for (i, x) in enumerate(statements)
            if x isa Expr && (inlined = _cpp_inlined(x, statements[i+1:end], length(binders), outer)) !== nothing
                # The definition stays: a call outside this block is a
                # closure's, which refuses to lengthen what it captures.
                helpers[_cpp_named_function(x)[1]] = inlined
                push!(out, x)
                continue
            end
            last = findlast(y -> !(y isa LineNumberNode), statements) == i
            push!(out, _cpp_inline_walk(x, helpers, binders, statement || !last, outer))
        end
        return Expr(:block, out...)
    end
    if ex.head === :call && ex.args[1] isa Symbol && haskey(helpers, ex.args[1])
        return _cpp_inline_call(ex, helpers, binders, statement, outer)
    end
    # A statement `a && f(x)` is `if a; f(x); end`; an arm of a statement's
    # conditional is a statement too.
    if statement && ex.head in (:&&, :||) && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :call) &&
       ex.args[2].args[1] isa Symbol && haskey(helpers, ex.args[2].args[1])
        arms = ex.head === :&& ? Any[ex.args[2]] : Any[nothing, ex.args[2]]
        return _cpp_inline_walk(Expr(:if, ex.args[1], arms...), helpers, binders, statement, outer)
    end
    if ex.head in (:if, :elseif)
        return Expr(ex.head, _cpp_inline_walk(ex.args[1], helpers, binders, false, outer),
                    (_cpp_inline_walk(x, helpers, binders, statement, outer) for x in ex.args[2:end])...)
    end
    if ex.head in (:for, :while, :let, :generator, :(->), :function) || _cpp_named_function(ex) !== nothing
        # A scope of its own: a local it makes hides the outer name from a
        # call inside it.
        made = _cpp_scope_locals(ex, outer)
        inner, within = append!(copy(binders), made), union(outer, made)
        loop = ex.head in (:for, :while)
        return Expr(ex.head, (_cpp_inline_walk(x, helpers, inner, loop && i == 2, within)
                              for (i, x) in enumerate(ex.args))...)
    end
    Expr(ex.head, (_cpp_inline_walk(x, helpers, binders, false, outer) for x in ex.args)...)
end
function _cpp_inline_call(ex, helpers, binders, statement, outer)
    name = ex.args[1]
    f = helpers[name]
    args = ex.args[2:end]
    any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args) && return ex
    hidden = intersect(f.free, binders[f.depth+1:end])
    isempty(hidden) || throw(CppEmissionError(string("the local function `", name, "` reads `", first(hidden),
        "`, which a scope around its call binds anew; C++ emission runs the function's body at its call, so ",
        "give one of them another name")))
    length(args) == length(f.params) || throw(CppEmissionError(string("the local function `", name, "` of ",
        length(f.params), " arguments is called with ", length(args))))
    # Each argument, evaluated where the call is, then each parameter.
    held = [Symbol("#", _cpp_param_name(p), "_argument#", k) for (k, p) in enumerate(f.params)]
    bindings = Any[Expr(:(=), h, _cpp_inline_walk(a, helpers, binders, false, outer)) for (h, a) in zip(held, args)]
    for (p, h) in zip(f.params, held)
        push!(bindings, p isa Symbol ? Expr(:(=), p, h) : Expr(:(=), p.args[1], Expr(:(::), h, p.args[2])))
    end
    made = [held; _cpp_param_name.(f.params)]
    body = _cpp_inline_walk(f.body, helpers, append!(copy(binders), made), statement, union(outer, made))
    Expr(:let, Expr(:block, bindings...), statement ? Expr(:block, body, nothing) : body)
end

# A module's `const` integer or Boolean, as an enumeration's code
# (`const NORTH = 1`). Julia does not let it change, and it reads no data.
_cpp_constant_code(mod, name, v) = (v isa Integer && typeof(v) in _CPP_SCALAR_TYPES) && isconst(mod, name)

# `(; a, b) = x` is Julia's `a = x.a; b = x.b`, with `x` evaluated once and
# the assignment's value `x`.
_cpp_property_targets(lhs) = Meta.isexpr(lhs, :tuple, 1) && Meta.isexpr(lhs.args[1], :parameters) &&
    all(x -> x isa Symbol, lhs.args[1].args) ? Symbol[lhs.args[1].args...] : nothing
_cpp_destructures_properties(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :(=) && length(ex.args) == 2 && _cpp_property_targets(ex.args[1]) !== nothing ||
     any(_cpp_destructures_properties, ex.args))
function _cpp_property_assignments(ex)
    names = _cpp_property_targets(ex.args[1])
    slot = gensym(:destructured)
    Any[Expr(:(=), slot, _cpp_split_properties(ex.args[2]));
        [Expr(:(=), n, Expr(:., slot, QuoteNode(n))) for n in names]; slot]
end
function _cpp_split_properties(ex)
    _cpp_destructures_properties(ex) || return ex
    if ex.head === :block
        out = Any[]
        for (i, x) in enumerate(ex.args)
            if Meta.isexpr(x, :(=), 2) && _cpp_property_targets(x.args[1]) !== nothing
                statements = _cpp_property_assignments(x)
                # A statement's value is unused unless it ends the block.
                append!(out, i == length(ex.args) ? statements : statements[1:end-1])
            else
                push!(out, _cpp_split_properties(x))
            end
        end
        return Expr(:block, out...)
    end
    Meta.isexpr(ex, :(=), 2) && _cpp_property_targets(ex.args[1]) !== nothing &&
        return Expr(:block, _cpp_property_assignments(ex)...)
    Expr(ex.head, map(_cpp_split_properties, ex.args)...)
end
