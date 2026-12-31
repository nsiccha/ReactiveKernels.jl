# The executable half of a recipe (or argument default) is a Julia closure
# in the caller's scope. An implicit assignment there would reuse a surrounding
# variable, including its box shared by all calls. Give each new variable an
# explicit local declaration in the scope that would own it at module scope.
# A name that is only read still captures the caller's variable.
#
# Collect the whole scope tree first. Even a *later* assignment in an enclosing
# scope means an inner update must keep using that variable. Each scope records
# where to put its declarations in a private copy of the executable syntax.
struct _StatementLocals
    parent::Union{Nothing,_StatementLocals}
    bound::Set{Symbol}
    assigned::Set{Symbol}
    outer::Vector{Symbol}
    site::Expr
    index::Int
end

function _statement_scope!(scopes, parent, site, index)
    scope = _StatementLocals(parent, Set{Symbol}(), Set{Symbol}(), Symbol[], site, index)
    push!(scopes, scope)
    scope
end

function _statement_locals(f::Expr, mod)
    _runtime_expansion() === nothing || return f
    _statement_has_writes(f) || return f
    source = _has_macrocall(f) && mod isa Module ? macroexpand(mod, f) : f
    tree = copy(source)
    scopes = _StatementLocals[]
    _statement_function!(scopes, nothing, tree)
    changed = false
    for scope in scopes
        if scope.parent !== nothing
            union!(scope.bound, scope.parent.bound)
        end
        for name in scope.outer
            name in scope.bound || throw(ArgumentError(
                "`for outer $name` needs a variable `$name` in the same kernel statement"))
        end
        setdiff!(scope.assigned, scope.bound)
        filter!(name -> !all(==('_'), String(name)), scope.assigned)
        isempty(scope.assigned) && continue
        union!(scope.bound, scope.assigned)
        _statement_declare!(scope.site, scope.index, sort!(collect(scope.assigned)))
        changed = true
    end
    # Even a macro that introduces no assignments has already run. Returning
    # the original call would expand it a second time in the caller.
    changed ? tree : source
end

# Not `any`: of a function that calls itself this way, inference also considers
# `any(f, A; dims)`, which calls `similar` (construction_iteration.jl).
_statement_has_writes(x) = x isa Expr && (x.head in (:(=), :function, :for, :try, :macrocall, :...) ||
    x.head in _SCOPE_UPDATES || _any_of(_statement_has_writes, x.args))

# Keep the surface shape of nested generators. Julia recognizes a flattened
# generator by its term. Its first range is evaluated in the enclosing scope.
_statement_ranges(spec) = Meta.isexpr(spec, :filter) ? spec.args[2:end] : (spec,)
function _statement_declare!(site, i, names)
    body = site.args[i]
    if Meta.isexpr(body, (:flatten, :comprehension), 1)
        _statement_declare!(body, 1, names)
    elseif Meta.isexpr(body, :generator) && Meta.isexpr(first(_statement_ranges(body.args[2])), :(=), 2)
        _statement_declare!(first(_statement_ranges(body.args[2])), 2, names)
    else
        decl = Expr(:local, names...)
        site.args[i] = Meta.isexpr(body, :block) ? Expr(:block, decl, body.args...) : Expr(:block, decl, body)
    end
end

# In a destructuring parameter or iteration variable, Julia binds the
# individual names but assigns the rest of the tuple to an ordinary variable.
function _statement_pattern!(scope, x)
    if Meta.isexpr(x, :(::))
        length(x.args) == 2 && _statement_pattern!(scope, first(x.args))
    elseif Meta.isexpr(x, (:tuple, :parameters))
        for a in x.args
            if Meta.isexpr(a, :...)
                _kernel_assignment_names!(scope.assigned, a)
            else
                _statement_pattern!(scope, a)
            end
        end
    elseif Meta.isexpr(x, :outer)
        push!(scope.outer, only(x.args))
    else
        _kernel_assignment_names!(scope.bound, x)
    end
end

function _statement_function!(scopes, parent, ex)
    signature, body = ex.args
    scope = _statement_scope!(scopes, parent, ex, 2)
    while Meta.isexpr(signature, :where)
        for t in signature.args[2:end]
            name = Meta.isexpr(t, :comparison) ? t.args[3] : Meta.isexpr(t, (:<:, :>:)) ? t.args[1] : t
            name isa Symbol && push!(scope.bound, name)
            if Meta.isexpr(t, :comparison)
                _statement_type!(scopes, parent, t, 1)
                _statement_type!(scopes, parent, t, 5)
            elseif Meta.isexpr(t, (:<:, :>:), 2)
                _statement_type!(scopes, parent, t, 2)
            end
        end
        signature = first(signature.args)
    end
    if Meta.isexpr(signature, :(::), 2) && Meta.isexpr(first(signature.args), (:call, :tuple, :block))
        # Julia evaluates a return annotation inside the method.
        _statement_walk!(scopes, scope, signature.args[2])
        signature = signature.args[1]
    end
    args = Meta.isexpr(signature, :call) ? signature.args[2:end] :
           Meta.isexpr(signature, (:tuple, :block)) ? signature.args : (signature,)
    visible = copy(scope.bound)
    # Keyword parameters are stored first and evaluated last.
    params = Any[a for a in args if !Meta.isexpr(a, :parameters)]
    for a in args
        Meta.isexpr(a, :parameters) && append!(params, a.args)
    end
    for p in params
        if Meta.isexpr(p, (:kw, :(=)), 2)
            default = _statement_scope!(scopes, parent, p, 2)
            union!(default.bound, visible)
            _statement_walk!(scopes, default, p.args[2])
            p = p.args[1]
        end
        _statement_annotation!(scopes, parent, p)
        while Meta.isexpr(p, :...) || Meta.isexpr(p, :(::), 2)
            p = p.args[1]
        end
        _statement_pattern!(scope, p)
        # A tuple parameter is destructured only on entry into the body.
        p isa Symbol && push!(visible, p)
    end
    _statement_walk!(scopes, scope, body)
end

# A type in a declaration is evaluated outside the body it describes.
function _statement_type!(scopes, parent, site, i)
    _statement_has_writes(site.args[i]) || return
    _statement_walk!(scopes, _statement_scope!(scopes, parent, site, i), site.args[i])
end

function _statement_annotation!(scopes, parent, x)
    if Meta.isexpr(x, :(::))
        _statement_type!(scopes, parent, x, length(x.args))
    elseif Meta.isexpr(x, (:tuple, :..., :parameters))
        foreach(a -> _statement_annotation!(scopes, parent, a), x.args)
    end
end

# Both headers are a sequence of nested scopes. Each RHS is evaluated
# *before* introducing that binding, in the scope of the previous binding.
function _statement_header!(scopes, scope, ex)
    # Not `filter`: inference loses the type of the list, and `insert!` into it is then
    # compiled for an index of unknown type, whose conversion CEnum extends.
    bindings = Any[]
    _each(x -> x isa LineNumberNode || push!(bindings, x), _scope_let_bindings(ex))
    value(b) = Meta.isexpr(b, :(=), 2) && !_kernel_is_method_signature(b.args[1])
    # A bare binding has no RHS in which to declare a preceding rest.
    if Meta.isexpr(ex, :let) && length(bindings) > 1
        for i in reverse(2:length(bindings))
            if !value(bindings[i]) && _slurping_binding(bindings[i-1])
                insert!(bindings, i, Expr(:(=), :_, nothing))
                ex.args[1] = Expr(:block, bindings...)
            end
        end
    end
    isempty(bindings) && (scope = _statement_scope!(scopes, scope, ex, 2))
    for (i, b) in enumerate(bindings)
        _statement_annotation!(scopes, scope, value(b) ? b.args[1] : b)
        value(b) && _statement_walk!(scopes, scope, b.args[2])
        site = i < length(bindings) && value(bindings[i+1]) ? bindings[i+1] : ex
        scope = _statement_scope!(scopes, scope, site, 2)
        if value(b)
            _statement_pattern!(scope, b.args[1])
        elseif Meta.isexpr(b, :(=), 2) # let f(x) = ...
            _kernel_function_name!(scope.bound, b.args[1])
            _statement_function!(scopes, scope, b)
        else
            _statement_pattern!(scope, b)
        end
    end
    _statement_walk!(scopes, scope, ex.args[2])
end

# In a flattened generator Julia destructures the final iteration
# variable outside the scope of its term. Put a slurping pattern in an
# explicit let there, so the rest can be declared before it is assigned.
function _statement_flatten!(ex)
    generator = ex.args[1].args[1]
    while Meta.isexpr(generator, :flatten)
        generator = generator.args[1].args[1]
    end
    Meta.isexpr(generator, :generator) || return
    for spec in generator.args[2:end]
        bindings = filter(_slurping_binding, _statement_ranges(spec))
        isempty(bindings) && continue
        names = _kernel_mentioned_names!(Set{Symbol}(), generator)
        i = 1
        # Not a comprehension: over elements of unknown type it widens its
        # result with `similar` (construction_iteration.jl).
        patterns, items = Any[], Symbol[]
        for b in bindings
            while Symbol("##iteration#", i) in names
                i += 1
            end
            push!(patterns, b.args[1])
            b.args[1] = Symbol("##iteration#", i)
            push!(items, b.args[1])
            i += 1
        end
        # A filter destructures all its arguments in the predicate's own
        # scope. A `local` there applies to the rest assignment, whereas
        # a `local` in the term shadows the already assigned rest.
        group(xs) = length(xs) == 1 ? only(xs) : Expr(:tuple, xs...)
        binding = Expr(:(=), group(patterns), group(items))
        generator.args[1] = Expr(:let, binding, Expr(:let, Expr(:block), generator.args[1]))
        if Meta.isexpr(spec, :filter)
            spec.args[1] = Expr(:let, copy(binding), spec.args[1])
        end
    end
end

function _statement_generator!(scopes, scope, generator; typed = false)
    term = _statement_scope!(scopes, scope, generator, 1)
    for spec in generator.args[2:end]
        for b in _statement_ranges(spec)
            Meta.isexpr(b, :(=), 2) || continue
            _statement_walk!(scopes, scope, b.args[2])
            if typed && spec !== generator.args[2] && _slurping_binding(b)
                # With several ranges Julia makes the last loop outermost.
                # There is no expression before the next loop. Introduce a
                # new rest alongside the ranges, before either loop starts.
                prior = copy(term.assigned)
                _statement_pattern!(term, b.args[1])
                for name in setdiff(term.assigned, prior)
                    push!(scope.assigned, name)
                    delete!(term.assigned, name)
                end
            else
                _statement_pattern!(term, b.args[1])
            end
        end
        if Meta.isexpr(spec, :filter)
            predicate = _statement_scope!(scopes, scope, spec, 1)
            union!(predicate.bound, term.bound)
            union!(predicate.assigned, term.assigned)
            _statement_walk!(scopes, predicate, spec.args[1])
        end
    end
    _statement_walk!(scopes, term, generator.args[1])
end

# Only interpolations of a quotation run here.
function _statement_quote!(scopes, scope, ex, depth)
    ex isa Expr && ex.head !== :inert || return
    depth == 0 && return _statement_walk!(scopes, scope, ex)
    level = depth + (ex.head === :quote ? 1 : ex.head === :$ ? -1 : 0)
    for a in ex.args
        _statement_quote!(scopes, scope, a, level)
    end
end

function _statement_walk!(scopes, scope, ex)
    ex isa Expr || return
    h, a = ex.head, ex.args
    visit(x) = _statement_walk!(scopes, scope, x)
    if h in (:inert, :meta, :macrocall)
        return
    elseif h === :quote
        foreach(x -> _statement_quote!(scopes, scope, x, 1), a)
    elseif h === :function || h === :-> || h === :(=) && _kernel_is_method_signature(a[1])
        h === :-> || _kernel_function_name!(scope.assigned, a[1])
        length(a) == 2 && _statement_function!(scopes, scope, ex)
    elseif h in (:local, :global)
        for decl in a
            target = Meta.isexpr(decl, (:(=), :function)) ? decl.args[1] : decl
            _kernel_assignment_names!(scope.bound, target)
            if _kernel_is_method_signature(target)
                visit(decl)
            else
                _statement_annotation!(scopes, scope, target)
                Meta.isexpr(decl, :(=)) && visit(decl.args[2])
            end
        end
    elseif h in (:let, :for)
        _statement_header!(scopes, scope, ex)
    elseif h === :while
        visit(a[1])
        _statement_walk!(scopes, _statement_scope!(scopes, scope, ex, 2), a[2])
    elseif h === :try
        for i in eachindex(a)
            (i == 2 || a[i] === false) && continue
            part = _statement_scope!(scopes, scope, ex, i)
            i == 3 && a[2] isa Symbol && push!(part.assigned, a[2])
            _statement_walk!(scopes, part, a[i])
        end
    elseif h === :typed_comprehension && Meta.isexpr(a[2], :generator) &&
           all(x -> Meta.isexpr(x, :(=), 2), a[2].args[2:end])
        # Julia lowers a typed, unfiltered comprehension to a loop. The
        # element type and all ranges share a scope outside that loop.
        ranges = _statement_scope!(scopes, scope, a[2].args[2], 2)
        _statement_walk!(scopes, ranges, a[1])
        _statement_generator!(scopes, ranges, a[2]; typed = true)
    elseif h === :flatten
        _statement_flatten!(ex)
        visit(a[1])
    elseif h === :generator
        _statement_generator!(scopes, scope, ex)
    elseif h in (:tuple, :parameters)
        foreach(x -> visit(_scope_field_value(x)), a)
    elseif h === :kw
        visit(last(a))
    else
        (h === :(=) || h in _SCOPE_UPDATES) && _kernel_assignment_names!(scope.assigned, a[1])
        foreach(visit, a)
    end
    nothing
end
