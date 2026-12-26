# A function that a kernel's source defines and calls, `g(a, p = 2a; q = 1.0) = …`, for the
# exporters. Julia lowers the defaults to functions that fill them in:
#
#     g(a, p, q) = …
#     var"g#1"(a) = let p = 2a, q = 1.0; g(a, p, q) end      # for the calls `g(x)`
#
# A default is computed at the call, from the arguments before it, and reads the variables
# around the definition. `_local_functions_filled` writes that, so that an exporter meets
# calls that give each argument by position. It leaves a function as written, for the
# exporter to refuse, unless its name has one definition and no other value, and every
# mention of it is a call after the definition that Julia has a method for.
struct _LocalFunction
    name::Symbol
    # Each parameter as declared, without its default, and the names of the keywords.
    parameters::Vector{Any}
    names::Vector{Symbol}
    positional::Int
    defaults::Dict{Symbol,Any}
    body::Any
end
_local_function_name(ex) = Meta.isexpr(ex, (:(=), :function), 2) && Meta.isexpr(ex.args[1], :call) &&
    ex.args[1].args[1] isa Symbol ? ex.args[1].args[1]::Symbol : nothing
# The definition `ex`, or `nothing` where it is none or a parameter is not a name with or
# without a type.
function _local_function(ex)
    name = _local_function_name(ex)
    name === nothing && return nothing
    f = _LocalFunction(name, Any[], Symbol[], 0, Dict{Symbol,Any}(), ex.args[2])
    signature = ex.args[1].args[2:end]
    keywords = Any[p for a in signature if Meta.isexpr(a, :parameters) for p in a.args]
    positional = Any[a for a in signature if !Meta.isexpr(a, :parameters)]
    for p in [positional; keywords]
        filled = Meta.isexpr(p, (:kw, :(=)), 2)
        parameter = filled ? p.args[1] : p
        n = Meta.isexpr(parameter, :(::), 2) ? parameter.args[1] : parameter
        n isa Symbol || return nothing
        n in f.names && return nothing
        filled && (f.defaults[n] = p.args[2])
        push!(f.parameters, parameter)
        push!(f.names, n)
    end
    _LocalFunction(name, f.parameters, f.names, length(positional), f.defaults, f.body)
end

# Every expression inside `ex` that is code, with the labels of named arguments and fields
# left out.
function _each_code(visit, ex)
    ex isa Expr || return
    ex.head in (:quote, :inert) && return
    labels = ex.head in (:call, :tuple, :parameters, :kw)
    for (k, a) in enumerate(ex.args)
        ex.head === :kw && k == 1 && continue
        visit(labels && Meta.isexpr(a, (:kw, :(=)), 2) ? a.args[2] : a)
    end
end
# How often `ex` defines `name`, and gives it a value of another kind.
function _local_function_givings(ex, name)
    ex isa Expr || return (0, 0)
    ex.head in (:quote, :inert) && return (0, 0)
    defined::Int = 0
    bound::Int = 0
    binds(target) = name in Emission.binder_names!(Set{Symbol}(), target)
    if (named = _local_function_name(ex)) !== nothing
        defined += named === name
        bound += _any_of(binds, ex.args[1].args[2:end])
    elseif ex.head in (:->, :function, :(=)) || _kernel_assignment_head(ex.head)
        bound += binds(ex.args[1])
    elseif ex.head in (:local, :global)
        bound += _any_of(binds, ex.args)
    elseif ex.head === :let
        bound += _any_of(a -> a === name, Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
    end
    _each_code(ex) do a
        d, b = _local_function_givings(a, name)::Tuple{Int,Int}
        defined += d
        bound += b
    end
    defined, bound
end
_local_function_given_once(source, name) = _local_function_givings(source, name) == (1, 0)

# `g.(x)` calls `g` for each entry. `_kernel_native_broadcasts` writes it as
# `_native_broadcasted(g, x)`.
_local_function_dotted(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
_local_function_lazy(ex) = Meta.isexpr(ex, :call) && length(ex.args) >= 2 &&
    ex.args[1] == GlobalRef(@__MODULE__, :_native_broadcasted)
# Which entry of `ex.args` is the function that `ex` calls, or 0.
_local_function_callee(ex) = _local_function_lazy(ex) ? 2 : Meta.isexpr(ex, :call) || _local_function_dotted(ex) ? 1 : 0
# The calls of `name` in `ex`, or `false` once it is mentioned in another way.
function _local_function_calls!(calls, ex, name)
    ex === name && return false
    at = _local_function_callee(ex)
    called = at > 0 && ex.args[at] === name
    called && push!(calls, ex)
    only_called, k = true, 0
    _each_code(ex) do a
        k += 1
        called && k == at || (only_called &= _local_function_calls!(calls, a, name))
    end
    only_called
end

# The arguments of the call `ex` in the order it gives them, with the name of each keyword:
# `nothing` where it splats some.
function _local_function_arguments(ex)
    positional, keywords = Any[], Pair{Symbol,Any}[]
    keyword(a) = a isa Symbol ? (push!(keywords, a => a); true) :
        Meta.isexpr(a, (:kw, :(=)), 2) && a.args[1] isa Symbol ? (push!(keywords, a.args[1] => a.args[2]); true) : false
    dotted = _local_function_dotted(ex)
    for a in (dotted ? ex.args[2].args : ex.args[_local_function_callee(ex)+1:end])
        # The keywords of `g.(x; k)` are the same for each entry, which a call by position is not.
        dotted && Meta.isexpr(a, (:parameters, :kw, :(=))) && return nothing
        if Meta.isexpr(a, :parameters)
            _all_of(keyword, a.args) || return nothing
        elseif Meta.isexpr(a, :kw)
            keyword(a) || return nothing
        else
            Meta.isexpr(a, :...) && return nothing
            push!(positional, a)
        end
    end
    positional, keywords
end
# Whether Julia has a method of `f` for `n` positional arguments and `keywords`.
_local_function_takes(f, n, keywords) =
    n <= f.positional && allunique(keywords) && issubset(keywords, f.names[f.positional+1:end]) &&
    _all_of(k -> k <= n || f.names[k] in keywords || haskey(f.defaults, f.names[k]), eachindex(f.names))

# `rest`, the statements after the definition of `f`, with each call giving every argument
# of `f` by position, and the functions that fill in what calls leave out. `nothing` where a
# call or a default does not allow that.
function _local_function_filled(f::_LocalFunction, rest)
    calls = Any[]
    _all_of(s -> _local_function_calls!(calls, s, f.name), rest) || return nothing
    # A keyword's default reads the arguments before it: a later one of the same name as a
    # variable around the definition is not that variable.
    for k in f.positional+1:length(f.names)
        reads = Emission.symbols_read!(Symbol[], get(f.defaults, f.names[k], nothing))
        isdisjoint(reads, f.names[k+1:end]) || return nothing
    end
    shorter = Dict{Tuple{Int,Vector{Symbol}},Symbol}()
    added = Any[]
    replaced = IdDict{Any,Any}()
    for call in calls
        arguments = _local_function_arguments(call)
        arguments === nothing && return nothing
        positional, keywords = arguments
        n, given = length(positional), Symbol[first(k) for k in keywords]
        _local_function_takes(f, n, given) || return nothing
        callee = [f.names[1:n]; given] == f.names ? f.name : get!(shorter, (n, given)) do
            name = Symbol(f.name, "#", length(shorter) + 1)
            parameters = Any[f.parameters[findfirst(==(p), f.names)] for p in [f.names[1:n]; given]]
            missed = Any[Expr(:(=), p, f.defaults[p]) for p in f.names[n+1:end] if !(p in given)]
            whole = Expr(:block, Expr(:call, f.name, f.names...))
            push!(added, Expr(:(=), Expr(:call, name, parameters...),
                              isempty(missed) ? whole : Expr(:let, Expr(:block, missed...), whole)))
            name
        end
        replaced[call] = (callee, Any[positional; _vector(last, Any, keywords)])
    end
    rewrite(ex) = begin
        ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
        haskey(replaced, ex) || return _with_args(ex, _vector(rewrite, Any, ex.args))
        callee, arguments = replaced[ex]
        given = _vector(rewrite, Any, arguments)
        ex.head === :. ? Expr(:., callee, Expr(:tuple, given...)) :
            Expr(:call, ex.args[1:_local_function_callee(ex)-1]..., callee, given...)
    end
    Any[added; _vector(rewrite, Any, rest)]
end
_with_args(ex, args) = length(args) == length(ex.args) && all(args .=== ex.args) ? ex : Expr(ex.head, args...)

# `source` with the defaults of its local functions filled in, as described above.
_local_functions_filled(source) = _local_function_defaults(source) ? _fill_local_functions(source, source) : source
_local_function_defaults(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_local_function_name(ex) !== nothing && _any_of(p -> Meta.isexpr(p, (:kw, :(=), :parameters)), ex.args[1].args) ||
     _any_of(_local_function_defaults, ex.args))
function _fill_local_functions(ex, source)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    written = ex
    ex = _with_args(ex, Any[_fill_local_functions(a, source) for a in ex.args])
    ex.head === :block || return ex
    statements, k = copy(ex.args), 1
    while k < length(statements)
        definition = statements[k]
        f = _local_function_defaults(definition) ? _local_function(definition) : nothing
        if f !== nothing && _local_function_given_once(source, f.name) && !_mentions_symbol(f.body, f.name) &&
           !_any_of(d -> _mentions_symbol(d, f.name), values(f.defaults)) &&
           _all_of(s -> !_mentions_symbol(s, f.name), statements[1:k-1]) &&
           _mention_count(source, f.name) == _mention_count(written, f.name) &&
           (rest = _local_function_filled(f, statements[k+1:end])) !== nothing
            whole = Expr(definition.head, Expr(:call, f.name, f.parameters...), f.body)
            statements = Any[statements[1:k-1]; Any[whole]; rest]
        end
        k += 1
    end
    _with_args(ex, statements)
end
_mention_count(ex, name) = ex === name ? 1 : ex isa Expr && !(ex.head in (:quote, :inert)) ?
    sum(a -> _mention_count(a, name), ex.args; init = 0)::Int : 0

# `source` with each local function `g(a, p) = …` as `g = (a, p) -> …`, which is the same
# where the name has that one definition and the function does not call itself. Others stay.
_local_functions_anonymous(source) = _anonymous_local_functions(source, source)
function _anonymous_local_functions(ex, source)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    ex = _with_args(ex, Any[_anonymous_local_functions(a, source) for a in ex.args])
    f = _local_function(ex)
    f !== nothing && isempty(f.defaults) && f.positional == length(f.names) &&
        _local_function_given_once(source, f.name) && !_mentions_symbol(f.body, f.name) || return ex
    Expr(:(=), f.name, Expr(:->, Expr(:tuple, f.parameters...), _without_last_return(f.body)))
end
# A body whose last statement is `return x` has the value `x`.
function _without_last_return(body)
    Meta.isexpr(body, :return, 1) && return body.args[1]
    Meta.isexpr(body, (:if, :elseif), 3) &&
        return _with_args(body, Any[body.args[1]; _vector(_without_last_return, Any, body.args[2:3])])
    Meta.isexpr(body, :block) && !isempty(body.args) || return body
    _with_args(body, Any[body.args[1:end-1]; Any[_without_last_return(body.args[end])]])
end
