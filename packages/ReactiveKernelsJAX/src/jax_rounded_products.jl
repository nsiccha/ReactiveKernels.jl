# Products that keep their own rounding, as Julia rounds them.
#
# XLA's CPU compiler merges a product with the sum that reads it, `x*x - y*y`,
# into one operation that rounds once. Where `x == y` that gives the rounding
# error of `y*y`, about 1e-17, and not the 0 of Julia. `sqrt` of it is NaN or
# 1e-8, `log` of it is finite, and a check of the operand need not see the same
# number, as XLA computes it again for each reader. So where a function with a
# limited range (`sqrt`, `log`, `asin`, a fractional power, a check that raises a
# `DomainError` or the `InexactError` of `Int(x)`) reads such a sum, `_rk_rounded`
# keeps XLA from merging it.
#
# The function and the sum are often apart: a sum named first, a cell's argument
# computed in an earlier plate, a helper's parameter or result, a scan's carry.
# All of them are plain in the finished module and nowhere else, so this pass
# reads the module: from each such function back through names, calls and
# parameters to the sums its operand is computed from. A product it marks without
# need costs a little speed and leaves the value right, so it follows every
# value a name can have, and a statement it cannot read is left as it is.

# `jax.lax.optimization_barrier` does not do this: XLA drops it before LLVM compiles
# the body of a loop, which merges the two there. A selection stays, and it uses no
# operation that `_rk_sqrt` does not: the modules for a GPU and the selected reads of
# a row translate traced programs from fixed lists of operations.
const _JAX_ROUNDED = """
def _rk_rounded(x):
    # The product `x`, rounded on its own. XLA on CPU would merge it with the sum that
    # reads it and round once: `x*x - y*y` of equal `x` and `y` would not be 0.
    if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating):
        return jnp.where(x == x, x, jnp.nan)
    return x
"""

# --- the module as expressions ----------------------------------------------

# An expression of the module: its kind, its bytes in the text of its block, its
# operator, name or literal, and its operands. `paren` is where the parentheses
# around it open, or 0. `scope` is the function a `:lambda` is, or 0.
struct _PyNode
    kind::Symbol
    id::Int
    from::Int
    to::Int
    paren::Int
    name::String
    operands::Vector{_PyNode}
    scope::Int
end
# A function of the module (`:lambda`s included), or the text outside of any (the
# first). A name's values are the expressions it is assigned, each with the
# position the name has in an unpacked tuple, or 0. `fixed` is a helper whose text
# the exporter has, whatever the program: a call of it is read as one of JAX's
# functions is, by its arguments and the functions among them.
struct _PyFunction
    id::Int
    parent::Int
    fixed::Bool
    parameters::Vector{String}
    values::Dict{String,Vector{Tuple{_PyNode,Int}}}
    functions::Dict{String,Int}
    returned::Vector{_PyNode}
end
_PyFunction(id::Int, parent::Int, fixed::Bool) =
    _PyFunction(id, parent, fixed, String[], Dict{String,Vector{Tuple{_PyNode,Int}}}(), Dict{String,Int}(), _PyNode[])

struct _PyToken
    kind::Char    # 'n'ame, 'd'igits, 's'tring, 'o'perator, 'l'ine end, 'e'nd
    from::Int
    to::Int
end
mutable struct _PyModule
    texts::Vector{String}
    fixed::Vector{Bool}
    functions::Vector{_PyFunction}
    nodes::Int
    calls::Vector{Tuple{_PyNode,Int}}            # with the function each is in
    powers::Vector{Tuple{_PyNode,Int}}
    sums::Dict{Tuple{Int,UInt},Vector{_PyNode}}    # of a block, by the hash of their text
    blocks::Vector{Int}                          # the block of each node
    # The statement being read: its block, tokens, position and function.
    block::Int
    tokens::Vector{_PyToken}
    at::Int
    stop::Int
    scope::Int
    failed::Bool
end
_PyModule(texts::Vector{String}, fixed::Vector{Bool}) =
    _PyModule(texts, fixed, [_PyFunction(1, 0, false)], 0, Tuple{_PyNode,Int}[], Tuple{_PyNode,Int}[],
              Dict{Tuple{Int,UInt},Vector{_PyNode}}(), Int[], 0, _PyToken[], 1, 0, 1, false)

const _PY_TOKEN = r"""(?x)
    (?<skip> [\ \t]+ | \\\n | \#[^\n]* ) |
    (?<string> [rbfuRBFU]{0,2} (?: \"\"\"(?s:.*?)\"\"\" | '''(?s:.*?)''' |
                                   \"(?:[^\"\\\n]|\\.)*\" | '(?:[^'\\\n]|\\.)*' ) ) |
    (?<digits> (?: \d[\d_]*\.?\d* | \.\d+ ) (?: [eE][+-]?\d+ )? [jJ]? | 0[xXbBoO][\da-fA-F]+ ) |
    (?<name> [^\W\d]\w* ) |
    (?<line> \n ) |
    (?<operator> \*\*= | //= | <<= | >>= | \.\.\. | \*\* | // | << | >> | [-+*/%@&|^<>=!:]= | -> | . )
    """
# The tokens of `text`, without the line ends inside brackets.
function _py_tokens(text::String)
    tokens, depth = _PyToken[], 0
    for m in eachmatch(_PY_TOKEN, text)
        m[1] === nothing || continue
        kind = m[2] !== nothing ? 's' : m[3] !== nothing ? 'd' : m[4] !== nothing ? 'n' : m[5] !== nothing ? 'l' : 'o'
        if kind == 'o'
            c = codeunit(text, m.offset)
            depth += c in (UInt8('('), UInt8('['), UInt8('{')) ? 1 : c in (UInt8(')'), UInt8(']'), UInt8('}')) ? -1 : 0
        end
        kind == 'l' && depth > 0 && continue
        push!(tokens, _PyToken(kind, m.offset, m.offset + ncodeunits(m.match) - 1))
    end
    tokens
end
_py_text(m::_PyModule, t::_PyToken) = SubString(m.texts[m.block], t.from, prevind(m.texts[m.block], t.to + 1))
_py_text(m::_PyModule, n::_PyNode) =
    SubString(m.texts[m.blocks[n.id]], n.from, prevind(m.texts[m.blocks[n.id]], n.to + 1))
_py_peek(m::_PyModule) = m.at <= m.stop ? _py_text(m, m.tokens[m.at]) : SubString("", 1, 0)
_py_kind(m::_PyModule) = m.at <= m.stop ? m.tokens[m.at].kind : 'e'
_py_is(m::_PyModule, s::String) = m.at <= m.stop && m.tokens[m.at].kind != 's' && _py_peek(m) == s
function _py_take!(m::_PyModule, s::String)
    _py_is(m, s) || return false
    m.at += 1
    true
end
_py_expect!(m::_PyModule, s::String) = _py_take!(m, s) || (m.failed = true; false)
_py_from(m::_PyModule) = m.at <= m.stop ? m.tokens[m.at].from : m.stop == 0 ? 1 : m.tokens[m.stop].to
_py_end(m::_PyModule) = m.at > 1 ? m.tokens[m.at-1].to : 1
function _py_node!(m::_PyModule, kind::Symbol, from::Int, name::AbstractString, operands::Vector{_PyNode};
                   to::Int = _py_end(m), paren::Int = 0, scope::Int = 0)
    m.nodes += 1
    push!(m.blocks, m.block)
    _PyNode(kind, m.nodes, from, to, paren, String(name), operands, scope)
end
# What a node cannot be read as, so its statement is left alone.
function _py_unread!(m::_PyModule)
    m.failed = true
    _py_node!(m, :unread, _py_from(m), "", _PyNode[]; to = _py_from(m))
end

const _PY_BINARY = Dict{String,Int}("or" => 1, "and" => 2, "in" => 4, "is" => 4, "not" => 4, "<" => 4, ">" => 4,
    "==" => 4, ">=" => 4, "<=" => 4, "!=" => 4, "|" => 5, "^" => 6, "&" => 7, "<<" => 8, ">>" => 8,
    "+" => 9, "-" => 9, "*" => 10, "/" => 10, "//" => 10, "%" => 10, "@" => 10, "**" => 12)

# `a, b` without parentheses, or one expression.
function _py_expressions!(m::_PyModule)
    from = _py_from(m)
    first = _py_expression!(m)
    _py_is(m, ",") || return first
    items = [first]
    while !m.failed && _py_take!(m, ",")
        (m.at > m.stop || _py_kind(m) == 'o' && _py_peek(m) in (")", "]", "}", "=", ":")) && break
        push!(items, _py_expression!(m))
    end
    _py_node!(m, :tuple, from, "", items)
end
function _py_expression!(m::_PyModule)
    from = _py_from(m)
    if _py_take!(m, "*") || _py_take!(m, "**")
        return _py_node!(m, :unary, from, "*", [_py_expression!(m)])
    end
    _py_is(m, "lambda") && return _py_lambda!(m)
    value = _py_operation!(m, 1)
    if _py_take!(m, ":=")
        value.kind === :name || return _py_unread!(m)
        assigned = _py_expression!(m)
        _py_assign!(m, value, assigned, 0)
        return assigned
    end
    _py_take!(m, "if") || return value
    condition = _py_operation!(m, 1)
    _py_expect!(m, "else") || return value
    other = _py_expression!(m)
    _py_node!(m, :either, from, "", [value, other, condition])
end
function _py_lambda!(m::_PyModule)
    from = _py_from(m)
    m.at += 1
    outer = m.scope
    f = _PyFunction(length(m.functions) + 1, outer, false)
    push!(m.functions, f)
    _py_parameters!(m, f, ":")
    m.scope = f.id
    push!(f.returned, _py_expression!(m))
    m.scope = outer
    _py_node!(m, :lambda, from, "", _PyNode[]; scope = f.id)
end
# The parameters up to `close`, which is taken. Defaults are read, not kept.
function _py_parameters!(m::_PyModule, f::_PyFunction, close::String)
    while !m.failed && !_py_take!(m, close)
        _py_take!(m, "*") || _py_take!(m, "**") || _py_take!(m, "/")
        if _py_kind(m) == 'n'
            push!(f.parameters, String(_py_peek(m)))
            m.at += 1
            close == ")" && _py_take!(m, ":") && _py_expression!(m)
            _py_take!(m, "=") && _py_expression!(m)
        end
        _py_is(m, close) || _py_expect!(m, ",")
    end
end
# Operators that bind at least as tightly as `level`.
function _py_operation!(m::_PyModule, level::Int)
    from = _py_from(m)
    local left::_PyNode
    if _py_take!(m, "not")
        left = _py_node!(m, :unary, from, "not", [_py_operation!(m, 4)])
    elseif _py_is(m, "-") || _py_is(m, "+") || _py_is(m, "~")
        sign = String(_py_peek(m))
        m.at += 1
        left = _py_node!(m, :unary, from, sign, [_py_operation!(m, 11)])
    else
        left = _py_operand!(m)
    end
    while !m.failed && m.at <= m.stop && m.tokens[m.at].kind in ('o', 'n')
        op = String(_py_peek(m))
        binds = get(_PY_BINARY, op, 0)
        binds >= level && binds > 0 || break
        m.at += 1
        op == "not" && (_py_expect!(m, "in") || break)
        op == "is" && _py_take!(m, "not")
        right = _py_operation!(m, op == "**" ? 11 : binds + 1)
        left = _py_node!(m, binds == 4 ? :compared : :binary, from, op, [left, right])
        op == "**" && push!(m.powers, (left, m.scope))
        op in ("+", "-") && push!(get!(() -> _PyNode[], m.sums, (m.block, hash(_py_text(m, left)))), left)
    end
    left
end
function _py_operand!(m::_PyModule)
    from, kind = _py_from(m), _py_kind(m)
    local value::_PyNode
    if kind == 's'
        while _py_kind(m) == 's'
            m.at += 1
        end
        value = _py_node!(m, :string, from, "", _PyNode[])
    elseif kind == 'd' || _py_is(m, "None") || _py_is(m, "True") || _py_is(m, "False") || _py_is(m, "...")
        name = _py_peek(m)
        m.at += 1
        value = _py_node!(m, :literal, from, name, _PyNode[])
    elseif kind == 'n'
        name = _py_peek(m)
        haskey(_PY_BINARY, name) && return _py_unread!(m)
        m.at += 1
        value = _py_node!(m, :name, from, name, _PyNode[])
    elseif _py_is(m, "(") || _py_is(m, "[") || _py_is(m, "{")
        close = _py_is(m, "(") ? ")" : _py_is(m, "[") ? "]" : "}"
        m.at += 1
        items = _py_items!(m, close)
        if close == ")" && length(items) == 1 && items[1].kind !== :each &&
           !(m.tokens[m.at-2].kind == 'o' && _py_text(m, m.tokens[m.at-2]) == ",")
            v = only(items)
            value = _PyNode(v.kind, v.id, v.from, v.to, from, v.name, v.operands, v.scope)
        else
            value = _py_node!(m, :tuple, from, "", items)
        end
    else
        return _py_unread!(m)
    end
    while !m.failed
        start = value.paren == 0 ? value.from : value.paren
        if _py_take!(m, ".")
            _py_kind(m) == 'n' || return _py_unread!(m)
            name = _py_peek(m)
            m.at += 1
            value = _py_node!(m, :field, start, name, [value])
        elseif _py_take!(m, "(")
            value = _py_node!(m, :call, start, "", pushfirst!(_py_items!(m, ")"), value))
            push!(m.calls, (value, m.scope))
        elseif _py_take!(m, "[")
            value = _py_node!(m, :entry, start, "", pushfirst!(_py_items!(m, "]"), value))
        else
            break
        end
    end
    value
end
# The entries of a call, index, tuple, list or dictionary up to `close`, which is
# taken: `x`, `name=x`, `a:b`, `*x`, and `x for i in y`, whose `:each` holds `x` and `y`.
function _py_items!(m::_PyModule, close::String)
    items = _PyNode[]
    while !m.failed && !_py_take!(m, close)
        m.at > m.stop && return (m.failed = true; items)
        from = _py_from(m)
        (_py_take!(m, ":") || _py_take!(m, ",")) && continue
        item = _py_expression!(m)
        if item.kind === :name && _py_take!(m, "=")
            item = _py_node!(m, :named, from, item.name, [_py_expression!(m)])
        end
        while !m.failed && _py_take!(m, "for")
            target = _py_targets!(m)
            _py_expect!(m, "in") || break
            source = _py_operation!(m, 1)
            _py_assign!(m, target, source, 0)
            while !m.failed && _py_take!(m, "if")
                _py_operation!(m, 1)
            end
            item = _py_node!(m, :each, from, "", [item, source])
        end
        push!(items, item)
        _py_is(m, close) || _py_take!(m, ":") || _py_expect!(m, ",")
    end
    items
end
# The names a `for` gives values, without reading its `in` as an operator.
function _py_targets!(m::_PyModule)
    from = _py_from(m)
    items = [_py_operand!(m)]
    while !m.failed && _py_take!(m, ",")
        _py_is(m, "in") && break
        push!(items, _py_operand!(m))
    end
    length(items) == 1 ? only(items) : _py_node!(m, :tuple, from, "", items)
end
function _py_assign!(m::_PyModule, target::_PyNode, value::_PyNode, position::Int)
    if target.kind === :name
        values = m.functions[m.scope].values
        push!(get!(() -> Tuple{_PyNode,Int}[], values, target.name), (value, position))
    elseif target.kind === :tuple
        for (k, t) in enumerate(target.operands)
            _py_assign!(m, t, value, position == 0 ? k : 0)
        end
    elseif target.kind === :unary
        _py_assign!(m, only(target.operands), value, 0)
    end
    nothing
end

# Read each block: its functions, and in each the values of its names.
function _py_read(texts::Vector{String}, fixed::Vector{Bool})
    m = _PyModule(texts, fixed)
    for block in eachindex(texts)
        m.block = block
        m.tokens = _py_tokens(texts[block])
        open = Tuple{Int,Int}[]    # the functions the line is in, by their indentation
        first = 1
        while first <= length(m.tokens)
            last = something(findnext(t -> t.kind == 'l', m.tokens, first), length(m.tokens) + 1)
            first == last || _py_line!(m, open, first, last - 1)
            first = last + 1
        end
    end
    m
end
function _py_line!(m::_PyModule, open::Vector{Tuple{Int,Int}}, first::Int, last::Int)
    text = m.texts[m.block]
    start = findprev('\n', text, m.tokens[first].from)
    margin = m.tokens[first].from - (start === nothing ? 0 : start) - 1
    while !isempty(open) && open[end][1] >= margin
        pop!(open)
    end
    m.at, m.stop, m.failed = first, last, false
    _py_statement!(m, open, margin)
    nothing
end
_py_statement_scope(open) = isempty(open) ? 1 : open[end][2]
function _py_statement!(m::_PyModule, open::Vector{Tuple{Int,Int}}, margin::Int)
    m.scope = _py_statement_scope(open)
    _py_kind(m) == 's' && return nothing
    if _py_take!(m, "def")
        f = _PyFunction(length(m.functions) + 1, m.scope, m.fixed[m.block])
        push!(m.functions, f)
        m.functions[m.scope].functions[String(_py_peek(m))] = f.id
        m.at += 1
        _py_expect!(m, "(") && _py_parameters!(m, f, ")")
        _py_take!(m, "->") && _py_expression!(m)
        push!(open, (margin, f.id))
        _py_expect!(m, ":") && m.at <= m.stop && _py_statement!(m, open, margin + 1)
        return nothing
    end
    word = _py_kind(m) == 'n' ? String(_py_peek(m)) : ""
    word in ("class", "import", "from", "global", "nonlocal", "pass", "break", "continue", "raise", "del", "assert") &&
        return nothing
    if word in ("if", "elif", "while", "for", "with", "else", "try", "except", "finally")
        m.at += 1
        if word == "for"
            target = _py_targets!(m)
            _py_expect!(m, "in") && _py_assign!(m, target, _py_expressions!(m), 0)
        elseif word in ("if", "elif", "while")
            _py_expression!(m)
        elseif word in ("with", "except")
            while m.at <= m.stop && !_py_is(m, ":")
                m.at += 1
            end
        end
        _py_expect!(m, ":") && m.at <= m.stop && _py_statement!(m, open, margin + 1)
        return nothing
    end
    _py_take!(m, "@") && return (_py_expression!(m); nothing)
    returns = _py_take!(m, "return") || _py_take!(m, "yield")
    returns && m.at > m.stop && return nothing
    value = _py_expressions!(m)
    if returns
        push!(m.functions[m.scope].returned, value)
        return nothing
    end
    targets = [value]
    _py_take!(m, ":") && _py_expression!(m)
    if m.at <= m.stop && _py_kind(m) == 'o' && endswith(_py_peek(m), '=') && _py_peek(m) != "="
        # `x += y` is the sum of `x` and `y`, whose `x` cannot be marked here.
        op = String(chop(_py_peek(m)))
        m.at += 1
        added = _py_expressions!(m)
        sum = _py_node!(m, op in ("+", "-") ? :added : :binary, value.from, op, [value, added])
        _py_assign!(m, value, sum, 0)
        return nothing
    end
    while !m.failed && _py_take!(m, "=")
        value = _py_expressions!(m)
        push!(targets, value)
    end
    m.failed && return nothing
    for target in targets[1:end-1]
        _py_assign!(m, target, value, 0)
    end
    nothing
end

# --- from each limited function back to its sums ----------------------------

# The functions whose operand is limited, and whether it is limited to numbers
# that are not negative: a sum of such numbers is one however it is rounded.
const _PY_LIMITED = Dict{String,Bool}("_rk_sqrt" => true, "jnp.sqrt" => true, "jnp.log" => true,
    "jnp.log2" => true, "jnp.log10" => true, "jnp.power" => true, "jnp.log1p" => false, "jnp.arcsin" => false,
    "jnp.arccos" => false, "jnp.arctanh" => false, "jnp.arccosh" => false, "_rk_acosh" => false, "jsp.erfinv" => false,
    "jsp.logit" => true, "jsp.xlogy" => true, "jsp.xlog1py" => false, "_rk_hypot" => false)
# Functions of numbers: their value is no product, whatever their operand is. One that gives
# only positive numbers, or its own limited search, ends the search of such a function.
const _PY_POSITIVE = Set{String}(("exp", "exp2", "cosh", "erfc", "softplus", "sigmoid", "sqrt", "_rk_sqrt"))
const _PY_FUNCTIONS = union(_PY_POSITIVE, ("log", "log2", "log10", "log1p", "arcsin", "arccos", "arctanh", "arccosh", "expm1",
    "sin", "cos", "tan", "arctan", "arctan2", "sinh", "tanh", "arcsinh", "_rk_acosh", "cbrt", "erf", "erfinv", "gammaln", "lgamma",
    "digamma", "logsumexp", "logit", "floor", "ceil", "round", "trunc", "sign",
    # These jump as `floor` does: the remainder of 1 is 0, and that of the number below it is not.
    "fmod", "mod", "_rk_mod", "_rk_rem_nearest", "frexp", "nextafter"))
# Functions that do not read the value of their operand. The solution of an ODE is none of
# the sums in its right-hand side.
const _PY_UNREAD = Set{String}(("argsort", "argmax", "argmin", "searchsorted", "nonzero", "zeros", "ones", "arange",
    "zeros_like", "ones_like", "len", "range", "isinstance", "int", "repr", "_rk_ode_solve"))
# Functions that add the entries of an array, or the values of a function they run, one by
# one: each product among them is merged with the running sum.
const _PY_SUMS = r"sum|mean|diff$|^add$|^_rk_map_rows$"

# A call being read: the parameters of `f` are the arguments of `call`, whose own
# names belong to the function `scope`, read within `outer`. Only the innermost
# calls are kept, so that nested helpers stay cheap to read: outside of them, a
# parameter is what any call of its function gives it.
struct _PyFrame
    call::_PyNode
    scope::Int
    f::Int
    key::UInt
    outer::Union{Nothing,_PyFrame}
end
const _PY_FRAMES = 4
# After so many reads only the innermost call is kept: each level of helpers that
# call each other from several places multiplies the reads.
const _PY_READS = 200_000
function _PyFrame(call::_PyNode, scope::Int, f::Int, outer::Union{Nothing,_PyFrame}, kept::Int = _PY_FRAMES)
    outer = outer === nothing || kept == 1 ? nothing : _PyFrame(outer.call, outer.scope, outer.f, outer.outer, kept - 1)
    _PyFrame(call, scope, f, hash((call.id, f), _py_frame_key(outer)), outer)
end
_py_frame_key(frame::Union{Nothing,_PyFrame}) = frame === nothing ? UInt(0) : frame.key
# An expression where it is read: its function, the calls it is read within, and
# the entry of the tuple that is asked for, or 0.
struct _PyRead
    node::_PyNode
    scope::Int
    frame::Union{Nothing,_PyFrame}
    position::Int
end
# A name has the same values wherever its function reads it.
_py_key(r::_PyRead) =
    hash(r.node.kind === :name ? r.node.name : r.node.id, hash((r.scope, r.position), _py_frame_key(r.frame)))
struct _PySearch
    m::_PyModule
    uses::Dict{Int,Vector{Tuple{_PyNode,Int}}}    # the calls that run each function
    seen::Set{Tuple{UInt,Bool}}
    isproduct::Dict{UInt,Bool}                   # the answers of `_py_product`
    added::Set{UInt}                             # what `_py_mark_products!` has read
    products::Dict{Int,_PyNode}                  # to mark
    reads::Base.RefValue{Int}                    # how many expressions were read
end
_PySearch(m::_PyModule) = _PySearch(m, Dict{Int,Vector{Tuple{_PyNode,Int}}}(), Set{Tuple{UInt,Bool}}(),
                                    Dict{UInt,Bool}(), Set{UInt}(), Dict{Int,_PyNode}(), Ref(0))
# What `f` is read within when `call` runs it. Calls in the exporter's own code are not
# kept apart: no product there is marked, and its ODE solver nests too many of them.
_py_within(s::_PySearch, call::_PyNode, scope::Int, f::Int, outer::Union{Nothing,_PyFrame}) =
    scope != 0 && s.m.functions[scope].fixed ? nothing :
        _PyFrame(call, scope, f, outer, s.reads[] > _PY_READS ? 1 : _PY_FRAMES)
# The call of `frame` that runs the function `f`, if one of them does.
function _py_frame_of(frame::Union{Nothing,_PyFrame}, f::Int)
    while frame !== nothing && frame.f != f
        frame = frame.outer
    end
    frame
end

# The functions that take one and return it in another form.
const _PY_WRAPPERS = Set{String}(("vmap", "jit", "checkpoint", "remat", "grad", "value_and_grad", "jacfwd", "jacrev",
    "vectorize", "partial", "custom_jvp", "custom_vjp"))
# Whether a call of `callee` returns a function: one of these, or a helper of the
# module that does (`_rk_serial_map(cell)`).
function _py_gives_function(s::_PySearch, callee::_PyNode, scope::Int, depth::Int)
    callee.kind === :field && return callee.name in _PY_WRAPPERS
    callee.kind === :name || return false
    any(_py_functions!(Int[], s, callee, scope, nothing, depth + 1)) do f
        any(s.m.functions[f].returned) do value
            value.kind === :lambda || value.kind === :name && haskey(s.m.functions[f].functions, value.name) ||
                value.kind === :call && _py_gives_function(s, value.operands[1], f, depth + 1)
        end
    end
end
# The functions that `n` can be: `cell` in `jax.vmap(cell)(x)`.
function _py_functions!(found::Vector{Int}, s::_PySearch, n::_PyNode, scope::Int,
                        frame::Union{Nothing,_PyFrame} = nothing, depth::Int = 0)
    depth > 8 && return found
    if n.kind === :lambda
        n.scope in found || push!(found, n.scope)
    elseif n.kind === :name
        at = scope
        while at != 0
            f = s.m.functions[at]
            defined = get(f.functions, n.name, 0)
            defined == 0 || return (defined in found || push!(found, defined); found)
            k = findfirst(==(n.name), f.parameters)
            if k !== nothing
                # A function that the call being read passes on.
                within = _py_frame_of(frame, at)
                within === nothing && return found
                for r in _py_arguments!(_PyRead[], s, within.call, within.scope, at, k, within.outer, 0; passed = true)
                    _py_functions!(found, s, r.node, r.scope, r.frame, depth + 1)
                end
                return found
            end
            if haskey(f.values, n.name)
                for (value, _) in f.values[n.name]
                    value.kind in (:call, :name, :lambda, :either) && _py_functions!(found, s, value, at, frame, depth + 1)
                end
                return found
            end
            at = f.parent
        end
    elseif n.kind === :call
        # The function that `jax.vmap(cell)` returns, not the value of `cell(x)`.
        _py_gives_function(s, n.operands[1], scope, depth) || return found
        for a in @view n.operands[2:end]
            _py_functions!(found, s, a, scope, frame, depth + 1)
        end
    elseif n.kind === :either
        _py_functions!(found, s, n.operands[1], scope, frame, depth + 1)
        _py_functions!(found, s, n.operands[2], scope, frame, depth + 1)
    elseif n.kind === :named
        _py_functions!(found, s, only(n.operands), scope, frame, depth + 1)
    end
    found
end
# The calls that run each function: directly, or as an argument (`scan(step, ...)`).
function _py_uses!(s::_PySearch)
    # `jax.vmap(cell)` runs nothing where `jax.vmap(cell)(x)` is written.
    made = Set{Int}(call.operands[1].id for (call, _) in s.m.calls)
    for (call, scope) in s.m.calls
        call.id in made && continue
        found = _py_functions!(Int[], s, call.operands[1], scope)
        for a in @view call.operands[2:end]
            _py_functions!(found, s, a, scope)
        end
        for f in found
            push!(get!(() -> Tuple{_PyNode,Int}[], s.uses, f), (call, scope))
        end
    end
end
const _PY_REPEATS = r"scan|loop|fori|while|reduce"
# What the parameter `k` of `f` can be in `call`: the argument at its position
# or of its name, and any argument where the call only passes `f` on. A loop also
# gives it what `f` returned in the step before. `passed` keeps the arguments that
# are functions.
function _py_arguments!(found::Vector{_PyRead}, s::_PySearch, call::_PyNode, scope::Int, f::Int, k::Int,
                        outer::Union{Nothing,_PyFrame}, position::Int; passed::Bool = false)
    arguments = @view call.operands[2:end]
    direct = f in _py_functions!(Int[], s, call.operands[1], scope, outer)
    if direct && !any(a -> a.kind === :unary && a.name == "*", arguments)
        name = s.m.functions[f].parameters[k]
        for (i, a) in enumerate(arguments)
            if a.kind === :named ? a.name == name : i == k
                push!(found, _PyRead(a.kind === :named ? only(a.operands) : a, scope, outer, position))
            end
        end
    else
        for a in arguments
            push!(found, _PyRead(a, scope, outer, position))
        end
        if !passed && occursin(_PY_REPEATS, _py_called(s, call))
            for value in s.m.functions[f].returned
                push!(found, _PyRead(value, f, _py_within(s, call, scope, f, outer), 0))
            end
        end
    end
    found
end
# The expressions whose value the name `n` can have.
function _py_values(s::_PySearch, n::_PyNode, scope::Int, frame::Union{Nothing,_PyFrame}, position::Int)
    found = _PyRead[]
    at = scope
    while at != 0
        f = s.m.functions[at]
        haskey(f.functions, n.name) && return found
        k = findfirst(==(n.name), f.parameters)
        if k !== nothing
            within = _py_frame_of(frame, at)
            if within !== nothing
                _py_arguments!(found, s, within.call, within.scope, at, k, within.outer, position)
            else
                for (call, from) in get(s.uses, at, Tuple{_PyNode,Int}[])
                    _py_arguments!(found, s, call, from, at, k, nothing, position)
                end
            end
        end
        for (value, i) in get(f.values, n.name, Tuple{_PyNode,Int}[])
            push!(found, _PyRead(value, at, frame, i == 0 ? position : i))
        end
        (k !== nothing || haskey(f.values, n.name)) && return found
        at = f.parent
    end
    found
end
# The functions of the program that a call of `callee` runs, whose parameters it gives values.
_py_callees(s::_PySearch, callee::_PyNode, scope::Int, frame::Union{Nothing,_PyFrame}) =
    filter!(f -> !s.m.functions[f].fixed, _py_functions!(Int[], s, callee, scope, frame))
# The expressions whose value the call `n` can have, besides its arguments.
function _py_results(s::_PySearch, n::_PyNode, scope::Int, frame::Union{Nothing,_PyFrame}, position::Int)
    found = _PyRead[]
    callees = _py_callees(s, n.operands[1], scope, frame)
    direct = !isempty(callees)
    if !direct
        for a in @view n.operands[2:end]
            _py_functions!(callees, s, a, scope, frame)
        end
    end
    for f in callees, value in s.m.functions[f].returned
        push!(found, _PyRead(value, f, _py_within(s, n, scope, f, frame), direct ? position : 0))
    end
    found
end
_py_called(s::_PySearch, n::_PyNode) = (callee = n.operands[1]; callee.kind in (:name, :field) ? callee.name : "")
# The same, or "" for a function of the program, whose name says nothing of what it does.
_py_library(s::_PySearch, n::_PyNode, scope::Int, frame::Union{Nothing,_PyFrame} = nothing) =
    isempty(_py_callees(s, n.operands[1], scope, frame)) ? _py_called(s, n) : ""
# `x[0]` of a tuple is that entry of it.
function _py_position(n::_PyNode)
    length(n.operands) == 2 && n.operands[2].kind === :literal || return 0
    k = tryparse(Int, n.operands[2].name)
    k === nothing ? 0 : k + 1
end

# Mark the products of the sums that the value of `r` is computed from. A sum of
# numbers that are not negative keeps its products where `positive`: the function
# takes every number that is not negative, and nothing between it and the sum subtracts.
function _py_mark!(s::_PySearch, r::_PyRead, positive::Bool)
    reads = [(r, positive)]
    while !isempty(reads)
        next, positive = pop!(reads)
        key = (_py_key(next), positive)
        key in s.seen && continue
        push!(s.seen, key)
        s.reads[] += 1
        found = _PyRead[]
        positive = _py_mark_sums!(found, s, next, positive)
        append!(reads, ((r, positive) for r in found))
    end
end
# Mark those of the sum `r`, and add what its value is computed from to `reads`. Returns
# `positive` for these.
function _py_mark_sums!(reads::Vector{_PyRead}, s::_PySearch, r::_PyRead, positive::Bool)
    n = r.node
    read(node, position = 0) = push!(reads, _PyRead(node, r.scope, r.frame, position))
    if n.kind === :name
        append!(reads, _py_values(s, n, r.scope, r.frame, r.position))
    elseif n.kind === :binary
        # What the exporter's own code computes before its limited functions is in
        # their range: only a parameter that it passes on can lead to a sum.
        s.m.fixed[s.m.blocks[n.id]] && return positive
        if n.name in ("+", "-")
            positive = positive && n.name == "+" && all(a -> _py_nonnegative(s, a, r.scope, 0), n.operands)
            for (k, a) in enumerate(n.operands)
                !positive && !haskey(s.products, a.id) && _py_product(s, _PyRead(a, r.scope, r.frame, 0)) || continue
                # The same sum can be written again, in the check or condition of this one.
                for same in get(s.m.sums, (s.m.blocks[n.id], hash(_py_text(s.m, n))), _PyNode[])
                    s.products[same.operands[k].id] = same.operands[k]
                end
            end
        else
            positive = positive && n.name in ("*", "/")
        end
        foreach(read, n.operands)
    elseif n.kind === :added
        # The product `x` of `x -= y` is marked where it is computed.
        x, y = n.operands
        for value in push!(_py_values(s, x, r.scope, r.frame, 0), _PyRead(y, r.scope, r.frame, 0))
            value.node.kind === :added || value.position != 0 || s.m.fixed[s.m.blocks[value.node.id]] ||
                _py_product(s, value) && (s.products[value.node.id] = value.node)
        end
        positive = false
        foreach(read, n.operands)
    elseif n.kind === :named
        foreach(read, n.operands)
    elseif n.kind === :compared
        # No rounding takes a sum of such numbers to the other side of 0.
        positive = any(a -> a.kind === :literal && tryparse(Float64, a.name) == 0, n.operands)
        foreach(read, n.operands)
    elseif n.kind === :call
        called = _py_library(s, n, r.scope, r.frame)
        (called in _PY_UNREAD || positive && called in _PY_POSITIVE) && return positive
        if called in _PY_FUNCTIONS || called in ("asarray", "astype") && _py_to_integer(s, n)
            positive = false
        elseif occursin(_PY_SUMS, called) && !s.m.fixed[s.m.blocks[n.id]]
            arguments = [a for a in @view(n.operands[2:end]) if a.kind !== :named]
            positive = positive && all(a -> _py_nonnegative(s, a, r.scope, 0), arguments)
            positive || _py_mark_products!(s, r)
        end
        _py_parts!(reads, s, r)
    else
        _py_parts!(reads, s, r)
    end
    positive
end
# Whether a conversion, `jnp.asarray(x, dtype=jnp.int64)` or `x.astype(jnp.int64)`, is one to
# an integer or a `Bool`: it cuts off what is below the next whole number.
_py_to_integer(s::_PySearch, n::_PyNode) =
    any(a -> occursin(r"^(dtype=)?jnp\.(u?int\d*|bool_?)$", _py_text(s.m, a)), @view n.operands[2:end])
# Mark the products that the sum `r` over an array adds, where they are computed.
function _py_mark_products!(s::_PySearch, r::_PyRead)
    reads = _PyRead[]
    _py_parts!(reads, s, r)
    while !isempty(reads)
        next = pop!(reads)
        n, key = next.node, _py_key(next)
        (key in s.added || get(s.isproduct, key, true) === false) && continue
        push!(s.added, key)
        s.reads[] += 1
        if _py_multiplies(s, n)
            s.m.fixed[s.m.blocks[n.id]] || (s.products[n.id] = n)
        else
            _py_product_parts!(reads, s, next)
        end
    end
end
# Add to `reads` what the value of `r` can be, if that can be a product.
function _py_product_parts!(reads::Vector{_PyRead}, s::_PySearch, r::_PyRead)
    n = r.node
    if n.kind === :name
        append!(reads, _py_values(s, n, r.scope, r.frame, r.position))
    elseif n.kind === :named
        push!(reads, _PyRead(only(n.operands), r.scope, r.frame, 0))
    elseif n.kind !== :call || (called = _py_library(s, n, r.scope, r.frame);
                              !(called in _PY_FUNCTIONS || called in _PY_UNREAD || occursin(_PY_SUMS, called)))
        _py_parts!(reads, s, r)
    end
    nothing
end
# Whether the value of `r` can be a product that a sum would be merged with.
function _py_product(s::_PySearch, r::_PyRead)
    asked = _py_key(r)
    haskey(s.isproduct, asked) && return s.isproduct[asked]
    reads, seen = [r], Set{UInt}()
    while !isempty(reads)
        next = pop!(reads)
        n, key = next.node, _py_key(next)
        key in seen && continue
        push!(seen, key)
        s.reads[] += 1
        known = get(s.isproduct, key, nothing)
        known === false && continue
        if known === true || _py_multiplies(s, n)
            return s.isproduct[asked] = true
        end
        _py_product_parts!(reads, s, next)
    end
    for key in seen
        s.isproduct[key] = false
    end
    false
end
_py_multiplies(s::_PySearch, n::_PyNode) =
    n.kind === :binary ? n.name == "*" ? !all(a -> a.kind === :literal, n.operands) :
                         n.name == "**" && _py_whole(n.operands[2]) :
    n.kind === :call && _py_called(s, n) in ("square", "multiply", "outer", "dot", "vdot", "matmul", "tensordot", "einsum")
# Add to `reads` what the value of `r` is made of, if it is neither a name nor computed
# by an operator: parts of a tuple, a result of a function, an array with other indices.
function _py_parts!(reads::Vector{_PyRead}, s::_PySearch, r::_PyRead)
    n = r.node
    read(node, position = 0) = push!(reads, _PyRead(node, r.scope, r.frame, position))
    if n.kind === :either
        read(n.operands[1], r.position)
        read(n.operands[2], r.position)
    elseif n.kind === :tuple
        1 <= r.position <= length(n.operands) ? read(n.operands[r.position]) : foreach(read, n.operands)
    elseif n.kind === :entry
        read(n.operands[1], _py_position(n))
    elseif n.kind === :each || n.kind === :unary && n.name != "not"
        foreach(read, n.operands)
    elseif n.kind === :field
        read(n.operands[1])
    elseif n.kind === :call
        append!(reads, _py_results(s, n, r.scope, r.frame, r.position))
        # A function of the module reads its arguments through its parameters.
        isempty(_py_callees(s, n.operands[1], r.scope, r.frame)) || return nothing
        n.operands[1].kind === :field && read(n.operands[1])
        foreach(read, @view n.operands[2:end])
    end
    nothing
end
# A literal integer, as an exponent.
_py_whole(n::_PyNode) = n.kind === :literal ? tryparse(Int, n.name) !== nothing :
    n.kind === :unary && n.name == "-" && _py_whole(only(n.operands))
# Whether `n` is no negative number however its sums are rounded.
function _py_nonnegative(s::_PySearch, n::_PyNode, scope::Int, depth::Int)
    depth > 6 && return false
    same(a) = _py_nonnegative(s, a, scope, depth + 1)
    n.kind === :literal && return tryparse(Float64, n.name) !== nothing
    if n.kind === :binary
        n.name == "*" && _py_text(s.m, n.operands[1]) == _py_text(s.m, n.operands[2]) && return true
        n.name == "**" && _py_whole(n.operands[2]) &&
            return iseven(parse(Int, replace(_py_text(s.m, n.operands[2]), r"[^\d]" => ""))) || same(n.operands[1])
        return n.name in ("+", "*", "/") && all(same, n.operands)
    end
    if n.kind === :call
        called = _py_library(s, n, scope)
        called in ("square", "abs") || called in _PY_POSITIVE ? (return true) :
            called in ("sum", "cumsum", "mean", "asarray") ? (return length(n.operands) > 1 && same(n.operands[2])) :
            called == "where" && return length(n.operands) == 4 && same(n.operands[3]) && same(n.operands[4])
        return false
    end
    if n.kind === :name
        f = s.m.functions[scope]
        n.name in f.parameters && return false
        values = get(f.values, n.name, Tuple{_PyNode,Int}[])
        return length(values) == 1 && values[1][2] == 0 && same(values[1][1])
    end
    false
end

# `texts` with every product marked that a sum before a limited function reads,
# each as a call of `name`; nothing where there is none.
function _jax_rounded_products(texts::Vector{String}, fixed::Vector{Bool}, name::String)
    any(t -> occursin(" ** ", t) || occursin(r"DomainError|InexactError", t) || any(f -> occursin(f, t), keys(_PY_LIMITED)), texts) ||
        return nothing
    m = _py_read(texts, fixed)
    s = _PySearch(m)
    _py_uses!(s)
    for (call, scope) in m.calls
        length(call.operands) >= 2 || continue
        callee = _py_text(m, call.operands[1])
        operands = [_PyRead(a, scope, nothing, 0) for a in @view call.operands[2:end]]
        if haskey(_PY_LIMITED, callee)
            # A fused multiply-add can turn either exact zero of hypot into a
            # nonzero residual, changing the slope at the origin.
            limited = callee == "_rk_hypot" ? operands : startswith(callee, "jsp.xlog") ? operands[2:end] : operands[1:1]
            foreach(r -> _py_mark!(s, r, _PY_LIMITED[callee]), limited)
        elseif callee == "_rk_check" && length(operands) >= 2 && occursin(r"DomainError|InexactError", _py_text(m, operands[2].node))
            _py_mark!(s, operands[1], false)
        end
        # A function that runs on the other arguments: `jax.lax.map(jnp.log, x)`.
        for passed in operands
            positive = passed.node.kind === :field ? get(_PY_LIMITED, _py_text(m, passed.node), nothing) : nothing
            positive === nothing || foreach(r -> r === passed || _py_mark!(s, r, positive), operands)
        end
    end
    for (power, scope) in m.powers
        _py_whole(power.operands[2]) || _py_mark!(s, _PyRead(power.operands[1], scope, nothing, 0), true)
    end
    isempty(s.products) && return nothing
    # Insert from the end of each block, so earlier positions stay as they are.
    insertions = [Tuple{Int,Int,String}[] for _ in texts]
    for n in values(s.products)
        block = m.blocks[n.id]
        if n.paren == 0
            push!(insertions[block], (n.from, 1, name * "("), (n.to + 1, 0, ")"))
        else
            push!(insertions[block], (n.paren, 1, name))
        end
    end
    map(texts, insertions) do text, added
        isempty(added) && return text
        out, copied = IOBuffer(), 1
        for (at, _, inserted) in sort!(added)
            at > copied && write(out, codeunits(text)[copied:at-1])
            write(out, inserted)
            copied = at
        end
        write(out, codeunits(text)[copied:end])
        String(take!(out))
    end
end

# Mark them in the finished module, whose helpers have their final text by now.
function _jax_round_products!(mod, bodies::Vector{String})
    helpers = length(mod.helpers)
    fixed = Bool[any(d -> haskey(mod.helper_names, (:helper, String(d[1]))), eachmatch(_PY_DEFINITION, text)) for text in mod.helpers]
    marked = _jax_rounded_products(String[mod.helpers; bodies], append!(fixed, fill(false, length(bodies))), "_rk_rounded")
    marked === nothing && return nothing
    copyto!(mod.helpers, 1, marked, 1, helpers)
    copyto!(bodies, 1, marked, helpers + 1, length(bodies))
    _jax_module_helper!(mod, "_rk_rounded", _JAX_ROUNDED)
    nothing
end
