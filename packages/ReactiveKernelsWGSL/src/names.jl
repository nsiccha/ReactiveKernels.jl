# A step of the shader's code as its author would write it: by the names of the
# kernel's inputs and values, with the functions of `storage.jl` as one call.

struct Names
    item::Item
    # Every value that some assignment gives a variable.
    given::Dict{Symbol,Vector{Any}}
    inputs::Dict{Symbol,Any}
end
# Stands for a value that has no name, such as one that a loop carries along.
const _UNNAMED = :unnamed__
function Names(item::Item, uniforms::Uniforms)
    given, inputs = Dict{Symbol,Vector{Any}}(), Dict{Symbol,Any}()
    for block in item.blocks, s in block.code
        s.target === nothing || push!(get!(() -> Any[], given, s.target), get(item.was, s.value, s.value))
    end
    for (n, origin) in zip(uniforms.names, uniforms.origins)
        first(origin) in ("value", "at", "size") && (inputs[Symbol("u.", n)] = (first(origin), _path(origin[2])))
    end
    Names(item, given, inputs)
end
# `rates.ka` and `ends[1]` of the keys `"rates.ka"` and `"ends.1"`, and `cells` of
# `"cells entries"`, those of a list of vectors.
_path(key) = foldl(split(first(split(key, ' ')), '.')[2:end]; init = Symbol(first(split(key, ('.', ' '))))) do x, part
    k = tryparse(Int, part)
    k === nothing ? Expr(:., x, QuoteNode(Symbol(part))) : Expr(:ref, x, k)
end

# The calls that a statement was put in place from, the innermost first.
struct Origin
    name::String
    file::String
    line::Int
end
_method_name(m) = string(m isa Core.MethodInstance ? _method_name(m.def) : m isa Method ? m.name : m)
_origin(m, file, line) = Origin(lstrip(_method_name(m), '#'), string(file), Int(line))
@static if VERSION < v"1.12"
    function _origins(code::Core.CodeInfo, i::Int)
        out, at = Origin[], i == 0 ? 0 : Int(code.codelocs[i])
        while at != 0
            node = code.linetable[at]::Core.LineInfoNode
            push!(out, _origin(node.method, node.file, node.line))
            at = Int(node.inlined_at)
        end
        out
    end
else
    _origins(code::Core.CodeInfo, i::Int) = i == 0 ? Origin[] :
        Origin[_origin(n.method, n.file, n.line) for n in reverse!(Base.IRShow.buildLineInfoNode(code.debuginfo, :item, i))]
end
_origins(names::Names, x::Symbol) = _origins(names.item.code, get(names.item.from, x, 0))

# The kernel's value whose code a statement is part of. A generated kernel has it
# as the name of a file, `rk:value`.
function _value_name(origins)
    k = findfirst(o -> startswith(o.file, "rk:") && !startswith(o.file, "rk:("), origins)
    k === nothing ? nothing : Symbol(chop(origins[k].file; head = 3, tail = 0))
end
# The function of `storage.jl` or `pairs.jl` that a statement is part of, and the calls
# around it.
const _FUNCTION_FILES = (joinpath(@__DIR__, "storage.jl"), joinpath(@__DIR__, "pairs.jl"))
const _NO_FUNCTIONS = ("item", "_get", "_set!", "_nothing_in", "_count", "_count!")
function _function_of(origins)
    k = findlast(o -> any(f -> basename(o.file) == basename(f) && dirname(o.file) == dirname(f), _FUNCTION_FILES) && !(o.name in _NO_FUNCTIONS), origins)
    k === nothing ? nothing : (Symbol(origins[k].name), origins[k+1:end])
end
# Whether a file is ReactiveKernels' own, or of the package that runs the functions it
# generates. A file beside the sources, such as a test or an example, is its author's.
_is_ours(file) = any(m -> any(d -> startswith(file, joinpath(pkgdir(m), d, "")), ("src", "ext")), (ReactiveKernels, @__MODULE__, ReactiveKernels.RuntimeGeneratedFunctions))
# Whether it is an author's: neither ours nor Julia's.
_is_authors(file) = (isabspath(file) || startswith(file, "REPL[")) && !_is_ours(file) && !startswith(file, Sys.STDLIB)
# Where the author wrote it: the innermost line of such a file.
function _author_line(origins)
    k = findfirst(o -> _is_authors(o.file), origins)
    k === nothing ? nothing : origins[k]
end

# The operand `x` of a statement with the origins `within`.
_named(names::Names, x::Number, within, depth) = x isa AbstractFloat && isinteger(x) && abs(x) < 1e6 ? Int(x) : x
function _named(names::Names, x::Symbol, within, depth)
    haskey(names.inputs, x) && return last(names.inputs[x])
    given = get(names.given, x, ())
    if length(given) == 1 && only(given) isa Expr && only(given).args[1] === :load
        return _entry_name(names, only(given), within)
    end
    origins = _origins(names, x)
    value = _value_name(origins)
    value === nothing || value === _value_name(within) || return value
    called = _function_of(origins)
    called === nothing || called == _function_of(within) || return _call_name(names, x, called, depth)
    depth > 0 && !isempty(given) || return _UNNAMED
    length(given) == 1 && return _named(names, only(given), origins, depth)
    # Where every way in gives it the same, such as `times[k]` in each pass of a loop.
    # A read outside the array gives 0, and the item has then failed.
    found = unique(Any[_named(names, y, origins, depth - 1) for y in given])
    others = filter(y -> y !== 0, found)
    length(others) == 1 && (length(found) == 1 || _is_entry(only(others))) ? only(others) : _UNNAMED
end
_is_entry(x) = Meta.isexpr(x, :ref) && last(x.args) === _UNNAMED
const _WRITTEN = Dict{Symbol,Symbol}(:neg => :-, :is_nan => :isnan, :is_inf => :isinf, :pow => :^, :% => :rem)
function _named(names::Names, x::Expr, within, depth)
    op, a = x.args[1], x.args[2:end]
    op === :load && return _entry_name(names, x, within)
    op === :counter && return _UNNAMED
    inner(y) = _named(names, y, within, depth - 1)
    op in (:to, :bits) && return inner(a[2])
    op in (:kept, :taken, :single, :paired, :drawn) && return inner(a[1])
    op === :select && return Expr(:call, :ifelse, inner(a[3]), inner(a[2]), inner(a[1]))
    Expr(:call, get(_WRITTEN, op, op), map(inner, a)...)
end
# `times[_]`: an entry of an input, or of an array that is a value of the kernel.
function _entry_name(names::Names, load, within)
    (region, _, _), at = load.args[2:end]
    entry(name) = Expr(:ref, name, _UNNAMED)
    if region === :inputs
        n = _find(n -> haskey(names.inputs, n) && first(names.inputs[n]) == "at", at)
        n === nothing && return _UNNAMED
        path = last(names.inputs[n])
        return any(((kind, p),) -> kind == "size" && p == path, values(names.inputs)) ? entry(path) : path
    end
    value = _array_name(names, at, _value_name(within), Set{Symbol}())
    value === nothing ? _UNNAMED : entry(value)
end
# The kernel's value, other than `within`, whose array has its place in `x`.
function _array_name(names::Names, x, within, seen)
    x isa Expr && return _first_of(y -> _array_name(names, y, within, seen), x.args[2:end])
    x isa Symbol && !(x in seen) && _from_storage(names, x) || return nothing
    push!(seen, x)
    value = _value_name(_origins(names, x))
    value === nothing || value === within || return value
    _first_of(y -> _array_name(names, y, within, seen), names.given[x])
end
function _first_of(f, xs)
    for x in xs
        y = f(x)
        y === nothing || return y
    end
end
_find(f, x) = x isa Symbol ? (f(x) ? x : nothing) : x isa Expr ? _first_of(y -> _find(f, y), x.args[2:end]) : nothing
# Whether `x` is the place of an array in the item's storage: it is counted from
# how much of that was in use.
function _from_storage(names::Names, x::Symbol, seen = Set{Symbol}())
    x in seen && return false
    push!(seen, x)
    any(v -> _counts(names, v, seen), get(names.given, x, ()))
end
_counts(names, x, seen) = x isa Symbol ? _from_storage(names, x, seen) :
    x isa Expr && (x.args[1] === :counter || x.args[1] in (:+, :-, :*, :select) && any(y -> _counts(names, y, seen), x.args[2:end]))
# The call of `log`, `max` or another function that gave `x`: its operands are what
# the statements of the function read from outside it.
function _call_name(names::Names, x::Symbol, called, depth)
    depth > 0 || return _UNNAMED
    operands, seen = Any[], Set{Symbol}()
    function walk(y)
        if y isa Expr
            y.args[1] === :load || foreach(walk, y.args[2:end])
        elseif y isa Symbol && !(y in seen)
            push!(seen, y)
            if haskey(names.given, y) && _function_of(_origins(names, y)) == called
                foreach(walk, names.given[y])
            else
                name = _named(names, y, called[2], depth - 1)
                name in operands || push!(operands, name)
            end
        elseif first(called) in (:max, :min) && y isa Number && length(operands) < 2
            name = _named(names, y, called[2], depth)
            name in operands || push!(operands, name)
        end
    end
    walk(x)
    first(called) in (:^, :atan, :hypot, :rem, :max, :min) && length(operands) == 1 && push!(operands, _UNNAMED)
    Expr(:call, first(called), operands...)
end

# A step as text of at most some 70 letters, the kernel's value it is part of, and
# the author's line.
function step_name(names::Names, target, x)
    origins = target === nothing ? Origin[] : _origins(names, target)
    called = _function_of(origins)
    text = ""
    for depth in 6:-1:1
        code = called === nothing ? _named(names, x, origins, depth) : _call_name(names, target, called, depth)
        text = replace(string(code), string(_UNNAMED) => "…")
        length(text) <= 70 && break
    end
    text, _value_name(origins), _author_line(origins)
end
