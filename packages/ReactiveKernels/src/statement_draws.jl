# A kernel draws its random numbers from a key and a counter (`random.jl`). A statement
# that draws from one of Julia's generators is refused where it is written. A value of
# a graph is computed once and shared: in
#
#     cells = plate(xs) do x
#         e = randn()
#         x + e
#     end
#
# `e` reads nothing of its cell, so every cell would get one number. With bound data
# every later call would too, and so would two calls of one child kernel.
#
# A statement may draw from a generator that it makes itself from a seed, as in
# `randn(Xoshiro(seed), n)`: the same inputs then give the same numbers. A draw inside
# a function that the statement calls is not found.

const _DRAWS = (rand, randn, Random.randexp, Random.rand!, Random.randn!, Random.randexp!,
    Random.bitrand, Random.randstring, Random.randsubseq, Random.randsubseq!, Random.shuffle,
    Random.shuffle!, Random.randperm, Random.randperm!, Random.randcycle, Random.randcycle!)
const _DRAW_NAMES = map(nameof, _DRAWS)

function _check_statement_draws(statement, body, mod, names)
    draw = _find_draw(body, mod, names, Set{Symbol}())
    draw === nothing && return nothing
    throw(ArgumentError(string(
        "@kernel: `", _kernel_shown_statement(draw), "` in `", _kernel_shown_statement(statement),
        "` draws from one of Julia's random generators. The statements of a kernel are pure: a value is ",
        "computed once and shared, so all cells of a plate, or all calls with bound data, could get the same ",
        "number. Take a key as an input and use `random_normal(key, i)`, `random_uniform(key, i)` or ",
        "`random_index(key, i, n)` with a counter `i` for each draw. A generator that the statement makes ",
        "from a seed is accepted, as in `randn(Xoshiro(seed), n)`.")))
end

# The first call in `ex` that draws from a generator the statement did not make, or
# `nothing`. `names` are values of the kernel, `own` the generators the statement made.
function _find_draw(ex, mod, names, own::Set{Symbol})
    ex isa Expr || return nothing
    head, args = ex.head::Symbol, ex.args::Vector{Any}
    head in (:quote, :inert) && return nothing
    place = get(args, 1, nothing)
    if head === :(=) && place isa Symbol
        _makes_generator(args[2], mod, own) ? push!(own, place) : delete!(own, place)
    elseif head === :call || head === :. && Meta.isexpr(args[end], :tuple)
        positional = Any[]
        for a in (head === :call ? args[2:end] : (args[end]::Expr).args::Vector{Any})
            Meta.isexpr(a, (:kw, :parameters)) || push!(positional, a)
        end
        _is_draw(args[1], mod, names) &&
            (isempty(positional) || !_makes_generator(positional[1], mod, own)) && return ex
        # `map(randn, sizes)`
        _any_of(a -> _is_draw(a, mod, names), positional) && return ex
    end
    for a in args
        draw = _find_draw(a, mod, names, own)
        draw === nothing || return draw
    end
    nothing
end
function _is_draw(f, mod, names)
    name = _called_name(f)
    name isa Symbol && _symbol_in(name, _DRAW_NAMES) && !(name in names) || return false
    g = _written_callee(mod, f)
    _any_of(draw -> draw === g, _DRAWS)
end
function _makes_generator(ex, mod, own)
    ex isa Symbol && return ex in own
    Meta.isexpr(ex, :call) && _positional_count(ex) >= 1 || return false
    T = _written_callee(mod, ex.args[1])
    T isa Type && T <: Random.AbstractRNG
end
