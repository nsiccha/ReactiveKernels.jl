# Inputs that share memory and reach a gradient whose density uses a derivative rule.

# A method loads each input on its own, so two that share memory would be two arrays for a density
# that runs with Julia's own, and one that asks would silently get another value and gradient. Such
# a call is refused before the first step. An input reaches an argument if an assignment or a call
# leads there, in any branch or pass: what a call returns can be an array that it was given.
function _sharing_checks(p, updated)
    checks = Any[]
    calls, reaching = _reaching(p, updated, _can_be_gradient)
    one_array(n) = type_of(p, n) <: AbstractArray{<:Number}
    input(i) = Expr(:call, GlobalRef(Core, :getfield), :inputs, i)
    for s in calls
        f, reach = Expr(:ref, :callees, findfirst(c -> c === s.callee, callees(p))), [reaching(s, a) for a in eachindex(s.inputs)]
        for (a, from) in enumerate(reach), i in from
            push!(checks, Expr(:call, _own(:_check_held), f, input(i), a == 1))
            for b in a:length(reach), j in reach[b]
                # One array alone, as an argument or as an input, has no other one in it.
                a == b && one_array(s.inputs[a]) || i == j && one_array(p.inputs[i]) ||
                    push!(checks, Expr(:call, _own(:_check_apart), f, input(i), input(j), a == 1, i == j))
            end
        end
    end
    unique!(checks)
end
# The calls of some callees, and the positions of the inputs that can reach argument `a` of one.
function _reaching(p, updated, wanted = Returns(true); counts = _holds_array)
    calls = Call[]
    sources = _sources(s -> wanted(s.callee) && push!(calls, s), p)
    filter!(((n, _),) -> counts(type_of(p, n)), sources)
    one_array(n) = type_of(p, n) <: AbstractArray{<:Number}
    function reaching(s, a)
        n = s.inputs[a]
        # A mapped call copies each slice of such an array, as it does in Julia.
        counts(type_of(p, n)) && !(_takes_slice(s.callee, a) && one_array(n)) || return Int[]
        names = Set{Symbol}((n,))
        _follow_sources!(p, names, sources)
        findall(m -> m in names && !(m in updated) && counts(type_of(p, m)), collect(p.inputs))
    end
    calls, reaching
end
# What an `External` stands for is known only when the procedure is prepared.
_can_be_gradient(c) = c isa Mapped ? _can_be_gradient(c.callee) : c isa External || c isa FunctionCallee && c.f isa DeviceGradient
_takes_slice(c, a) = c isa Mapped && (c.mapped[a] || _takes_slice(c.callee, a))

@inline _rule_arrays(f) = nothing
@inline _rule_arrays(f::MappedFunction) = _rule_arrays(f.f)
@inline _rule_arrays(f::DeviceGradient{<:OnJulias}) = f.density.rule_arrays
# Each array of an input, and whether it stays the caller's own.
@inline _input_arrays(x) = ()
@inline _input_arrays(x::AbstractArray) = ((x, false),)
@inline _input_arrays(x::Union{Whole,Shared}) = ((x.array, x isa Shared),)
@inline _input_arrays(x::Several) = foldl((xs, ys) -> (xs..., ys...), map(_input_arrays, Tuple(x)); init = ())
_one_memory(x, y) = _any_storage_shared(x, y) || _overlap(x, y)
_meets_one(x, same_type) = any(y -> _one_memory(x, y), same_type)
# `Shared` arrays and those that the density holds stay one array. The active one is always another.
@inline function _check_held(f, x, active)
    held = _rule_arrays(f)
    held === nothing && return
    any(((a, own),) -> (active || !own) && any(same_type -> _meets_one(a, same_type)::Bool, held), _input_arrays(x)) && _share_memory()
    nothing
end
@inline function _check_apart(f, x, y, active, same)
    _rule_arrays(f) === nothing && return
    for (i, (a, own)) in enumerate(_input_arrays(x)), (j, (b, own_too)) in enumerate(_input_arrays(y))
        same && i >= j || !active && own && own_too || _one_memory(a, b) && _share_memory()
    end
end
@noinline _share_memory() = throw(ProcedureError("two arrays that can reach a gradient with a derivative rule share memory: inputs of the method, or one of them and an array that " *
    "the density holds or names. The method copies its inputs one by one, so the density would get separate arrays. Pass constants that share memory as `Shared`, " *
    "or give a separate `copy`, as always for the array that the derivative is taken in"))

# A constant that the density gets twice stays one array. Empty ones look alike here, so they are made anew.
# Two that a step put in one place, as a `reshape` does, would be two arrays: such a call is refused here.
@inline function _given_constants(d::OnJulias, q, constants)
    d.rule_arrays === nothing && return _given_once(constants, (), (), false)
    any(x -> _in_one_place(x, q), constants) && _share_memory()
    _given_once(constants, (), (), true)
end
@inline _constant_of_julia(x) = _without_one_of_a_slot(_given_to_julia(x))
@inline _given_once(::Tuple{}, seen, made, with_a_rule) = made
@inline _given_once(xs, seen, made, with_a_rule) =
    _given_once(Base.tail(xs), (seen..., first(xs)), (made..., _given_before(first(xs), seen, made, with_a_rule)), with_a_rule)
@inline _given_before(x, ::Tuple{}, made, with_a_rule) = _constant_of_julia(x)
@inline _given_before(x, seen, made, with_a_rule) = _is_same(x, first(seen)) ? first(made) :
    (with_a_rule && _in_one_place(x, first(seen)) && _share_memory(); _given_before(x, Base.tail(seen), Base.tail(made), with_a_rule))
@inline _is_same(x, y) = x isa Union{AbstractArray,Several} && x === y && !isempty(x)
@inline _in_one_place(x, y) = false
@inline _in_one_place(x::ArenaArray{T}, y::ArenaArray{T}) where {T} = !isempty(x) && !isempty(y) && _overlap(x, y)
