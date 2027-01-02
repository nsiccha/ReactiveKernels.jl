# A call can make an array and fill it in the same expression. Keep those two parts together:
# the call takes the size or the original data, and no other reader can see the destination.
# The step still uses the author's size. In particular mul! checks it, copyto! can leave a tail,
# and map! stops at the end of the shorter vector.
ReactiveKernels.@traceable product_into_zeros(n, A, x) = put_product!(zeros(n), A, x)
ReactiveKernels.@traceable copied_into_zeros(n, x) = put_copy!(zeros(n), x)
ReactiveKernels.@traceable squares_into_zeros(n, x) = put_squares!(zeros(n), x)
ReactiveKernels.@traceable added_to_copy(a, x, y) = add_scaled_vector!(zeros(eltype(y), length(y)), a, x, y)
ReactiveKernels.@traceable scaled_on_left(a, x) = scale_left!(zeros(eltype(x), length(x)), a, x)
ReactiveKernels.@traceable scaled_on_right(x, a) = scale_right!(zeros(eltype(x), length(x)), x, a)
ReactiveKernels.@traceable probabilities(x) = put_probabilities!(zeros(eltype(x), length(x)), x)
ReactiveKernels.@traceable rotated(x, k) = put_rotation!(zeros(eltype(x), length(x)), x, k)

put_product!(out, A, x) = mul!(out, A, x)
put_copy!(out, x) = copyto!(out, x)
put_squares!(out, x) = map!(abs2, out, x)
# Neither copy nor the scale is a broadcast. A method for identity. or *. need never run here.
add_scaled_vector!(out, a, x, y) = LinearAlgebra.axpy!(a, x, copy_entries!(out, y))
scale_left!(out, a, x) = LinearAlgebra.lmul!(a, copy_entries!(out, x))
scale_right!(out, x, a) = LinearAlgebra.rmul!(copy_entries!(out, x), a)
put_probabilities!(out, x) = softmax!(out, x)
put_rotation!(out, x, k) = circshift!(out, x, (k,))
writes_first!(put_product!, put_copy!, put_squares!, add_scaled_vector!, put_probabilities!, put_rotation!)
keep_nothing!(put_product!, put_copy!, put_squares!, add_scaled_vector!, put_probabilities!, put_rotation!)
writes_first!(scale_left!, scale_right!)
keep_nothing!(scale_left!, scale_right!)

# For a cotangent that is one number, the size of the result still tells how many entries moved.
function add_prefix!(out, c, n)
    for i in 1:min(n, length(out))
        out[i] += entry_of(c, i)
    end
    out
end
function add_squares_prefix!(out, c, n, x)
    for i in 1:min(n, length(out))
        out[i] += (2 * x[i]) * entry_of(c, i)
    end
    out
end
writes_first!(add_prefix!, add_squares_prefix!)

function array_rule!(w::Sweep, ::typeof(product_into_zeros), s::Statement, c)
    array_rule!(w, *, Statement(s.name, *, GlobalRef(Base, :*), s.args[2:3], false), c)
end
array_rule!(w::Sweep, ::typeof(copied_into_zeros), s::Statement, c) =
    give_update!(w, s.args[2], add_prefix!, c, s.args[1])
array_rule!(w::Sweep, ::typeof(squares_into_zeros), s::Statement, c) =
    give_update!(w, s.args[2], add_squares_prefix!, c, s.args[1], s.args[2])
array_rule!(w::Sweep, ::Union{typeof(scaled_on_left),typeof(scaled_on_right)}, s::Statement, c) =
    entry_rule!(w, Statement(s.name, *, GlobalRef(Base, :*), s.args, true), c)
function array_rule!(w::Sweep, ::typeof(added_to_copy), s::Statement, c)
    b = w.b
    a, x, y = s.args
    T = eltype(b.types[s.name])
    is_active(b, a) && give!(w, a, summed!(b, T, times!(b, T, c, x)))
    is_active(b, x) && give!(w, x, times!(b, T, c, a))
    give!(w, y, c)
end
function array_rule!(w::Sweep, ::typeof(probabilities), s::Statement, c)
    b, p = w.b, s.name
    T = eltype(b.types[p])
    mean = summed!(b, T, times!(b, T, c, p))
    give!(w, only(s.args), times!(b, T, over_entries!(b, -, c, mean), p))
end
# Reduce the shift before negating it: -typemin(Int) would give the same shift again.
reverse_shift(k, n) = iszero(n) ? 0 : -mod(k, n)
function array_rule!(w::Sweep, ::typeof(rotated), s::Statement, c)
    b = w.b
    x, k = s.args
    give!(w, x, is_number(atom_type(b, c)) ? c : write!(b, rotated, c, write!(b, reverse_shift, k, write!(b, length, x))))
end

const SCALE_LEFT = LinearAlgebra.lmul!
const SCALE_RIGHT = LinearAlgebra.rmul!
const ADD_SCALED = LinearAlgebra.axpy!
writes_fresh(f) = f === softmax || f === circshift || f === mul! || f === copyto! || f === map! || f === fill! ||
    f === SCALE_LEFT || f === SCALE_RIGHT || f === ADD_SCALED || f === append! || f === push! || f === clamp!

# Both the syntax and the step must name this constructor. A local alias, even for an
# array just made with copy, would keep the old value after a write expressed this way.
function direct_destination(b, s, ex, a, make)
    d = a isa Symbol ? get(b.definitions, a, nothing) : nothing
    d isa Statement && !d.dotted && d.f === make && does_as_named(b, d) || return nothing
    if make === Base.vect
        Meta.isexpr(ex, :vect, 1) || return nothing
    else
        Meta.isexpr(ex, :call, 2) || return nothing
        head = first(ex.args)
        head isa Symbol && haskey(s.names, head) && return nothing
        is_call_of(s.mod, ex, make) || return nothing
    end
    length(d.args) == 1 ? only(d.args) : nothing
end

function check_vector_storage(b::Builder, V)
    refuse_own_entries(b, V, "for the destination")
    refuse_an_own_method(b, zeros, Any[Type{eltype(V)}, Int])
    refuse_an_own_method(b, fill!, Any[V, eltype(V)])
end

# The step is one of this package's, so it does not say which type Julia has for the array.
# The author's call does, and that has to stand at the step: `checked!` gives a name that asks it.
function filled!(b::Builder, f, args, step, operands...)
    value = write!(b, step, operands...)
    keep_maker!(b, value, MadeBy(f, copy(args), false))
    value
end

function on_fresh_array!(b::Builder, s::Scope, f, text, args)
    any(a -> a isa Union{Column,Each,Parts,LawMethod} || never(b, a), args) && return nothing
    types = Type[atom_type(b, a) for a in args]
    does_as_named(b, f, types...) || return nothing
    all(i -> julias_type(b, args[i]) === types[i], eachindex(args)) || return nothing
    if f === softmax || f === circshift
        length(args) == (f === softmax ? 1 : 2) || return nothing
        x, V = args[1], types[1]
        is_active(b, x) && V <: Vector{<:LinearAlgebra.BlasReal} || return nothing
        check_vector_storage(b, V)
        refuse_an_own_method(b, similar, Any[V])
        if f === circshift
            types[2] === Int || return nothing
            refuse_an_own_method(b, circshift!, Any[V, V, Tuple{Int}])
            refuse_an_own_method(b, circshift, Any[V, Tuple{Int}])
            return filled!(b, f, args, rotated, x, args[2])
        end
        refuse_an_own_method(b, similar, Any[V, Type{eltype(V)}])
        refuse_an_own_method(b, softmax!, Any[V, V])
        refuse_an_own_method(b, map!, Any[Function, V, V])
        refuse_an_own_method(b, SCALE_LEFT, Any[eltype(V), V])
        for g in (maximum, sum)
            refuse_an_own_method(b, g, Any[V])
            refuse_an_own_way(b, g, typeof(identity), Any[V])
        end
        return filled!(b, f, args, probabilities, x)
    end

    length(args) == (f in (mul!, map!, ADD_SCALED, clamp!) ? 3 : 2) || return nothing
    k = f === ADD_SCALED ? 3 : f in (SCALE_LEFT, map!) ? 2 : 1
    V = types[k]
    V <: Vector{<:LinearAlgebra.BlasReal} || return nothing
    make = f in (push!, append!) ? Base.vect : f in (mul!, copyto!, fill!, map!) ? zeros : copy
    seed = direct_destination(b, s, text[k], args[k], make)
    seed === nothing && return nothing
    make === Base.vect ? refuse_own_entries(b, V, "for the destination") : check_vector_storage(b, V)
    refuse_an_own_way(b, f, typeof(identity), types)
    if make === zeros
        V === Vector{Float64} && atom_type(b, seed) === Int || return nothing
        if f === mul!
            types[2] === Matrix{Float64} && types[3] === V || return nothing
            refuse_an_own_method(b, mul!, Any[types..., Bool, Bool])
            value = filled!(b, f, args, product_into_zeros, seed, args[2], args[3])
        elseif f === copyto!
            types[2] === V || return nothing
            refuse_an_own_method(b, copyto!, Any[V, Int, V, Int, Int])
            value = filled!(b, f, args, copied_into_zeros, seed, args[2])
        elseif f === map!
            types[1] === typeof(abs2) && types[3] === V || return nothing
            value = filled!(b, f, args, squares_into_zeros, seed, args[3])
        else
            types[2] === Float64 || return nothing
            value = write_instead!(b, fill, args[2], seed)
        end
        # The size checks belong to the forward call even if only its slope was requested.
        return checked!(b, value, value)
    elseif make === Base.vect
        atom_type(b, seed) === eltype(V) && types[2] === (f === push! ? eltype(V) : V) || return nothing
        return write_instead!(b, vcat, args...)
    end
    atom_type(b, seed) === V || return nothing
    if f === ADD_SCALED
        types[1] === eltype(V) && types[2] === V || return nothing
        value = filled!(b, f, args, added_to_copy, args[1], args[2], seed)
        return checked!(b, value, value)
    elseif f === clamp!
        refuse("`clamp!` on a copy needs a slope for `clamp` at each entry")
    end
    types[3-k] === eltype(V) || return nothing
    f === SCALE_LEFT ? filled!(b, f, args, scaled_on_left, args[1], seed) : filled!(b, f, args, scaled_on_right, seed, args[2])
end
