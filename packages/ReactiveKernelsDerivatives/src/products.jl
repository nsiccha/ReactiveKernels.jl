# Products of three and more factors, where the order of the pairs shows in the value.

# A product of two arrays of whole numbers stays in their type and wraps around: `X * c` of
# `UInt8`s can be 47 for 303. Where every pair has a floating-point factor in any order, the
# order changes the last digit alone, and speed chooses it.
is_whole(T) = (is_array(T) ? eltype(T) : T) <: Integer
"Whether some order multiplies two factors of whole numbers: two neighbours, or a number, which Julia moves, and any other."
function can_meet(types)
    whole = findall(is_whole, types)
    length(whole) > 1 && (any(k -> is_number(types[k]), whole) || any(k -> k + 1 in whole, whole))
end

"A letter for what a factor is to Julia's `*`: a number, a vector, a row, a matrix, a transposed (`t`) matrix, or another array."
function factor_kind(T)
    is_number(T) && return 'n'
    T <: StridedVector && return 'v'
    T <: StridedMatrix && return 'm'
    turned = T <: Union{LinearAlgebra.Adjoint,LinearAlgebra.Transpose} ? fieldtype(T, :parent) : Any
    turned <: StridedVector ? 'r' : turned <: StridedMatrix ? 't' : 'o'
end

"""
`*(args...)` in the order in which Julia takes the pairs, where two factors of whole numbers can
meet. `nothing` for other factors. `LinearAlgebra` has a method for each form of three and
four factors that is not taken from the left (`matmul.jl`).
"""
function in_julias_order!(b::Builder, ref, args)
    types = Type[atom_type(b, a) for a in args]
    any(is_array, types) && can_meet(types) || return nothing
    times(xs...) = apply!(b, *, ref, Any[xs...], false)
    # A number times an array, entry by entry.
    scaled(k, x) = apply!(b, *, ref, Any[k, x], true)
    # `*(a, b, c, more...)` of `Base`.
    Base._which(Tuple{typeof(*),types...}).method.isva && return foldl(times, args)
    kinds = String(map(factor_kind, types))
    if length(args) == 3
        x, y, z = args
        # Julia multiplies the number into the vector. Up to 1.13 it goes into the result where the matrix is a transposed one.
        VERSION >= v"1.14-" && kinds in ("ntv", "tvn") && (kinds = replace(kinds, 't' => 'm'))
        kinds == "nmv" && return times(y, scaled(x, z))
        kinds == "mvn" && return times(x, scaled(z, y))
        kinds == "rtn" && return times(times(z, x), y)
        occursin(r"^(tvn|rvn|vrn|nvr|rmv|r[mt][mt]|rmn|nrt)$", kinds) && return times(times(x, y), z)
        occursin(r"^(ntv|nrv|[mt][mt]v|rtv|vr[mt]|nrm)$", kinds) && return times(x, times(y, z))
    elseif length(args) == 4
        x, y, z, w = args
        occursin(r"^(nn[rmt]v|r[mt][mt][mtn])$", kinds) && return times(times(x, y), z, w)
        occursin(r"^(n[mt][mt]v|[rmt]vnn|r[mt]nn|[rmt][mt][mt]v)$", kinds) && return times(x, y, times(z, w))
        occursin(r"^(nr[mt]v|[mt][mt]vn)$", kinds) && return times(x, times(y, z, w))
        occursin(r"^(nr[mt][mt]|r[mt]vn)$", kinds) && return times(times(x, y, z), w)
    end
    refuse("a product of ", length(args), " factors, of which two or more hold whole numbers, is taken only where Julia's order is fixed. ",
        "Write the brackets, as in `A * (B * x)`: such a product can leave the range of its type")
end

"`dot(x, A, y)`, where `A` and another operand hold whole numbers: Julia sums over the columns of `A`, or of what `A` is the transposed of."
function dot_in_julias_order!(b::Builder, args)
    types = Type[atom_type(b, a) for a in args]
    x, A, y = args
    is_whole(types[2]) && (is_whole(types[1]) || is_whole(types[3])) || return nothing
    kinds = String(map(factor_kind, types))
    kinds == "vtv" && return write_instead!(b, dot, x, write_instead!(b, *, A, y))
    kinds == "vmv" || refuse("`dot` of three operands, of which two or more hold whole numbers, for these arrays. Write the brackets, as in `dot(x, A * y)`")
    refuse_an_own_method(b, *, Any[Base.promote_op(adjoint, types[2]), types[1]])
    write_instead!(b, dot, write!(b, transposed_times, A, x), y)
end
