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
Whether Julia multiplies the number of `s * M * x` into the vector first, and not into `M * x`.
`turned` where `M` is a transposed matrix. `x' * M * s` is `(M' * x * s)'` to Julia, so a row is the
vector of the matrix turned the other way. One of the three factors has a floating point.
"""
function number_meets_the_vector(number, matrix, vector, turned)
    turned || return true
    VERSION < v"1.14-" && return false
    # Since 1.14 the sums over the columns have the type of the whole product, as they have where a
    # number that widens them came first.
    sums = Base.promote_op(LinearAlgebra.matprod, eltype(matrix), eltype(vector))
    Base.promote_op(*, sums, number) !== sums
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
        # One number, one matrix, and a vector or a row.
        if kinds in ("nmv", "ntv", "nrm", "nrt", "mvn", "tvn", "rmn", "rtn")
            first_one = kinds[1] == 'n'
            number, left, right = first_one ? (x, y, z) : (z, x, y)
            N, L, R = first_one ? types : (types[3], types[1], types[2])
            row = kinds[first_one ? 2 : 1] == 'r'
            matrix, vector, turned = row ? (R, L, !('t' in kinds)) : (L, R, 't' in kinds)
            number_meets_the_vector(N, matrix, vector, turned) ||
                return first_one ? times(number, times(left, right)) : times(times(left, right), number)
            return row ? times(times(number, left), right) : times(left, scaled(number, right))
        end
        occursin(r"^(rvn|vrn|nvr|rmv|r[mt][mt])$", kinds) && return times(times(x, y), z)
        occursin(r"^(nrv|[mt][mt]v|rtv|vr[mt])$", kinds) && return times(x, times(y, z))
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
