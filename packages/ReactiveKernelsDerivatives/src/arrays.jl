# What a generated kernel calls beside the functions its author called. These
# are plain Julia on purpose: a printer translates them like any other helper.

# `x'` of a vector `x`.
const RowVector{T} = Union{Adjoint{T,<:AbstractVector{T}},Transpose{T,<:AbstractVector{T}}}

# A number of the kind of `like`. Broadcast over an array, it gives an array of
# the size of `like` filled with `value`.
@inline of_kind(like::T, value) where {T<:Number} = convert(T, value)::T

# Add to one entry, or to the entries at `index` in turn. `out` is an array the
# calling expression has just made, so nobody else sees it change. An index may
# occur more than once: its cotangents add up.
@inline function add_at!(out::AbstractVector, value::Number, index::Integer)
    out[index] += value
    out
end
@inline function add_at!(out::AbstractMatrix, value::Number, i::Integer, j::Integer)
    out[i, j] += value
    out
end
function add_at!(out::AbstractVector, values::AbstractVecOrMat, index::AbstractVecOrMat{<:Integer})
    for k in 1:length(index)
        out[index[k]] += values[k]
    end
    out
end
# A range names each entry once and in a row: its two ends are checked, once.
function add_at!(out::AbstractVector, values::AbstractVector, index::AbstractUnitRange{<:Integer})
    n, before = length(index), first(index) - 1
    n == 0 || (out[before+1]; out[before+n]; values[1]; values[n])
    @inbounds for k in 1:n
        out[before+k] += values[k]
    end
    out
end
function add_at!(out::AbstractVector, value::Number, index::AbstractVecOrMat{<:Integer})
    for k in 1:length(index)
        out[index[k]] += value
    end
    out
end
# The entries of a part that is read at `Base.IdentityUnitRange(2:3)` are its entries 2 and 3. The
# loops below count from 1, and get a view that does too. Any other array is handed on as it is.
# The first method names the types that JavaScript has, which cannot ask for `axes` there.
const OrdinaryIndex = Union{Integer,Base.OneTo,UnitRange,StepRange,Base.Slice{<:Base.OneTo},Array{<:Integer}}
const OrdinaryView = SubArray{<:Any,<:Any,<:Any,<:Tuple{Vararg{OrdinaryIndex}}}
@inline numbered_from_1(c::Union{Number,Array,Base.OneTo,UnitRange,StepRange,OrdinaryView,Base.ReshapedArray}) = c
@inline numbered_from_1(c) = numbered_from_1(c, axes(c))
@inline numbered_from_1(c, ::Tuple{Vararg{Base.OneTo}}) = c
@inline numbered_from_1(c, own) = view(c, map(r -> first(r):last(r), own)...)
# What was read as `out[i, j]`: a row, a column or a block. (`:` is a function, and Julia compiles
# a method for one that is only handed on where its type has a name.)
function add_at!(out::AbstractMatrix, c, i::I, j::J) where {I,J}
    rows, columns = along(out, 1, i), along(out, 2, j)
    checkbounds(out, rows, columns)
    n = length(rows)
    c isa Number || length(c) == n * length(columns) || sizes_differ(c, view(out, rows, columns))
    rows, c = numbered_from_1(rows), numbered_from_1(c)
    for (before, column) in enumerate(columns)
        @inbounds for k in 1:n
            out[rows[k], column] += c isa Number ? c : c[n*(before-1)+k]
        end
    end
    out
end
# A whole column or a whole row, in steps that JavaScript has too. Its last entry is checked, once.
function add_at!(out::AbstractMatrix, c, ::Colon, j::Integer)
    n = size(out, 1)
    c isa Number || length(c) == n || sizes_differ(out, c)
    n == 0 || out[n, j]
    c = numbered_from_1(c)
    @inbounds for i in 1:n
        out[i, j] += c isa Number ? c : c[i]
    end
    out
end
function add_at!(out::AbstractMatrix, c, i::Integer, ::Colon)
    n = size(out, 2)
    c isa Number || length(c) == n || sizes_differ(out, c)
    n == 0 || out[i, n]
    c = numbered_from_1(c)
    @inbounds for j in 1:n
        out[i, j] += c isa Number ? c : c[j]
    end
    out
end
# Into one of the matrices that a loop carries, or into a part of it: they stand one behind the other.
function add_at!(out::AbstractArray{<:Any,3}, c, i::I, j::J, k::Integer) where {I,J}
    add_at!(view(out, :, :, k), c, i, j)
    out
end
add_at!(out::AbstractMatrix, c, ::Colon, ::Colon) = (add_all!(out, c); out)
along(out, axis, ::Colon) = 1:size(out, axis)
along(out, axis, i::Integer) = i:i
along(out, axis, i) = i

# The same for an entry that is there only if `runs`: one arm of a branch reads it.
@inline add_if!(out::AbstractVector, runs::Bool, value::Number, index::Integer) =
    runs ? add_at!(out, value, index) : out
@inline add_if!(out::AbstractMatrix, runs::Bool, value::Number, i::Integer, j::Integer) =
    runs ? add_at!(out, value, i, j) : out

# `total`, a sum over `count` entries times something, where 0 entries give 0 whatever
# that something is.
@inline unless_empty(total, count) = ifelse(count == 0, zero(total), total)

# Before `sum(f, x)` with `n` entries. Of none Julia throws where it has no rule for `f` (`Base.mapreduce_empty`). The text is Julia's, and on
# Julia 1.12 so is the type. On 1.10 Julia has a `MethodError` here, which the printers for C++ and JAX do not take.
@inline has_entries(n::Int) = n > 0 ? nothing : empty_mapped_sum()
@noinline empty_mapped_sum() =
    throw(ArgumentError("reducing over an empty collection is not allowed; consider supplying `init` to the reducer"))

# What an entry hands back that has an infinite slope where `root` is 0. It is written out
# where it is called: a loop that fills an array ran one entry at a time with a call in it.
@inline unless_zero(x, root) = ifelse(root == 0, zero(x), x)
is_cheap(::typeof(unless_zero)) = true

# The cotangent `c` of a branch's result times the slope an arm gave. What that arm does
# not read has a slope of exactly 0 and gets 0, also where `c` is infinite.
@inline scaled_slope(c, slope) = ifelse(iszero(slope), zero(c * slope), c * slope)

# `value`, once the two arrays of an elementwise expression are known to have
# one size. Julia also accepts an axis of length 1 there and repeats it. The
# reverse does not, so this stops instead of giving a wrong gradient.
@inline function with_one_size(value, x, y)
    one_size(x, y) || sizes_differ(x, y)
    value
end
# By axis, as the JavaScript printer has no tuple of sizes.
@inline one_size(x::AbstractVector, y::AbstractVector) = length(x) == length(y)
@inline one_size(x::AbstractMatrix, y::AbstractMatrix) = size(x, 1) == size(y, 1) && size(x, 2) == size(y, 2)
# As `x + y` takes them, a vector is a matrix with one column.
@inline one_size(x::AbstractMatrix, y::AbstractVector) = size(x, 1) == length(y) && size(x, 2) == 1
@inline one_size(x::AbstractVector, y::AbstractMatrix) = one_size(y, x)
@inline one_size(x, y) = size(x) == size(y)
sizes_differ(x, y) = throw(DimensionMismatch(
    "the gradient of an elementwise expression needs arrays of one size"))

# The array itself. ReactiveKernels does not look into this call, so it stores what is in it and has
# buffers for the rows and blocks read from there. An array that is only read by index it keeps as
# an expression, and a row of that would be a new array at each call.
@inline stored(x::AbstractArray) = x

# The cotangent of `x` in `A * x`, given that of the product. Traceable, so that
# a non-allocating kernel gives the product a buffer.
ReactiveKernels.@traceable transposed_times(A, c) =
    adds_itself(A, c) ? column_dots!(zeros(eltype(c), size(A, 2)), A, c) : transpose(A) * c
# Below these sizes the call of BLAS costs more than the sums.
adds_itself(A, c) = false
adds_itself(A::StridedMatrix{T}, c::StridedVector{T}) where {T<:Union{Float32,Float64}} =
    size(A, 2) <= 50 && length(A) <= 10_000 && !Base.has_offset_axes(A, c)
# BLAS takes no such pair, and Julia's own loop for it takes one entry at a time.
adds_itself(A::StridedMatrix{Float32}, c::StridedVector{Float64}) = !Base.has_offset_axes(A, c)
# What `@simd` tells the compiler, that a sum may take several entries at a time, without
# its calls, which the JavaScript printer does not have. It stands last in the loop.
macro several_at_a_time()
    esc(Expr(:loopinfo, Symbol("julia.simdloop")))
end
# `out[j] = dot(A[:, j], c)`, four columns at a time. The form that runs on a GPU has a loop of
# its own (`core_access.jl`): there nothing throws, and the array comes from the arena.
function column_dots!(out, A, c)
    size(A, 1) == length(c) || sizes_differ(A, c)
    j = 1
    while j + 3 <= length(out)
        first_ = second = third = fourth = zero(eltype(out))
        @inbounds for i in 1:length(c)
            x = c[i]
            first_ += A[i, j] * x
            second += A[i, j+1] * x
            third += A[i, j+2] * x
            fourth += A[i, j+3] * x
            @several_at_a_time
        end
        out[j] = first_
        out[j+1] = second
        out[j+2] = third
        out[j+3] = fourth
        j += 4
    end
    while j <= length(out)
        total = zero(eltype(out))
        @inbounds for i in 1:length(c)
            total += A[i, j] * c[i]
            @several_at_a_time
        end
        out[j] = total
        j += 1
    end
    out
end
# What the printers for C++ and JAX read for a function of this package that is not traceable: its
# lowered code. For another package's functions they do so by themselves, for the core's own not.
printed_as(f, types) = f isa Function && parentmodule(f) === @__MODULE__() ? lowered_as_written(f, types) : nothing
# They have a product of their own, and never meet the loop.
printed_as(::typeof(adds_itself), types) = ReactiveKernels.TraceableSource((:A, :c), false, @__MODULE__)
# (`transposed_times` alone calls `column_dots!`, and reads its result only, so that this may leave
# `out` as it is. The last digits may differ.)
printed_as(::typeof(column_dots!), types) =
    ReactiveKernels.TraceableSource((:out, :A, :c), :(transpose(A) * c), @__MODULE__)

# The derivative of `power = x^y` in `y`. A positive power of 0 stays 0, and `0^0` adds 0
# as in Enzyme. A power of a negative number exists only for whole `y`, so that it has no
# derivative.
@inline by_exponent(x, y, power) = x > 0 ? power * log(oftype(power, x)) :
    x == 0 && y >= 0 ? zero(power) : oftype(power, NaN)

# `array .+= values`, for an array that the calling statement has made.
function add_all!(array::AbstractArray, values::AbstractArray)
    one_size(array, values) || sizes_differ(array, values)
    for k in 1:length(array)
        array[k] += values[k]
    end
    nothing
end
function add_all!(array::AbstractArray, value::Number)
    for k in 1:length(array)
        array[k] += value
    end
    nothing
end

# How many passes a scan over several sequences makes; they must have one length.
@inline common_length(n::Int, x::AbstractVector) = common_length(n, length(x))
@inline common_length(n::Int, m::Int) = m == n ? n : throw(DimensionMismatch("the sequences have different lengths"))

# What a loop of `passes` passes hands back, `value`: nothing without a pass, also
# where a factor of `value` is infinite.
@inline if_any(passes::Integer, value) = passes == 0 ? zero(value) : value
