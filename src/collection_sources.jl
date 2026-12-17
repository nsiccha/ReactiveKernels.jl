# Source shared by emission targets for Base collection operations. These
# cardinality checks precede the read and follow the caller’s control flow.
# Native execution continues to call Base.only itself.
@_record_source function _only_indexed(x)
    n = length(x)
    n > 0 || throw(ArgumentError("Collection is empty, must contain exactly 1 element"))
    n == 1 || throw(ArgumentError("Collection has multiple elements, must contain exactly 1 element"))
    return x[1]
end

# `get(A, i, default)` is `A[i]` where the index lies in `A` and `default`
# elsewhere, and `checkbounds(Bool, A, i...)` is that test alone. Base reaches
# them through `eachindex(IndexLinear(), A)` and a comparison of unsigned
# integers that differs between Julia versions, so `cpp_source` and
# `js_source` translate their meaning from these methods. One index counts the
# entries in column-major order; two are one per axis. The read is a branch:
# where the index lies outside, nothing is read and no derivative reaches `A`.
@_record_source _index_within(A, i) = 1 <= i <= length(A)
@_record_source _index_within(A, i, j) = 1 <= i <= size(A, 1) && 1 <= j <= size(A, 2)
@_record_source _entry_or(A, default, i) = _index_within(A, i) ? A[i] : default
@_record_source _entry_or(A, default, i, j) = _index_within(A, i, j) ? A[i, j] : default
# `get(f, A, i)` computes its default, and only where it is needed.
@_record_source _entry_or_call(A, f, i) = _index_within(A, i) ? A[i] : f()
@_record_source _entry_or_call(A, f, i, j) = _index_within(A, i, j) ? A[i, j] : f()
