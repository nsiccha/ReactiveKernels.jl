# Source shared by emission targets for Base collection operations. These
# cardinality checks precede the read and follow the caller’s control flow.
# Native execution continues to call Base.only itself.
@_record_source function _only_indexed(x)
    n = length(x)
    n > 0 || throw(ArgumentError("Collection is empty, must contain exactly 1 element"))
    n == 1 || throw(ArgumentError("Collection has multiple elements, must contain exactly 1 element"))
    return x[1]
end
