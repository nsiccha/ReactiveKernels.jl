# Dense real matrix-vector products. The owned callables carry one mathematical
# graph for every generated derivative adapter. Native multiplication continues
# to call Julia's linear algebra; exported products select these callables.
@_record_source _matvec_builtin(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}) = A * x
@_record_source _matvec_transpose_builtin(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}) = transpose(A) * x
@_record_source _matvec_outer_builtin(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) = x * transpose(y)

@kernel matvec_graph(A::Matrix, x::Vector, A_dot::Matrix, x_dot::Vector,
        y_bar::Vector) = begin
    y = _matvec_builtin(A, x)
    y_dot = _matvec_builtin(A_dot, x) + _matvec_builtin(A, x_dot)
    A_bar = _matvec_outer_builtin(y_bar, x)
    x_bar = _matvec_transpose_builtin(A, y_bar)
end
const rk_matvec = derivative_rule(matvec_graph; primal = :y,
    directions = (A = :A_dot, x = :x_dot), tangent = :y_dot,
    covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar), name = :rk_matvec)

@kernel matvec_transpose_graph(A::Matrix, x::Vector, A_dot::Matrix, x_dot::Vector,
        y_bar::Vector) = begin
    y = _matvec_transpose_builtin(A, x)
    y_dot = _matvec_transpose_builtin(A_dot, x) + _matvec_transpose_builtin(A, x_dot)
    A_bar = _matvec_outer_builtin(x, y_bar)
    x_bar = _matvec_builtin(A, y_bar)
end
const rk_matvec_transpose = derivative_rule(matvec_transpose_graph; primal = :y,
    directions = (A = :A_dot, x = :x_dot), tangent = :y_dot,
    covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar), name = :rk_matvec_transpose)
