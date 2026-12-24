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

# Dense real matrix products, `A * B` with neither or one operand transposed.
# A rule returns a number or a vector, so the product and its covector are the
# vector of the product's entries, whose row count is a data-only input.
@_record_source _matmul_builtin(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}) = A * B
@_record_source _matmul_left_builtin(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}) = transpose(A) * B
@_record_source _matmul_right_builtin(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}) = A * transpose(B)

@kernel matmul_graph(A::Matrix, B::Matrix, rows::Int, A_dot::Matrix, B_dot::Matrix,
        c_bar::Vector) = begin
    c = vec(_matmul_builtin(A, B))
    c_dot = vec(_matmul_builtin(A_dot, B)) + vec(_matmul_builtin(A, B_dot))
    C_bar = reshape(c_bar, rows, size(B, 2))
    A_bar = _matmul_right_builtin(C_bar, B)
    B_bar = _matmul_left_builtin(A, C_bar)
end
const rk_matmul = derivative_rule(matmul_graph; primal = :c,
    directions = (A = :A_dot, B = :B_dot, rows = nothing), tangent = :c_dot,
    covector = :c_bar, cotangents = (A = :A_bar, B = :B_bar, rows = nothing), name = :rk_matmul)

@kernel matmul_left_graph(A::Matrix, B::Matrix, rows::Int, A_dot::Matrix, B_dot::Matrix,
        c_bar::Vector) = begin
    c = vec(_matmul_left_builtin(A, B))
    c_dot = vec(_matmul_left_builtin(A_dot, B)) + vec(_matmul_left_builtin(A, B_dot))
    C_bar = reshape(c_bar, rows, size(B, 2))
    A_bar = _matmul_right_builtin(B, C_bar)
    B_bar = _matmul_builtin(A, C_bar)
end
const rk_matmul_left = derivative_rule(matmul_left_graph; primal = :c,
    directions = (A = :A_dot, B = :B_dot, rows = nothing), tangent = :c_dot,
    covector = :c_bar, cotangents = (A = :A_bar, B = :B_bar, rows = nothing), name = :rk_matmul_left)

@kernel matmul_right_graph(A::Matrix, B::Matrix, rows::Int, A_dot::Matrix, B_dot::Matrix,
        c_bar::Vector) = begin
    c = vec(_matmul_right_builtin(A, B))
    c_dot = vec(_matmul_right_builtin(A_dot, B)) + vec(_matmul_right_builtin(A, B_dot))
    C_bar = reshape(c_bar, rows, size(B, 1))
    A_bar = _matmul_builtin(C_bar, B)
    B_bar = _matmul_left_builtin(C_bar, A)
end
const rk_matmul_right = derivative_rule(matmul_right_graph; primal = :c,
    directions = (A = :A_dot, B = :B_dot, rows = nothing), tangent = :c_dot,
    covector = :c_bar, cotangents = (A = :A_bar, B = :B_bar, rows = nothing), name = :rk_matmul_right)

# A triangle of the square matrix `A`, or its transpose, times a vector: `lower`
# names the triangle. The entries outside it are not read, so an infinite one
# there adds no NaN, and their cotangents are zero.
@_record_source _triangle_vector_builtin(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}, lower::Bool) =
    lower ? LowerTriangular(A) * x : UpperTriangular(A) * x
@_record_source _triangle_transpose_vector_builtin(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}, lower::Bool) =
    lower ? transpose(LowerTriangular(A)) * x : transpose(UpperTriangular(A)) * x
@_record_source _triangle_outer_builtin(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, lower::Bool) =
    lower ? tril(x * transpose(y)) : triu(x * transpose(y))

@kernel triangle_vector_graph(A::Matrix, x::Vector, lower::Bool, A_dot::Matrix, x_dot::Vector,
        y_bar::Vector) = begin
    y = _triangle_vector_builtin(A, x, lower)
    y_dot = _triangle_vector_builtin(A_dot, x, lower) + _triangle_vector_builtin(A, x_dot, lower)
    A_bar = _triangle_outer_builtin(y_bar, x, lower)
    x_bar = _triangle_transpose_vector_builtin(A, y_bar, lower)
end
const rk_triangle_vector = derivative_rule(triangle_vector_graph; primal = :y,
    directions = (A = :A_dot, x = :x_dot, lower = nothing), tangent = :y_dot,
    covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar, lower = nothing), name = :rk_triangle_vector)

@kernel triangle_transpose_vector_graph(A::Matrix, x::Vector, lower::Bool, A_dot::Matrix, x_dot::Vector,
        y_bar::Vector) = begin
    y = _triangle_transpose_vector_builtin(A, x, lower)
    y_dot = _triangle_transpose_vector_builtin(A_dot, x, lower) +
            _triangle_transpose_vector_builtin(A, x_dot, lower)
    A_bar = _triangle_outer_builtin(x, y_bar, lower)
    x_bar = _triangle_vector_builtin(A, y_bar, lower)
end
const rk_triangle_transpose_vector = derivative_rule(triangle_transpose_vector_graph; primal = :y,
    directions = (A = :A_dot, x = :x_dot, lower = nothing), tangent = :y_dot,
    covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar, lower = nothing),
    name = :rk_triangle_transpose_vector)
