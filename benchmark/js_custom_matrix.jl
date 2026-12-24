# Remaining JS limitation after the vector-copy/first/last repair. The exact
# BRM 8cf2d823559b9c0780582f8a409a5e5cc1a14a70 HSGP browser regression reaches
# its compact AbstractMatrix constructor and fails there. This isolates the
# generic capability without HSGP mathematics or a custom matrix output ABI.
# Run with an environment containing ReactiveKernels:
#   julia --project=<env> benchmark/js_custom_matrix.jl
using ReactiveKernels, Test
import ReactiveKernelsJS

struct ShiftedColumn <: AbstractMatrix{Float64}
    values::Vector{Float64}
    shift::Float64
end
Base.size(A::ShiftedColumn) = (length(A.values), 1)
function Base.getindex(A::ShiftedColumn, i::Int, j::Int)
    checkbounds(A, i, j)
    A.values[i] + A.shift
end

function read_column(values, shift)
    A = ShiftedColumn(values, shift)
    [A[i, 1] for i in 1:length(values)]
end
@kernel custom_matrix(values, shift) = begin
    y = read_column(values, shift)
    return y
end

native = prepare(custom_matrix; have = (:values, :shift), want = :y)
@test native(Float64[], 3.0) == Float64[]
@test native([1.0, 2.0], 3.0) == [4.0, 5.0]
# This is a reproducer, not a passing acceptance: currently JSEmissionError
# names ShiftedColumn's ordinary constructor.
ReactiveKernels.js_source(custom_matrix; have = (:values, :shift), want = :y,
    types = (; values = Vector{Float64}, shift = Float64))
