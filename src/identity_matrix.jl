# What `jax_source` and `cpp_source` share of an identity matrix: `one(A)` of a
# matrix, and an array type called with `I` or a scaled `I` and two sizes.

# Julia's message for `one(A)` of a matrix that is not square.
const _NO_IDENTITY_MATRIX = "multiplicative identity defined only for square matrices"

# The element type of `T(J, m, n)` for an array type `T` (`Matrix`,
# `Matrix{Float64}`, `Array{Float64}`) and a uniform scaling `J`: `T`'s own, or
# the scaling's where `T` names none. `nothing` where `T` is no matrix type.
function _identity_array_eltype(T::Type, J::LinearAlgebra.UniformScaling)
    E = Base.unwrap_unionall(T).parameters[1]
    E isa TypeVar && (E = eltype(J))
    Matrix{E} <: T ? E : nothing
end
