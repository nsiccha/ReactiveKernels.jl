"""
    ReactiveKernelsDerivatives

The gradient of a kernel, written as another ordinary kernel. Every printer of
ReactiveKernels can then take it like a kernel somebody wrote by hand, also the
ones for JavaScript and WebGPU, which have no automatic differentiation.

[`gradient_kernel`](@ref) is the one entry. The package adds methods to tables of
ReactiveKernels, for its own functions alone: their source, for the printers for
C++ and JAX, and which arguments they write and keep (`core_access.jl`).

Where a target has automatic differentiation of its own (Enzyme, JAX), that
stays the way to take a gradient: `ReactiveKernels.ad_value_and_gradient_kernel`.
"""
module ReactiveKernelsDerivatives

# A folder with the same source can use an image that another folder compiled: no path of this
# package's own folder is fixed at compile time (see the same line in ReactiveKernels.jl).
# kb-image-reuse: folder-independent

using LinearAlgebra: LinearAlgebra, Adjoint, BLAS, Cholesky, Diagonal, Hermitian, I, LowerTriangular, Symmetric,
    Transpose, UnitLowerTriangular, UnitUpperTriangular, UpperTriangular, cholesky, diag, dot, ldiv!, rdiv!, logdet, mul!, tr, tril, tril!, triu, triu!
import ReactiveKernels
using ReactiveKernels: KernelSpec, Plan, Recipe, canon_id, plan, recipe_kind, rule_inputs, stage_primal, stage_reverse, valtype

export gradient_kernel, GradientError

"""
    GradientError(message)

`gradient_kernel` has no reverse for something the kernel does. The message
names it. A kernel is refused as a whole; no gradient is left out silently.
"""
struct GradientError <: Exception
    message::String
    # Steps over all entries at once cannot express it, one loop over the entries may
    # (`plates_loop.jl`). Every other refusal holds for the loop as well.
    try_a_loop::Bool
end
GradientError(message) = GradientError(message, false)
Base.showerror(io::IO, e::GradientError) = print(io, "GradientError: ", e.message)
refuse(parts...) = throw(GradientError(string(parts...)))
refuse_without_loop(parts...) = throw(GradientError(string(parts...), true))
refuse_inside(e::GradientError, parts...) = throw(GradientError(string(parts..., e.message), e.try_a_loop))

include("arrays.jl")
include("core_access.jl")
include("repeated.jl")
include("statements.jl")
include("assigned.jl")
include("softplus.jl")
include("lowering.jl")
include("parts.jl")
include("sums_of_parts.jl")
include("iterators.jl")
include("loops.jl")
include("reverse.jl")
include("loops_reverse.jl")
include("loops_vectors.jl")
include("scans.jl")
include("branches.jl")
include("constants.jl")
include("entries.jl")
include("rules.jl")
include("array_rules.jl")
include("array_products.jl")
include("axes.jl")
include("reductions.jl")
include("stable.jl")
include("matrices.jl")
include("fresh_destinations.jl")
include("products.jl")
include("bits.jl")
include("writes.jl")
include("open_fields.jl")
include("authors.jl")
include("own_ways.jl")
include("held_types.jl")
include("calls.jl")
include("in_place.jl")
include("laws.jl")
include("gradient.jl")
include("columns.jl")
include("plate_columns.jl")
include("plates.jl")
include("loop_sums.jl")
include("loop_sides.jl")
include("plates_loop.jl")

__init__() = ReactiveKernels.register_source_provider!(printed_as)

end
