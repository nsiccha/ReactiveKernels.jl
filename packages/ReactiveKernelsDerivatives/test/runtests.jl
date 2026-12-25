using Test

# In one set, so that a check that fails does not stop those after it.
@testset verbose = true "ReactiveKernelsDerivatives" begin
    include("branches.jl")
    include("calls.jl")
    include("checks.jl")
    include("loops.jl")
    include("loop_heads.jl")
    include("vectors.jl")
    include("views.jl")
    include("parts.jl")
    include("repeated.jl")
    include("columns.jl")
    include("slices.jl")
    include("plates.jl")
    include("plate_columns.jl")
    include("roots.jl")
    include("rules.jl")
    include("shorter.jl")
    include("softplus.jl")
    include("stable.jl")
    include("axes.jl")
    include("matrices.jl")
    include("static.jl")
    include("run_over.jl")
    include("as_julia.jl")
    include("declared_types.jl")
end
