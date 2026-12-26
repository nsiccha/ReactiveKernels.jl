using ReactiveKernels, ReactiveKernelsJS, Test

@kernel doubled(x::Float64) = begin
    y = 2 * x
end

@testset "ReactiveKernelsJS" begin
    @test occursin("export", js_source(doubled))
    @test ReactiveKernelsJS.translate_call isa Function
end

# `test_js_ode.jl` needs the ODE solvers: ReactiveKernelsPPLExamples runs it.
include("test_js_source.jl")
include("test_js_run.jl")
include("test_js_iterators.jl")
include("test_js_functions.jl")
include("test_js_tuples_matrices.jl")
include("test_js_positions.jl")
include("test_js_bool_arithmetic.jl")
include("test_js_bool_products.jl")
include("test_js_unary_operators.jl")
include("test_js_trig_domain.jl")
include("test_js_prepared.jl")
include("test_js_branch_partition.jl")
include("test_js_plate_inputs.jl")
include("test_js_nested_vectors.jl")
include("test_js_vector_copy.jl")
include("test_js_custom_structs.jl")
include("test_js_reshape.jl")
include("test_js_complex.jl")
include("test_js_names.jl")
include("test_js_evaluation.jl")
include("test_js_work.jl")
include("test_js_owned_inputs.jl")
