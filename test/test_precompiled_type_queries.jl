using Test

# The methods being inferred belong to a dependency. If the workload itself
# owns them, Julia can save them in its image even without the preparation query.
if hasfield(Core.MethodInstance, :precompiled) && Base.JLOptions().use_compiled_modules != 0
    @testset "preparation keeps inference for abstract arguments in the consumer image" begin
        mktempdir() do dir
            write(joinpath(dir, "QueryOperations.jl"), raw"""
                module QueryOperations
                control(x) = sort(collect(x))[1]
                first_sorted(x) = sort(collect(x))[1]
                multiple(x::Real) = 1
                multiple(x::AbstractString) = 2.0
                shape(x::AbstractVector) = length(x)
                prefix(x::Real) = x
                allocate(x::Real) = x
                inner(x) = 1
                outer(x) = inner(x)
                end
                """)
            write(joinpath(dir, "QueryConsumer.jl"), raw"""
                module QueryConsumer
                import ReactiveKernels as RK, QueryOperations as Q
                const WAS_PRECOMPILED = ccall(:jl_generating_output, Cint, ()) != 0
                if WAS_PRECOMPILED
                    Base._return_type(Q.control, Tuple{Any})
                    RK._inferred_recipe_type(Q.first_sorted, Any[Any])
                    @assert RK._inferred_recipe_type(Q.multiple, Any[Any]) === Union{Int,Float64}
                    @assert RK._inferred_recipe_type(Q.outer, Any[Real]) === Int
                    names = Dict{Symbol,RK.Value}(:x => RK.value(:x, AbstractVector))
                    RK._bound_shape_expr_type(:(shape(x)), names, Q, nothing)
                    RK._partial_prefix_type(Q.prefix, Any[Real])
                    RK._inferred_return_type(Q.allocate, (Real,))
                end
                end
                """)
            probe = raw"""
                pushfirst!(LOAD_PATH, only(ARGS))
                import QueryConsumer, QueryOperations as Q, ReactiveKernels as RK
                @assert QueryConsumer.WAS_PRECOMPILED
                # Count fresh inference, not elapsed time. Ask Julia directly
                # so an RK cache cannot hide a missing result in the image.
                const CC = Core.Compiler
                Base.@nospecializeinfer function inferred(@nospecialize(f), @nospecialize(tt))
                    CC.Timings.reset_timings()
                    CC.__set_measure_typeinf(true)
                    try
                        Base._return_type(f, tt)
                    finally
                        CC.__set_measure_typeinf(false)
                        CC.Timings.close_current_timer()
                    end
                    !isempty(CC.Timings._timings[1].children)
                end
                @assert inferred(Q.control, Tuple{Any})
                @assert !inferred(Q.control, Tuple{Any})
                @assert !inferred(Q.first_sorted, Tuple{Any})
                @assert !inferred(Q.multiple, Tuple{Any})
                @assert !inferred(Q.shape, Tuple{AbstractVector})
                @assert !inferred(Q.prefix, Tuple{Real})
                @assert !inferred(Q.allocate, Tuple{Real})
                @assert !inferred(Q.outer, Tuple{Real})
                struct Later <: Real end
                Q.inner(::Later) = missing
                @assert RK._inferred_recipe_type(Q.outer, Any[Real]) === Union{Int,Missing}
                """
            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $probe $dir`
            @test success(pipeline(cmd; stdout, stderr))
        end
    end
end
