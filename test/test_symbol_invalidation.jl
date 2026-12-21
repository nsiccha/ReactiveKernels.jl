using Test

# A package loaded after construction can compare its own status codes with
# Symbols (e.g. NLopt). On Julia 1.10 this discarded compiled kernel builders
# through untyped name lookups. Each definition needs a fresh process because
# the first one can invalidate the callers that the next one would reach.
# This checks the Julia 1.10 MethodInstance log. The separate Julia 1.13
# investigation is tracked in ReactiveKernels todo 195exs2.
if VERSION < v"1.11-"
    @testset "Symbol comparisons preserve kernel construction" begin
        fixture = raw"""
            using ReactiveKernels
            @kernel squares(x::Vector{Float64}) = begin
                cells = plate(x) do xi
                    square::Float64 = xi * xi
                    square
                end
                return sum(cells)
            end
            cache = PreparationCache()
            kernel = prepare!(cache, squares)
            @assert prepare!(cache, squares) === kernel
            @assert kernel([1.0, 2.0]) == 5.0

            # Bound data splits a branch arm's data-only operands from its
            # live ones (`_partial_split_leaf`), and the plate's total is
            # lifted into a statement of its own.
            @kernel bound_arms(y, a::Float64) = begin
                scores = plate(y) do yi
                    a > 0 ? yi * exp(a) + yi * yi : yi - a
                end
                total = sum(scores)
            end
            bound = prepare(bound_arms; want = :total, bound = (; y = [0.5, 1.5]))
            @assert bound(-1.0) == 4.0
            @assert bound(1.0) ≈ 2 * exp(1.0) + 2.5
            # The fixture must reach the split arm, or this log cannot show it.
            leaf = only(methods(ReactiveKernels._partial_split_leaf))
            @assert any(mi -> mi.specTypes.parameters[2] <: ReactiveKernels._KernelSplit,
                        Base.specializations(leaf))

            # Compile both ways a helper can read rows. Each looks up a
            # parameter name stored in an untyped expression field.
            const RK = ReactiveKernels
            gather(x, ix) = [x[i] for i in ix]
            paired(x, y) = [x[i] + y[i] for i in eachindex(y)]
            params = [:x, :ix]
            types = Any[Vector{Float64}, Vector{Int}]
            args = RK._CellHelperArg.(params, types)
            gathered = RK._cell_comprehension_form(gather, params, args, types)
            paired_rows = RK._cell_position_form(paired, params, args)
            @assert gathered.roles == [:linear_gather, :index]
            @assert paired_rows.roles == [:row, :row]

            struct Status end
            # A deliberately untyped comparison must appear in this very log.
            control(xs) = (isequal(xs[1], :name), isequal(:name, xs[1]))
            @assert control(Any[:name]) == (true, true)
            records = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
            """
        check = raw"""
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            invalidated = [mi.def for mi in records if mi isa Core.MethodInstance && mi.def isa Method]
            @assert which(control, (Vector{Any},)) in invalidated
            for m in unique(invalidated)
                parentmodule(m) === ReactiveKernels && println(m)
            end
            """
        @testset "$definition" for definition in (
            "Base.:(==)(::Status, ::Symbol) = false",
            "Base.:(==)(::Symbol, ::Status) = false",
            "Base.isequal(::Status, ::Symbol) = false",
            "Base.isequal(::Symbol, ::Status) = false",
        )
            script = fixture * definition * "\n" * check
            out = read(`$(Base.julia_cmd()) --startup-file=no
                       --project=$(Base.active_project()) -e $script`, String)
            @test isempty(out)
        end
    end
end
