using Test

# `test_symbol_invalidation.jl` for `prepare_nonallocating`, which only runs
# with MutatingFunctions loaded. A helper that fills its own array, a
# comprehension and a branch that the argument types decide each ask whether
# the name a call starts from is bound. That name can be any syntax, and an
# untyped lookup of it let a package that compares its own type with `Symbol`
# (NLopt's `Result`) discard this code (snag `update-callee-un-83cde658`).
# Each definition needs a fresh process because the first one can invalidate
# the callers that the next one would reach. The Julia 1.13 investigation is
# tracked in ReactiveKernels todo 195exs2.
if VERSION < v"1.11-"
    @testset "Symbol comparisons preserve non-allocating preparation" begin
        fixture = raw"""
            using MutatingFunctions, ReactiveKernels
            const RK = ReactiveKernels

            @traceable function filled(D, x)
                out = zeros(Base.Float64, D.n)
                if D.mode === Val(:double)
                    for i in eachindex(x)
                        out[i] = 2 * x[i]
                    end
                else
                    for i in eachindex(x)
                        out[i] = Base.abs(x[i])
                    end
                end
                out
            end
            @traceable function branched(D, x)
                if D.mode === Val(:double)
                    y = x .* 2.0
                else
                    y = x .* 3.0
                end
                y .+ 1.0
            end
            @traceable function several(D, x)
                b, c = zeros(D.n), copy(x)
                for i in eachindex(x)
                    b[i] = 3 * x[i]
                    c[i] += 1.0
                end
                (b, c)
            end
            # A loop with a function of the program, and a list with one named `!`.
            shifted(x, k) = x[k] + 1.0
            @traceable function looped(x, n)
                s = zeros(length(x))
                for k in 1:n
                    s = s .+ shifted(x, k)
                end
                s
            end
            @kernel preparation(D, x::Vector{Float64}) = begin
                a::Vector{Float64} = filled(D, x)
                b::Vector{Float64} = branched(D, x)
                c::Vector{Float64} = Float64[2v for v in x]
                d::Vector{Float64} = Base.collect(v + 1 for v in x)
                e = several(D, x)
                f::Vector{Float64} = looped(x, 2)
                g::Matrix{Float64} = stack([begin
                    y = zeros(2)
                    fill!(y, j)
                    y
                end for j in 1:2])
                total::Float64 = sum(a) + sum(b) + sum(c) + sum(d) + sum(e[1]) + sum(e[2]) + sum(f) + sum(g)
            end
            D, x = (; n = 2, mode = Val(:double)), [1.0, 2.0]
            kernel = prepare_nonallocating(prepare(preparation; want = :total), D, x)
            @assert kernel(D, x) == 6.0 + 8.0 + 6.0 + 5.0 + 9.0 + 5.0 + 10.0 + 6.0
            # The fixture must reach the lookups, or this log cannot show them.
            @assert any(op -> op isa RK._FillForUpdate, kernel.callables)
            # A joined loop fills its array through the same step as a comprehension.
            @assert count(op -> op isa RK._CollectStep, kernel.callables) >= 2
            @assert any(op -> op isa RK._CopyForUpdate, kernel.callables)
            for f in (RK._update_callee, RK._update_initial_step, RK._body_buffers!,
                      RK._traced_static_condition, RK._traced_singleton_type,
                      RK._body_known_module, RK._body_mutating, RK._body_entries_kept)
                @assert any(!isnothing, Base.specializations(only(methods(f))))
            end

            struct Status end
            # A deliberately untyped comparison must appear in this very log.
            control(xs) = (isequal(xs[1], :name), isequal(:name, xs[1]))
            @assert control(Any[:name]) == (true, true)
            struct Component <: Function end
            named(xs) = (nameof(xs[1]::Function), parentmodule(xs[1]::Function))
            @assert named(Any[sum]) == (:sum, Base)
            records = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
            """
        check = raw"""
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            invalidated = [mi.def for mi in records if mi isa Core.MethodInstance && mi.def isa Method]
            @assert which(control, (Vector{Any},)) in invalidated ||
                    which(named, (Vector{Any},)) in invalidated
            for m in unique(invalidated)
                parentmodule(m) === ReactiveKernels && println(m)
            end
            """
        @testset "$definition" for definition in (
            "Base.:(==)(::Status, ::Symbol) = false",
            "Base.:(==)(::Symbol, ::Status) = false",
            "Base.isequal(::Status, ::Symbol) = false",
            "Base.isequal(::Symbol, ::Status) = false",
            # BayesianRegressionModels does this for its components.
            "Base.nameof(::Component) = :component",
            "Base.parentmodule(::Component) = Main",
        )
            script = fixture * definition * "\n" * check
            out = read(`$(Base.julia_cmd()) --startup-file=no
                       --project=$(Base.active_project()) -e $script`, String)
            @test isempty(out)
        end
    end
end
