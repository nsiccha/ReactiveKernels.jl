using ReactiveKernels, Test

# A graph that a package image defines inside one compiled call compiles every
# source companion in the world that defines the image's generated method, so
# `compile` wraps each in `_PrecompileWarmFunction`. A kernel prepared from
# that graph, after loading the image or while building it, executes the
# companions as a graph built at run time does: no run-time dispatched call in
# its body. Since execution copies started to hold the companions, the
# wrapper's image check and latest-world branch ran in every cell, 4.6-11x the
# same plate built at run time (snag `generator-sum-in-862b7041`).
@testset "image-built source companions run without a dynamic call" begin
    root = dirname(dirname(pathof(ReactiveKernels)))
    audit = joinpath(@__DIR__, "type_stability_audit.jl")
    device = joinpath(@__DIR__, "fixtures", "device_generators.jl")
    mktempdir() do env
        consumer = joinpath(env, "WarmSourceConsumer")
        mkpath(joinpath(consumer, "src"))
        write(joinpath(consumer, "Project.toml"), """
            name = "WarmSourceConsumer"
            uuid = "5f0c6a0e-2b7d-4c43-9a51-8d3e1f6b2c47"
            version = "0.1.0"
            [deps]
            ReactiveKernels = "78e9f072-d36b-4c73-b7a3-751b0eb26cf9"
            """)
        write(joinpath(consumer, "src", "WarmSourceConsumer.jl"), """
            module WarmSourceConsumer
            using ReactiveKernels
            const WAS_PRECOMPILED = ccall(:jl_generating_output, Cint, ()) != 0
            # Built inside the image's first compiling call, so no return to
            # top level makes its generated method visible before the last
            # companion. The second graph is also prepared there, before the
            # method is visible.
            function make_graphs()
                folds = @kernel weighted_folds(w::Vector{Float64},
                        x::Vector{Float64}) = begin
                    y = plate(x) do xi
                        sum(w[j] * xi for j in eachindex(w); init = 0.0)
                    end
                    return y
                end
                scaled = @kernel scaled_folds(w::Vector{Float64},
                        x::Vector{Float64}) = begin
                    y = plate(x) do xi
                        sum(w[j] * (xi + j) for j in eachindex(w); init = 0.0)
                    end
                    return y
                end
                # A bound preparation kept in the image, whose residual calls
                # a companion at its top level.
                dot = @kernel weighted_dot(w::Vector{Float64},
                        x::Vector{Float64}) = begin
                    s = sum(w[j] * x[j] for j in eachindex(w); init = 0.0)
                    return s
                end
                bound = prepare(dot; bound = (; w = collect(range(0.1, 1.4; length = 14))))
                # Strict inference and an eager call both read source bodies
                # while the consumer's cache binding is newer than RK's
                # generated source-call method (Julia 1.12+).
                scalar = @kernel scalar_branch(x::Float64) = begin
                    y = x > 0 ? x * x + 1 : -x
                    return y
                end
                checked = prepare(scalar; type_stability = :error,
                                   type_stability_level = :all)
                @assert Base.invokelatest(checked, 2.0) == 5.0
                folds, scaled, prepare(scaled), dot, bound, checked
            end
            const FOLDS, SCALED, SCALED_PREPARED, DOT, BOUND_DOT, SCALAR = make_graphs()
            function make_helper(bound)
                def = :(function total(xs; scale = 1.0)
                    let f = bound
                        sum(x -> f(x) * scale, xs)
                    end
                end)
                helper = compile_helper(def; mod = @__MODULE__, bindings = (; bound))
                @assert helper([-2.0, 3.0]; scale = 2.0) == 10.0
                helper
            end
            const TOTAL = make_helper(abs)
            end
            """)
        setup = """
            using Pkg
            include($(repr(joinpath(root, "..", "..", "deps", "source_dependencies.jl"))))
            # Julia 1.10 does not read the core package's [sources] table.
            Pkg.develop([PackageSpec[PackageSpec(path = path) for path in
                $(repr((root, consumer)))]; rk_source_dependencies()])
            # The typed-IR audit imports it; ReactiveKernels already depends on it.
            Pkg.add("DifferentiationInterface")
            Pkg.precompile()
            """
        julia = Base.julia_cmd()
        output = IOBuffer()
        setup_ok = success(pipeline(`$julia --startup-file=no --project=$env -e $setup`;
                                    stdout = output, stderr = output))
        printed = String(take!(output))
        print(printed)
        @test setup_ok
        setup_ok || return
        # `make_graphs` prepares kernels in the call that creates the image's
        # cache of expressions. Reading that cache from the older world makes
        # Julia 1.12 and later print a warning while the image is built.
        @test !occursin("prior to its definition world", printed)
        # Both matrix broadcast generators inspect the stable division helpers.
        # Exercise the paths with and without a shared operand in both worlds.
        matrix_probe = """
            let A = [1.0 2.0 3.0; 4.0 5.0 6.0], u = [0.5, -0.5]
                add = Base.Broadcast.broadcasted(+, A, u)
                @test (@inferred ReactiveKernels._spreads_operands(add)) === false
                @test (@inferred ReactiveKernels._native_broadcast_materialize(add)) == A .+ u
                div = Base.Broadcast.broadcasted(ReactiveKernels._rk_div_by_of,
                    A, ReactiveKernels._RwFn(exp), u)
                @test (@inferred ReactiveKernels._spreads_operands(div)) === true
                @test (@inferred ReactiveKernels._native_broadcast_materialize(div)) ≈ A ./ exp.(u)
            end
            """
        # A package image can hide a helper defined after its generator.
        # Exercise the joined loop and the lazy sum guard in both processes.
        loop_probe = """
            let rk = ReactiveKernels, x = [1.0]
                # Sum x ./ exp(scale). The shared factor makes the generator
                # check the operand type as well as emit the length checks.
                step = rk._JoinedCall{rk._rk_div_by_half_of, Tuple{rk._JoinedOperand{1},
                    rk._JoinedLiteral{exp}, rk._JoinedOperand{2}, rk._JoinedOperand{3}}}
                loop = rk._JoinedLoop{Tuple{step}, Tuple{Float64},
                                      Tuple{rk._JoinedEntry{1}}, Tuple{Float64}}()
                scale = log(4.0)
                half = exp(-scale / 2)
                @test (@inferred rk._joined_run!(loop, length(x), nothing, x, scale, half)) ==
                    (nothing, sum(x ./ exp(scale)))
                for term in (x, view(x, [1]))
                    bc = Base.Broadcast.broadcasted(+, term, x)
                    @test (@inferred rk._pr_guard_argument_type(typeof(bc))) === Float64
                end
            end
            """
        # Loading RK from source preserves the definition worlds of its
        # globals. A later-defined wrapper type must not be referenced by an
        # earlier source-call generator, even for an ordinary RK-owned cache.
        source_probe = """
            using Test, ReactiveKernels
            $matrix_probe
            $loop_probe
            include($(repr(device)))
            @kernel affine(x::Float64) = begin
                y = 2 * x + 1
                return y
            end
            kernel = prepare(affine; type_stability = :error,
                             type_stability_level = :all)
            @test (@inferred kernel(2.0)) == 5.0
            # A prepared call can succeed even when a helper is too new
            # for the direct recipe call that the type audit infers.
            @kernel bound_dot(data, q) = begin
                doubled = 2 .* data
                total = sum(doubled .* q)
                return total
            end
            data = [1.0, 2.0, 3.0]
            q = [1.0, 2.0, 3.0]
            bound = prepare(bound_dot; bound = (; data))
            # Binding can append storage metadata after the recipe for total.
            p = bound.plan
            op = p.producer[canon_id(p.graph, only(p.want).id)].op
            @test bound(q) == 28.0
            @test (@inferred op(2 .* data, q)) === 28.0
            @test isempty(ReactiveKernels._uninferred_values(bound, (typeof(q),)))
            # Only a matrix term asks the binder's generator whether the
            # coefficient contains a product with a live value.
            X = [1.0 0.1; 1.0 0.2; 1.0 0.3; 1.0 0.4]
            y = [2.0, 3.0, 4.0, 5.0]
            beta = [0.5, 2.0]
            for (c, scale) in ((1.0, 1.0), ((:*, -1.0, (:live_product, 1.0, 2.0)), -2.0))
                S = ((), 0, ((c, 1, 1),), ())
                fit = ReactiveKernels._ls_bind(Val(S), y, (X,))
                @test fit.usable
                @test ReactiveKernels._ls_rss_dense(fit, (beta,)) ≈ sum(abs2, y - scale * (X * beta))
            end
            println("SOURCE_LOADED_COMPANION_PASS")
            """
        @test success(pipeline(
            `$julia --startup-file=no --compiled-modules=no --project=$env -e $source_probe`;
            stdout = stdout, stderr = stderr))
        probe = """
            using Test, ReactiveKernels, WarmSourceConsumer
            $matrix_probe
            $loop_probe
            include($(repr(device)))
            include($(repr(audit)))
            using .TypeStabilityAudit: findings, rk_or_generated
            const RK = ReactiveKernels
            const C = WarmSourceConsumer
            # Every source closure of the graph, with its companion.
            function sources!(found, x, seen = IdDict{Any,Nothing}())
                (isprimitivetype(typeof(x)) || x isa Union{Symbol,String,Module,Type,Expr}) &&
                    return found
                haskey(seen, x) && return found
                seen[x] = nothing
                x isa RK._KernelSource && push!(found, x)
                if x isa Union{Tuple,NamedTuple}
                    foreach(v -> sources!(found, v, seen), x)
                elseif x isa AbstractArray
                    foreach(i -> isassigned(x, i) && sources!(found, x[i], seen), eachindex(x))
                elseif typeof(x) isa DataType
                    foreach(i -> isdefined(x, i) && sources!(found, getfield(x, i), seen),
                            1:fieldcount(typeof(x)))
                end
                found
            end
            warm(x) = any(f -> f.companion isa RK._PrecompileWarmFunction,
                          sources!(Any[], x))
            warm(spec::RK.KernelSpec) = warm(spec.graph)
            @testset "loaded image" begin
            @test C.WAS_PRECOMPILED
            @test (@inferred C.TOTAL([-2.0, 3.0])) == 5.0
            @test (@inferred C.TOTAL([-2.0, 3.0]; scale = 3.0)) == 15.0
            @test !isdefined(C, :total)
            @test C.SCALAR(2.0) == 5.0
            @test C.SCALAR(-2.0) == 2.0
            # The case under test: the image holds warm-wrapped companions.
            @test warm(C.FOLDS)
            @test warm(C.SCALED)
            w = collect(range(0.1, 1.4; length = 14))
            x = collect(range(-1.0, 1.0; length = 257))
            saved = (copy(w), copy(x))
            argtypes = (Vector{Float64}, Vector{Float64})
            recurse = rk_or_generated(C)
            report(found) = (foreach(f -> println(stderr, "  ", f), found); isempty(found))
            for (kernel, term) in ((prepare(C.FOLDS), (j, xi) -> w[j] * xi),
                                   (prepare(C.SCALED), (j, xi) -> w[j] * (xi + j)),
                                   (C.SCALED_PREPARED, (j, xi) -> w[j] * (xi + j)))
                @test kernel(w, x) == [sum(term(j, xi) for j in eachindex(w); init = 0.0)
                                       for xi in x]
                # The generated native body, whose cells call the companions.
                native = kernel.f isa RK._ArrayFunction ? kernel.f.native : kernel.f
                body = RK._native_generated_function(native)
                @test report(findings(body, (typeof(kernel.constants), typeof(kernel.callables), argtypes...); recurse))
            end
            @test report(findings(prepare(C.FOLDS), argtypes; recurse))
            # A kernel prepared while the image was built holds its body behind
            # the warm wrapper; once the image is loaded the wrapper's method
            # query folds, so no latest-world branch stays at the call.
            @test report(findings(C.SCALED_PREPARED, argtypes; recurse))
            # A rebinding assembles its kernel from the bound template's kept
            # callables; the records are their own execution in every process,
            # so a template the image kept needs no per-process copy.
            w2 = 2 .* w
            xs = x[eachindex(w)]
            rebound = prepare(C.DOT; bound = (; w = w2))
            @test rebound.f === C.BOUND_DOT.f
            @test rebound.callables === C.BOUND_DOT.callables
            @test rebound(xs) == sum(w2[j] * xs[j] for j in eachindex(w2); init = 0.0)
            again = prepare(C.DOT; bound = (; w))
            @test again.f === C.BOUND_DOT.f && typeof(again) === typeof(rebound)
            @test again(xs) == prepare(C.DOT)(w, xs)
            @test (w, x) == saved
            end
            println("PRECOMPILED_SOURCE_COMPANIONS_PASS")
            """
        @test success(pipeline(
            `$julia --startup-file=no --check-bounds=yes --project=$env -e $probe`;
            stdout = stdout, stderr = stderr))
    end
end
