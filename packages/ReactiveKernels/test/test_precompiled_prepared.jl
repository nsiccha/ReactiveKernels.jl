using ReactiveKernels, Test

@testset "prepared constants survive consumer package precompilation" begin
    root = dirname(dirname(pathof(ReactiveKernels)))
    fixture = joinpath(@__DIR__, "fixtures", "precompiled_prepared_consumer.jl")
    mktempdir() do env
        consumer = joinpath(env, "PrecompiledPreparedConsumer")
        derived = joinpath(env, "ImportedPreparedConsumer")
        for path in (consumer, derived)
            mkpath(joinpath(path, "src"))
        end
        write(joinpath(consumer, "Project.toml"), """
            name = "PrecompiledPreparedConsumer"
            uuid = "3cab329d-6ec4-4c05-9ae4-533c6802a85a"
            version = "0.1.0"
            [deps]
            PrecompileTools = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
            ReactiveKernels = "78e9f072-d36b-4c73-b7a3-751b0eb26cf9"
            """)
        cp(fixture, joinpath(consumer, "src", "PrecompiledPreparedConsumer.jl"))
        write(joinpath(derived, "Project.toml"), """
            name = "ImportedPreparedConsumer"
            uuid = "38b88126-89f5-424d-a365-5156dd922d05"
            version = "0.1.0"
            [deps]
            ReactiveKernels = "78e9f072-d36b-4c73-b7a3-751b0eb26cf9"
            PrecompiledPreparedConsumer = "3cab329d-6ec4-4c05-9ae4-533c6802a85a"
            """)
        write(joinpath(derived, "src", "ImportedPreparedConsumer.jl"), """
            module ImportedPreparedConsumer
            using ReactiveKernels
            # A loading process can count up to the identities this image
            # gives its nested-plate law (below).
            foreach(_ -> value(:padding, Float64), 1:400)
            @kernel weighted_log_sum(scores::Vector{Float64},
                    weights::Vector{Float64}) = begin
                weighted = plate(scores, weights) do score, weight
                    log(weight) + score
                end
                return log(sum(exp.(weighted)))
            end
            @kernel nested_mixture(observed::Vector{Bool},
                    probabilities::Matrix{Float64}, weights::Vector{Float64}) = begin
                components = plate(1:size(probabilities, 2)) do k
                    cells = plate(1:length(observed)) do i
                        p = probabilities[i, k]
                        observed[i] ? log(p) : log1p(-p)
                    end
                    sum(cells)
                end
                return weighted_log_sum(components, weights)
            end
            import PrecompiledPreparedConsumer: trajectory, HAVE, borrowed_curve
            const WAS_PRECOMPILED = ccall(:jl_generating_output, Cint, ()) != 0
            # A value of the consumer image held by this image, and a table
            # this image keys by values of both images.
            const SHARED_INPUT = first(inputs(trajectory))
            # A graph template, y = 2x, that a loading process extends; its
            # numbers lie above any the law's composition below counts to.
            foreach(_ -> value(:padding, Float64), 1:2000)
            const TEMPLATE = let g = Graph()
                x = value!(g, :x, Float64)
                y = value!(g, :y, Float64)
                add!(g, (x,) => (y,), v -> 2v)
                (; graph = g, x, y)
            end
            const NAMES = Dict(SHARED_INPUT => :position, TEMPLATE.x => :x)
            const BATCH = prepare_batched(trajectory; have = HAVE,
                batched = :position, want = (:total, :conc))
            const BORROWED = prepare_batched(borrowed_curve;
                batched = :position, reuse = true)
            end
            """)

        # Neither peer depends on the other. Both compile the same generator
        # element and captured operation, but different enclosing functions.
        peers = String[]
        for (name, id, op) in (("Increase", "67f41e8b-b2c9-4133-a94b-21a922afa01c", :+),
                               ("Decrease", "63299bc7-0560-476d-9ec8-e1628552ac64", :-))
            path = joinpath(env, name)
            push!(peers, path)
            mkpath(joinpath(path, "src"))
            write(joinpath(path, "Project.toml"), """
                name = "$name"
                uuid = "$id"
                version = "0.1.0"
                [deps]
                ReactiveKernels = "78e9f072-d36b-4c73-b7a3-751b0eb26cf9"
                PrecompiledPreparedConsumer = "3cab329d-6ec4-4c05-9ae4-533c6802a85a"
                """)
            write(joinpath(path, "src", "$name.jl"), """
                module $name
                import ReactiveKernels as RK
                import PrecompiledPreparedConsumer
                make() = RK.compile(:((x,) -> sum(abs2(i) for i in x) $op 1))
                # Each calls a generator element that no loaded image holds.
                scaled(n) = RK.compile(:((x,) -> sum(3i for i in x) $op \$n))
                # The image's first program is made in this call, so its callers
                # here cannot see the generated method. The newest world can,
                # and compiles one element before this one does.
                build() = (make(), Base.invokelatest(scaled, 1), scaled(2))
                const SAVED, NEWEST, OLDER = build()
                offset(delta) = RK._kernel_shared_closure(x -> x + delta, :(x -> x + delta))
                const OFFSET = offset(3)
                const STEP = ($op)
                adjust(delta) = RK._kernel_shared_closure(x -> STEP(x, delta),
                                                           :(x -> STEP(x, delta)))
                const ADJUST = adjust(3)
                function times(factor)
                    f = x -> x * factor
                    $(op === :- ? "factor += 1" : "")
                    RK._kernel_shared_closure(f, :(x -> x * factor))
                end
                const TIMES = times(2)
                end
                """)
        end

        # Keep the suite's active project untouched. This process builds the
        # consumer images; the next processes only load and execute them.
        setup = """
            include($(repr(joinpath(@__DIR__, "precompile_consumer.jl"))))
            precompile_consumer($(repr((root, consumer, derived, peers...))))
            """
        julia = Base.julia_cmd()
        setup_ok = success(pipeline(`$julia --startup-file=no --threads=1 --project=$env -e $setup`;
                                    stdout = stdout, stderr = stderr))
        @test setup_ok
        setup_ok || return
        for (a, b) in ((:Increase, :Decrease), (:Decrease, :Increase))
            order = """
                using Test, ReactiveKernels
                import $a
                import $b
                const RK = ReactiveKernels
                const A, B = $a, $b
                native(f) = RK._native_generated_function(f)
                owner(f) = parentmodule(typeof(native(f)).parameters[2])
                times(factor) = RK._kernel_shared_closure(x -> x * factor, :(x -> x * factor))
                same(f, saved) = typeof(f) === typeof(saved)
                @test same(A.make(), A.SAVED)
                @test same(A.scaled(1), A.NEWEST) && same(A.scaled(2), A.OLDER)
                @test A.scaled(2)([1., 2.]) == A.OLDER([1., 2.]) == (A === Increase ? 11 : 7)
                check_default() = owner(A.make()) === A && owner(B.make()) === RK &&
                                  typeof(B.offset(5)) === typeof(A.OFFSET)
                @test check_default()
                # Decrease boxes its capture. A fresh closure from this third
                # module can take the layout of Increase, even with Decrease first.
                product = RK.with_image_programs(Decrease) do
                    times(7)
                end
                @test typeof(product) === typeof(Increase.TIMES)
                @test product(3) == 21 && Decrease.TIMES(3) == 9
                result = RK.with_image_programs(B) do
                    f = B.make()
                    @test same(f, B.SAVED)
                    @test same(B.scaled(1), B.NEWEST) && same(B.scaled(2), B.OLDER)
                    @test f([1., 2.]) == B.SAVED([1., 2.])
                    # The same operation type takes this build's captures.
                    op = A.offset(7)
                    @test typeof(op) === typeof(B.OFFSET)
                    @test op(1) == 8 && B.OFFSET(1) == 4
                    # The same source reads a different global in each package.
                    local_step = A.adjust(5)
                    @test typeof(local_step) === typeof(A.ADJUST)
                    @test local_step(10) == (A === Increase ? 15 : 5)
                    # A program only the common dependency holds still resolves.
                    C = A.PrecompiledPreparedConsumer
                    batch = RK.prepare_batched(C.trajectory; have=C.HAVE,
                                                batched=:position, want=C.WANT)
                    @test same(batch.native, C.BATCH.native)
                    @test owner(RK.compile(:(x -> x + 347))) === RK
                    @test fetch(@async check_default())
                    @test_throws ErrorException RK.with_image_programs(A) do
                        @test check_default()
                        error("interrupted build")
                    end
                    @test RK.with_image_programs(check_default, Main)
                    B.make()
                end
                @test same(result, B.SAVED)
                @test result([2., 3., 4.]) == (B === Increase ? 30 : 28)
                @test check_default()
                """
            @test success(pipeline(
                `$julia --startup-file=no --project=$env -e $order`;
                stdout = stdout, stderr = stderr))
        end
        # Small and large stages call the same worker after load. A new
        # input type is a positive control for the trace.
        if Base.JLOptions().use_pkgimages != 0 && Base.JLOptions().code_coverage == 0
            staged = """
                using PrecompiledPreparedConsumer
                const C = PrecompiledPreparedConsumer
                @assert C.WAS_PRECOMPILED
                offsets = map(-, C.STAGED_OFFSETS)
                for reuse in (true, false)
                    reader = C.staged_reader(reuse)
                    for n in (2, 6, 24)
                        draws = collect(1.0:n)
                        x = only(ARGS) == "dense" ? draws : view(draws, :)
                        @assert reader(x, offsets...) == draws .+ sum(offsets)
                    end
                end
                """
            for layout in ("dense", "view")
                trace = joinpath(env, "staged-$layout.jl")
                @test success(pipeline(
                    `$julia --startup-file=no --threads=4 --project=$env --trace-compile=$trace -e $staged $layout`;
                    stdout = stdout, stderr = stderr))
                entries = filter(readlines(trace)) do line
                    calls = ("ReactiveKernels.BorrowedBatchedKernel{",
                             "ReactiveKernels.GraphReplicatedKernel{",
                             "RuntimeGeneratedFunctions.RuntimeGeneratedFunction{",
                             "typeof(RuntimeGeneratedFunctions.generated_callfunc),")
                    occursin("PrecompiledPreparedConsumer", line) &&
                        any(call -> startswith(line, "precompile(Tuple{" * call), calls)
                end
                if layout == "dense"
                    @test isempty(entries)
                else
                    @test !isempty(entries)
                end
            end
        end
        probe = """
            using Test, ReactiveKernels, PrecompiledPreparedConsumer,
                  ImportedPreparedConsumer
            const C = PrecompiledPreparedConsumer
            @test C.WAS_PRECOMPILED
            @test ImportedPreparedConsumer.WAS_PRECOMPILED
            # Each image keeps the identities its kernels were authored with,
            # in a namespace of its own, and this process allocates in another.
            # A value one image refers to from the other keeps its identity.
            const RK = ReactiveKernels
            const D = ImportedPreparedConsumer
            # In the one-thread image, two positions fill one ordinary chunk.
            raw(r) = r isa RK._KernelSignatureCallable ? r.target : r
            @test C.SCHEDULED_WARMUP == C.SERIAL_WARMUP == [32.0 48.0; 50.0 75.0]
            @test only(raw(C.SCHEDULED).caches)[] === C.SCHEDULED_WARMUP
            @test only(raw(C.ONE_WORKER).caches)[] === C.SERIAL_WARMUP
            @test only(raw(C.TWO_WORKERS).caches)[] === C.SINGLE_WARMUP
            @test C.SINGLE_WARMUP == fill(32.0, 1, 1)
            @test length(raw(C.SCHEDULED).workers) == 1
            @test raw(C.SCHEDULED).schedule.workers == Threads.nthreads()
            @test raw(C.ONE_WORKER).schedule.workers == 1
            @test all(slot -> slot[] === nothing, only(raw(C.SCHEDULED).workers).caches)
            draws = collect(1.0:9)
            data = [-2.0, 3.0, 4.0]
            for reader in (copy(C.SCHEDULED), C.SCHEDULED,
                           C.scheduled(NativeScheduling(; chunk_size=2)))
                result = reader(draws, data)
                @test result == abs2.(data) .* transpose(draws)
                @test length(raw(reader).workers) == Threads.nthreads()
                @test all(w -> any(slot -> slot[] !== nothing, w.caches), raw(reader).workers)
                @test reader(draws .+ 1, data) === result
            end
            inline_result = C.ONE_WORKER(draws, data)
            @test inline_result == abs2.(data) .* transpose(draws)
            @test only(raw(C.ONE_WORKER).caches)[] === inline_result
            @test C.TWO_WORKERS(draws, data) == abs2.(data) .* transpose(draws)
            @test length(raw(C.TWO_WORKERS).workers) == min(2, Threads.nthreads())
            here = RK._VALUE_NAMESPACE[]
            consumer_namespace = first(inputs(C.trajectory)).id.namespace
            derived_namespace = D.TEMPLATE.x.id.namespace
            @test consumer_namespace !== derived_namespace
            @test consumer_namespace !== here && derived_namespace !== here
            @test D.SHARED_INPUT == first(inputs(C.trajectory))
            @test D.SHARED_INPUT.id.namespace === consumer_namespace
            @test D.NAMES[first(inputs(C.trajectory))] === :position
            @test D.NAMES[D.TEMPLATE.x] === :x
            graph = C.pair_grid.graph
            right_id = RK.canon_id(graph, C.pair_grid.right.id)
            # Count to the right location's number, where a new bound plate
            # cache once reused the loaded identity.
            while here.count < right_id.number - 1
                value(:alignment, Float64)
            end
            original_values = copy(graph.values)
            original_recipes = copy(graph.recipes)
            for x in ([-0.7, 0.2, 0.2, 1.1], collect(range(-1.3, 0.8; length=9)))
                saved_x = copy(x)
                bound = prepare(C.pair_grid; bound=(; x))
                for scale in (0.6, 1.2)
                    expected_grid = [scale * exp(-abs(a - b)) for a in x, b in x]
                    @test C.PAIR_GRID(x, scale) ≈ expected_grid
                    @test bound(scale) ≈ expected_grid
                    @test bound(scale) ≈ transpose(bound(scale))
                    @test all(i -> bound(scale)[i, i] ≈ scale, eachindex(x))
                end
                @test x == saved_x
                caches = filter(r -> any(v -> startswith(string(v.name), "bound_plate_"),
                                          r.outputs), bound.plan.recipes)
                @test !isempty(caches)
                @test all(r -> all(v -> !haskey(original_values, v.id), r.outputs), caches)
            end
            @test graph.values == original_values
            @test graph.recipes == original_recipes

            # The builder also extends loaded graphs and composed fragments
            # without overwriting a value retained by either graph.
            copied = RK.Graph(copy(graph.values), copy(graph.recipes),
                              copy(graph.producers), copy(graph.aliases), graph.version)
            fresh_value = value!(copied, :fresh, Float64)
            @test !haskey(original_values, fresh_value.id)
            merged_graph = compose(graph)
            merged_value = value!(merged_graph, :fresh, Float64)
            @test !haskey(original_values, merged_value.id)
            positions = [1.0 2.0; 0.0 0.0]
            schedule = [0.5, 1.0]
            doses = [3.0, 4.0]
            args = (positions, 0.0, schedule, doses)
            expected = ([3.5 4.0; 5.0 6.0], [8.5, 10.0])

            # Instantiate saved pristine/used templates BEFORE any post-load
            # preparation. Copy must reuse the image-owned executable body.
            for template in (C.BORROWED, C.USED_BORROWED,
                             ImportedPreparedConsumer.BORROWED)
                instance = copy(template)
                @test instance.target.native === template.target.native
                @test instance.target.target === template.target.target
                @test code_expr(instance) === code_expr(template)
                @test all(slot[] === nothing for slot in instance.target.caches)
                first = instance([2.0, 3.0], [4.0, 5.0])
                @test first == (curve=[8.0 12.0; 10.0 15.0], total=[18.0, 27.0])
                published = deepcopy(first)
                @test copy(instance)([2.0, 3.0], [4.0, 5.0]; amount=2.0) ==
                    (curve=2 .* published.curve, total=2 .* published.total)
                @test first == published
            end
            @test C.BORROWED_WARMUP ==
                (curve=[6.0 12.0; 8.0 16.0], total=[14.0, 28.0])

            # Call every saved object before constructing anything after load.
            # Re-preparing first would silently repopulate the missing bodies.
            @test last(C.FIRST) ==
                (expected[1][:, 1:1], expected[2][1:1])
            for kernel in (first(C.FIRST), C.BATCH, C.VECTORIZED)
                @test kernel(args...) == expected
                @test Core.Compiler.return_type(kernel, typeof(args)) ===
                    typeof(expected)
                @test batched_ports(kernel) == (:position,)
                @test kernel(positions[:, 1:1], args[2:end]...) ==
                    (expected[1][:, 1:1], expected[2][1:1])
                @test_throws DimensionMismatch kernel(
                    positions[:, 1], args[2:end]...)
            end
            @test C.SCALAR(positions[:, 1], args[2:end]...) ==
                (expected[1][:, 1], expected[2][1])
            @test C.BOUND(positions[:, 1], 0.0, schedule) ==
                (expected[1][:, 1], expected[2][1])
            @test C.WARMUP == expected[1][:, 1:1]
            @test C.WARMED(view(positions, :, :), 0.0, schedule, doses) == expected[1]
            @test C.Nested.BATCH(args...) == expected[2]
            @test ImportedPreparedConsumer.BATCH(args...) == reverse(expected)

            # The image carries the graph's bound preparation from `BOUND`:
            # binding new data after load reuses its compiled residual.
            rebound = prepare(C.trajectory; have = C.HAVE, want = C.WANT,
                              bound = (dose_mgs = [5.0, 6.0],))
            @test rebound.f === C.BOUND.f
            @test rebound(positions[:, 1], 0.0, schedule) == ([5.5, 7.0], 12.5)
            @test C.BOUND(positions[:, 1], 0.0, schedule) ==
                (expected[1][:, 1], expected[2][1])

            # The cache belongs to the image being produced, even for an
            # imported graph or a preparation performed inside a submodule.
            owner(f) = parentmodule(typeof(
                ReactiveKernels._native_generated_function(f)).parameters[2])
            @test owner(C.BATCH.native) === C
            @test owner(C.Nested.BATCH.native) === C
            @test owner(ImportedPreparedConsumer.BATCH.native) ===
                ImportedPreparedConsumer
            @test parentmodule(typeof(
                ReactiveKernels._native_generated_function(C.BATCH.native)).parameters[3]) === C
            # A program of the image comes in a wrapper. The loop of this procedure
            # runs without an exception handler only if preparation reads the
            # program behind it.
            for rows in (C.Rows.METHOD, C.Rows.method())
                callee = only(rows.by_status.calls)
                @test callee isa RK.ProceduresDevice.IntoOperand{2}
                @test owner(callee.kernel.native) === C
                @test rows([1.0 2.0; 3.0 4.0], [5.0, 6.0], 2) == [9.0, 12.0]
            end

            fresh = prepare_batched(C.trajectory; have = C.HAVE,
                                    batched = :position, want = C.WANT)
            @test fresh(args...) == C.BATCH(args...)
            # Fresh lowering gives temporary variables new gensym suffixes.
            normalized(ast) = replace(string(ast), r"#[0-9]+" => "#")
            @test normalized(code_expr(fresh)) == normalized(code_expr(C.BATCH))
            @test inputs(fresh) == inputs(C.BATCH)
            @test outputs(fresh) == outputs(C.BATCH)
            # The image compiled this program, so preparing it after load
            # reuses the image's generated function, and with it the code the
            # image compiled, instead of compiling a new one in every process.
            @test owner(fresh.native) === C
            @test typeof(fresh.native) === typeof(C.BATCH.native)
            # A program no loaded image compiled is compiled here, as before.
            scale = prepare(C.trajectory; have = (:shared,), want = :scale)
            @test scale(0.3) == exp(0.3)
            @test owner(scale.f) === ReactiveKernels
            # Inputs and earlier outputs retain their contents across calls.
            earlier = C.BATCH(args...)
            @test C.BATCH(2 .* positions, args[2:end]...) != earlier
            @test earlier == expected
            @test positions == [1.0 2.0; 0.0 0.0]
            @test schedule == [0.5, 1.0]
            @test doses == [3.0, 4.0]
            println("PRECOMPILED_PREPARED_PASS")
            """
        # Two independent loads rule out a process-local body-cache recovery.
        for threads in (1, 4)
            @test success(pipeline(
                `$julia --startup-file=no --threads=$threads --check-bounds=yes --project=$env -e $probe`;
                stdout = stdout, stderr = stderr))
        end

        # A system image restores every package it holds before any
        # `__init__` runs and runs no package callback for them, so the image's
        # tables are registered by ReactiveKernels' `__init__` from the modules
        # already loaded (snag image-programs-u-6f8857e6). Load the consumer
        # without the callback, as a system image does: a preparation then
        # compiles the image's program again, until the loaded tables are
        # registered as `__init__` registers them.
        restored = """
            using Test, ReactiveKernels
            const RK = ReactiveKernels
            filter!(f -> f !== RK._register_image_programs, Base.package_callbacks)
            using PrecompiledPreparedConsumer
            const C = PrecompiledPreparedConsumer
            @test C.WAS_PRECOMPILED
            table = getglobal(C, RK._IMAGE_PROGRAMS)
            registered() = count(t -> t === table, @atomic RK._LOADED_IMAGE_PROGRAMS.tables)
            owner(f) = parentmodule(typeof(
                RK._native_generated_function(f)).parameters[2])
            fresh() = prepare_batched(C.trajectory; have = C.HAVE,
                                      batched = :position, want = C.WANT)
            args = ([1.0 2.0; 0.0 0.0], 0.0, [0.5, 1.0], [3.0, 4.0])
            @test registered() == 0
            unregistered = fresh()
            @test owner(unregistered.native) === RK
            @test owner(RK.with_image_programs(fresh, C).native) === RK
            RK._register_loaded_image_programs()
            @test registered() == 1
            # Registering again, or from a package callback, adds no copy.
            RK._register_loaded_image_programs()
            RK._register_image_programs(Base.PkgId(C))
            @test registered() == 1
            reused = fresh()
            @test owner(reused.native) === C
            @test typeof(reused.native) === typeof(C.BATCH.native)
            @test reused(args...) == unregistered(args...) == C.BATCH(args...)
            println("RESTORED_IMAGE_PROGRAMS_PASS")
            """
        @test success(pipeline(
            `$julia --startup-file=no --check-bounds=yes --project=$env -e $restored`;
            stdout = stdout, stderr = stderr))

        # A loaded nested-plate law composed into the cells of a plate authored
        # after load. The loading process's count does not include the image's
        # allocations, so it reaches the identities of the law's nested cells.
        # Each backend product composed the law's plates with fresh values
        # separately; once those took the law's own identities, preparation
        # refused the products as different (snag readable-recipe-75581e09).
        composition = """
            using Test, ReactiveKernels
            import ImportedPreparedConsumer: nested_mixture
            const RK = ReactiveKernels
            @kernel event_mixtures(events::Vector{Vector{Bool}},
                    probabilities::Matrix{Float64}, weights::Vector{Float64}) = begin
                scores = plate(events) do observed
                    nested_mixture(observed, probabilities, weights)
                end
                return sum(scores)
            end
            @test RK._owns_array_regions(plan(event_mixtures))
            function plate_value_ids!(ids, graph)
                for r in graph.recipes
                    r.op isa RK._AuthoredPlateOp || continue
                    inner = r.op.kernel.plan.graph
                    union!(ids, keys(inner.values))
                    plate_value_ids!(ids, inner)
                end
                ids
            end
            nested = setdiff(plate_value_ids!(Set{RK.ValueId}(), nested_mixture.graph),
                             keys(nested_mixture.graph.values))
            # Count to just below their numbers, as an ordered suite does.
            first_nested = minimum(id.number for id in nested)
            here = RK._VALUE_NAMESPACE[]
            @test here.count < first_nested - 1
            while here.count < first_nested - 1
                value(:ordered_suite, Float64)
            end
            mixtures = prepare(event_mixtures)
            events = [Bool[1, 0, 1], Bool[0, 0, 1], Bool[1, 1, 1]]
            probabilities = [0.3 0.8; 0.6 0.2; 0.5 0.5]
            weights = [0.4, 0.6]
            expected = sum(events) do observed
                scores = [sum(observed[i] ? log(probabilities[i, k]) :
                              log1p(-probabilities[i, k]) for i in eachindex(observed))
                          for k in axes(probabilities, 2)]
                log(sum(weights .* exp.(scores)))
            end
            @test mixtures(events, probabilities, weights) ≈ expected

            # Values made here, with the numbers of the loaded template's
            # values, wired into that template. Sharing identities made `a`
            # the template's `x` and `b` its `y`: planning `b` from `x` then
            # returned `y` (2x) instead of refusing the missing `a`.
            import ImportedPreparedConsumer: TEMPLATE
            while here.count < TEMPLATE.x.id.number - 1
                value(:ordered_suite, Float64)
            end
            a = value(:a, Float64)
            b = value(:b, Float64)
            @test a.id.number == TEMPLATE.x.id.number && a != TEMPLATE.x
            @test b.id.number == TEMPLATE.y.id.number && b != TEMPLATE.y
            g = compose(TEMPLATE.graph)
            add!(g, (a,) => (b,), v -> v + 100)
            @test g.values[TEMPLATE.x.id] === TEMPLATE.x
            @test prepare(g; have = (TEMPLATE.x,), want = (TEMPLATE.y,))(1.0) == 2.0
            @test prepare(g; have = (a,), want = (b,))(1.0) == 101.0
            @test_throws RK.PlanningError prepare(g; have = (TEMPLATE.x,), want = (b,))
            println("NESTED_LAW_COMPOSITION_PASS")
            """
        @test success(pipeline(
            `$julia --startup-file=no --check-bounds=yes --project=$env -e $composition`;
            stdout = stdout, stderr = stderr))
    end
end
