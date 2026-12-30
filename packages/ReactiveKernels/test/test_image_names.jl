using ReactiveKernels, Test

# Names an expansion draws at run time, beside those a package image holds.
# `gensym` counts from the start again in every process, while an image keeps
# the names its own process drew. A `@traceable` evaluated at run time into a
# module loaded from an image drew the name of one of the image's signature
# constants and failed with "invalid redefinition of constant", and a run-time
# `@kernel` drew the definition token of a source operation in an image's
# graph, so structural CSE took two computations for one (snag
# `traceable-signat-1db73ef2`). The probe steers the count onto the image's
# numbers, so each run-time name is drawn where the image's was. It loads
# ReactiveKernels from this process's environment: only the consumer compiles.
@testset "run-time definitions beside a package image's names" begin
    mktempdir() do dir
        consumer = joinpath(dir, "ImageNamesConsumer")
        mkpath(joinpath(consumer, "src"))
        write(joinpath(consumer, "Project.toml"), """
            name = "ImageNamesConsumer"
            uuid = "3c1f2b8e-5a7d-4e9b-8c61-2f4d9a0b7e15"
            version = "0.1.0"
            [deps]
            ReactiveKernels = "78e9f072-d36b-4c73-b7a3-751b0eb26cf9"
            """)
        write(joinpath(consumer, "src", "ImageNamesConsumer.jl"), """
            module ImageNamesConsumer
            using ReactiveKernels
            const WAS_PRECOMPILED = ccall(:jl_generating_output, Cint, ()) != 0
            # Past the count a process reaches by loading these packages, and
            # each group past what the probe draws before it reaches the next.
            foreach(_ -> gensym(), 1:5000)
            for i in 1:12
                @eval @traceable \$(Symbol(:image_shift, i))(x) = x + \$i
            end
            foreach(_ -> gensym(), 1:20000)
            const IMAGE_KERNEL = @kernel begin
                x::Float64
                a::Float64 = x + 1
                return a
            end
            end
            """)
        probe = raw"""
            using Test, ReactiveKernels, ImageNamesConsumer
            const RK = ReactiveKernels
            const C = ImageNamesConsumer
            number(name) = parse(Int, match(r"#(\d+)$", String(name)).captures[1])
            counter() = number(gensym())
            # Draw gensyms until the last one drawn is `n`; false if it is past.
            function draw_until!(n)
                c = counter()
                while c < n
                    c = counter()
                end
                c == n
            end
            # Since Julia 1.12 code that runs does not see a name defined after it started.
            signatures(m) = Set(n for n in Base.invokelatest(names, m; all = true)
                                if occursin("traceable_signature", String(n)))
            tokens(spec) = Symbol[RK._kernel_source_token(r.op)
                                  for r in kernel_graph(spec).recipes
                                  if r.op isa RK._KernelSourceOp]
            scratch = Module(:ImageNamesScratch)
            @testset "loaded image" begin
                @test C.WAS_PRECOMPILED
                # Run-time `@traceable` methods whose signature constants draw
                # the image's numbers, in the module the image defines.
                @testset "@traceable" begin
                    image = sort!(collect(signatures(C)); by = number)
                    @test length(image) == 12
                    drawn = counter()
                    Core.eval(scratch, :($RK.@traceable shape_shift(x) = x + 0))
                    offset = number(only(signatures(scratch))) - drawn
                    # A definition draws past the image's next numbers, so
                    # each one takes the next number still ahead.
                    hits = 0
                    drawn = counter()
                    for name in image
                        hits == 3 && break
                        number(name) - offset > drawn || continue
                        @test draw_until!(number(name) - offset)
                        hits += 1
                        i = hits
                        before = signatures(C)
                        f = Symbol(:runtime_shift, i)
                        Core.eval(C, :($RK.@traceable $f(x) = x + $(100i)))
                        added = setdiff(signatures(C), before)
                        @test number(only(added)) == number(name)
                        shift = Base.invokelatest(getglobal, C, f)
                        @test Base.invokelatest(shift, 1) == 1 + 100i
                        source = Base.invokelatest(RK._traceable_source, typeof(shift), Int)
                        @test source[4] == Tuple{typeof(shift), Any}
                        drawn = counter()
                    end
                    @test hits == 3
                end
                # A run-time kernel whose token draws the image kernel's number.
                @testset "@kernel" begin
                    image_token = only(tokens(C.IMAGE_KERNEL))
                    drawn = counter()
                    shape = Core.eval(scratch, :($RK.@kernel begin
                        x::Float64
                        b::Float64 = 3x
                        return b
                    end))
                    offset = number(only(tokens(shape))) - drawn
                    @test draw_until!(number(image_token) - offset)
                    runtime = Core.eval(scratch, :($RK.@kernel begin
                        x::Float64
                        b::Float64 = 2x
                        return b
                    end))
                    runtime_token = only(tokens(runtime))
                    @test number(runtime_token) == number(image_token)
                    @test runtime_token !== image_token
                    merged = merge(C.IMAGE_KERNEL, runtime)
                    @test prepare(merged; want = (:a, :b))(3.0) == (4.0, 6.0)
                end

                # The image's own records keep their signatures.
                for i in 1:12
                    f = getglobal(C, Symbol(:image_shift, i))
                    @test RK._traceable_source(typeof(f), Int)[4] == Tuple{typeof(f), Any}
                    @test f(1) == 1 + i
                end
            end
            """
        load_path = join(("@", dir, "@stdlib"), Sys.iswindows() ? ';' : ':')
        julia = Base.julia_cmd()
        command = addenv(
            `$julia --startup-file=no --compiled-modules=yes --project=$(Base.active_project()) -e $probe`,
            "JULIA_LOAD_PATH" => load_path)
        @test success(pipeline(command; stdout = stdout, stderr = stderr))
    end
end
