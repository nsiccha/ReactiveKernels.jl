module CppBranchArmCallTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl

# A kernel called inside a lazy arm is prepared once and applied there; the
# splicer does not reach into an arm.
@kernel scaled_shift(u::Float64, v::Float64) = begin
    w = u * v + 1
end
@kernel guarded_call(x::Float64, a::Float64) = begin
    # The else arm takes log(x): running it for x <= 0 would be a domain error.
    result = x <= 0 ? 0.0 : scaled_shift(log(x), a)
end
@kernel guarded_block(x::Float64, a::Float64) = begin
    result = if x <= 0
        0.0
    elseif x < 1
        scaled_shift(log(x), a) - 1
    else
        scaled_shift(log(x), a)
    end
end
@kernel guarded_and(x::Float64, a::Float64) = begin
    result = x > 0 && scaled_shift(log(x), a) > 1
end

# A law whose endpoint calls a sibling endpoint in place inside a lazy arm: the
# sibling is a prepared child of that arm. Constructing the law and calling the
# endpoint inside another lazy arm splices the endpoint, with that child, into
# the outer arm's source as embedded objects.
@kernel shifted(location::Float64, scale::Float64) = begin
    standardized(x::Float64)::Float64 = (x - location) / scale
    squared(x::Float64)::Float64 = begin
        z::Float64 = scale == 0 ? 0.0 : standardized(x)
        z * z
    end
end
@kernel guarded_law(x::Float64, a::Float64, b::Float64) = begin
    result = x <= 0 ? 0.0 : shifted(a, b).squared(log(x))
end

# The same law called inside an authored loop: the endpoint is spliced into the
# loop's block, and the block's generated body embeds execution copies of the
# endpoint's branch and of the prepared child in its arm. The second kernel
# also puts the call in a lazy arm of its own inside the loop.
@kernel looped_law(a::Float64, b::Float64, n::Int64) = begin
    result = begin
        total = 0.0
        for t in 1:n
            total += shifted(a, b).squared(log(1.0 * t))
        end
        total
    end
end
@kernel guarded_looped_law(a::Float64, b::Float64, n::Int64) = begin
    result = begin
        total = 0.0
        for t in 1:n
            # The else arm takes log(a - t): running it for t >= a would be a
            # domain error.
            total += t >= a ? 0.25 : shifted(a, b).squared(log(a - t))
        end
        total
    end
end
# The looping kernel called as a recipe: its block becomes a recipe of the
# caller's plan, with its source.
@kernel called_looped_law(a::Float64, b::Float64, n::Int64) = begin
    result = 2 * looped_law(a, b, n)
end
# The looping kernel called inside another loop: its block is embedded as one
# operation, whose provenance must keep its own embedded children's source.
@kernel nested_looped_law(a::Float64, b::Float64, n::Int64) = begin
    result = begin
        total = 0.0
        for k in 1:n
            total += looped_law(a, b, k)
        end
        total
    end
end

@kernel deeply_nested_law(a::Float64, b::Float64, n::Int64) = begin
    result = begin
        total = 0.0
        for k in 1:n
            total += nested_looped_law(a, b, k)
        end
        total
    end
end
@kernel nested_guarded_law(a::Float64, b::Float64, n::Int64) = begin
    result = begin
        total = 0.0
        for k in 1:n
            total += guarded_looped_law(a, b, k)
        end
        total
    end
end

@testset "C++ emission of a law endpoint called inside a lazy branch arm" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native = prepare(guarded_law; want = :result)
        for runtime in (:exceptions, :portable)
            source = cpp_source(guarded_law; want = :result, name = :guarded_law, runtime)
            mktempdir() do dir
                file = joinpath(dir, "law.cpp"); library = joinpath(dir, "law." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fn = Libdl.dlsym(handle, :guarded_law)
                    out = Ref(-7.0)
                    # x <= 0 must not reach log(x); a zero scale takes the
                    # endpoint's own guarded arm instead of its prepared child.
                    for x in (-2.0, 0.0, 0.25, 1.0, 7.5), a in (-1.5, 0.5), b in (0.0, 0.4, 3.0)
                        value = if runtime === :portable
                            @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), x, a, b, out) == 0
                            out[]
                        else
                            ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), x, a, b)
                        end
                        @test value === native(x, a, b)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "C++ emission of a kernel call inside a lazy branch arm" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        specs = ((guarded_call, :guarded_call, Cdouble), (guarded_block, :guarded_block, Cdouble),
                 (guarded_and, :guarded_and, Bool))
        native = Dict(name => prepare(spec; want = :result) for (spec, name, _) in specs)
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(spec; want = :result, name, runtime) for (spec, name, _) in specs)
            mktempdir() do dir
                file = joinpath(dir, "arms.cpp"); library = joinpath(dir, "arms." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, call_portable, call_default) in (
                            (:guarded_call,
                             (fn, x, a) -> (out = Ref(-7.0); (ccall(fn, Cint, (Cdouble, Cdouble, Ref{Cdouble}), x, a, out), out[])),
                             (fn, x, a) -> (Cint(0), ccall(fn, Cdouble, (Cdouble, Cdouble), x, a))),
                            (:guarded_block,
                             (fn, x, a) -> (out = Ref(-7.0); (ccall(fn, Cint, (Cdouble, Cdouble, Ref{Cdouble}), x, a, out), out[])),
                             (fn, x, a) -> (Cint(0), ccall(fn, Cdouble, (Cdouble, Cdouble), x, a))),
                            (:guarded_and,
                             (fn, x, a) -> (out = Ref(false); (ccall(fn, Cint, (Cdouble, Cdouble, Ref{Bool}), x, a, out), out[])),
                             (fn, x, a) -> (Cint(0), ccall(fn, Bool, (Cdouble, Cdouble), x, a))))
                        fn = Libdl.dlsym(handle, name)
                        # x <= 0 selects the arm without the call. A status of 0
                        # there shows the other arm did not run: its log(x)
                        # would report a math domain error.
                        for x in (-2.0, 0.0, 0.25, 1.0, 7.5), a in (-1.5, 0.5, 3.0)
                            status, value = runtime === :portable ? call_portable(fn, x, a) : call_default(fn, x, a)
                            @test status == 0
                            @test value === native[name](x, a)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "C++ emission of a law endpoint called inside an authored loop" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        specs = ((looped_law, :looped_law), (guarded_looped_law, :guarded_looped_law),
                 (called_looped_law, :called_looped_law),
                 (nested_looped_law, :nested_looped_law),
                 (deeply_nested_law, :deeply_nested_law),
                 (nested_guarded_law, :nested_guarded_law))
        native = Dict(name => prepare(spec; want = :result) for (spec, name) in specs)
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(spec; want = :result, name, runtime) for (spec, name) in specs)
            mktempdir() do dir
                file = joinpath(dir, "loops.cpp"); library = joinpath(dir, "loops." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    call = runtime === :portable ?
                        (fn, a, b, n) -> (out = Ref(-7.0); (ccall(fn, Cint, (Cdouble, Cdouble, Int64, Ref{Cdouble}), a, b, n, out), out[])) :
                        (fn, a, b, n) -> (Cint(0), ccall(fn, Cdouble, (Cdouble, Cdouble, Int64), a, b, n))
                    for (_, name) in specs
                        fn = Libdl.dlsym(handle, name)
                        # A zero scale takes the endpoint's guarded arm, not its
                        # prepared child. For n > a the guarded kernel reaches
                        # t >= a: a status of 0 there shows the arm with
                        # log(a - t) did not run.
                        for a in (0.5, 2.5, 4.0), b in (0.0, 0.4, 3.0), n in (0, 1, 6, 16)
                            status, value = call(fn, a, b, n)
                            @test status == 0
                            @test value === native[name](a, b, n)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# Source metadata must survive a copied plan, while native compilation still
# shares execution copies rather than carrying these build-specific plans.
@testset "nested source provenance survives copying and keeps runtime loops" begin
    p = plan(deeply_nested_law; want = :result)
    kernel = prepare(p)
    copied = deepcopy(kernel)
    @test copied(2.5, 0.4, 3) === kernel(2.5, 0.4, 3)
    @test typeof(copied.f) === typeof(kernel.f)
    for runtime in (:exceptions, :portable)
        source = cpp_source(p; name = :deeply_nested_law, runtime)
        @test cpp_source(copied.plan; name = :deeply_nested_law, runtime) == source
        # One emitted body runs all lengths; no exemplar supplies a trip count.
        @test count("for (", source) >= 3
        for n in (0, 1, 16)
            @test isfinite(kernel(2.5, 0.4, n))
            @test cpp_source(p; name = :deeply_nested_law, runtime) == source
        end
    end
end

end
