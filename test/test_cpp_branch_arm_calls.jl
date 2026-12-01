module CppBranchArmCallTests

using ReactiveKernels, Test, Libdl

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

end
