module CppArrayIdentityTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl

@kernel alias(w) = begin
    v = w
    same = v === w
end
@kernel copied(w) = begin
    v = copy(w)
    same = v === w
end
@kernel separate(w) = begin
    a = w .+ 1.0
    b = w .+ 1.0
    different = a !== b
end
@kernel child(w::Vector{Float64}) = begin
    out::Vector{Float64} = 2.0 .* w
end
@kernel shared(w::Vector{Float64}) = begin
    a = child(w)
    b = child(w)
    same = a === b
end
hand_back(w) = w
@kernel forwarded(w) = begin
    v = hand_back(w)
    same = v === w
end
@kernel two_inputs(a, b) = begin
    same = a === b
end
@kernel chosen(w) = begin
    v = sum(w) > 0 ? w : copy(w)
    same = v === w
end
@kernel reassigned(w) = begin
    count = begin
        x = copy(w)
        y = copy(w)
        n = 0
        for i in eachindex(w)
            n += x === y ? 1 : 0
            x = y
        end
        n
    end
end
@kernel selected(w::Vector{Float64}) = begin
    score = begin
        x = copy(w)
        x !== w ? sum(abs2, x) : w[length(w) + 1]
    end
end

const V = Vector{Float64}
const checks = ((alias, :same, :aliases, true), (copied, :same, :copied, false),
                (separate, :different, :separate, true), (shared, :same, :shared, true),
                (forwarded, :same, :forwarded, true))

@testset "C++ array identity" begin
    # The same (data, length) pair can describe two different Julia objects.
    a = [1.0, 2.0]
    GC.@preserve a begin
        b = unsafe_wrap(Vector{Float64}, pointer(a), length(a))
        p = prepare(plan(two_inputs; have = (:a, :b), want = :same))
        @test p(a, a) && !p(a, b)
    end
    @test prepare(plan(reassigned; have = (:w,), want = :count))(a) == 1
    for runtime in (:exceptions, :portable)
        @test_throws r"Julia object identity" cpp_source(two_inputs; have = (:a, :b),
            want = :same, types = (V, V), runtime)
        @test_throws r"Julia object identity" cpp_source(chosen; have = (:w,),
            want = :same, types = (V,), runtime)
        @test_throws r"Julia object identity" cpp_source(reassigned; have = (:w,),
            want = :count, types = (V,), runtime)
        plans = [plan(spec; have = (:w,), want) for (spec, want, _, _) in checks]
        sources = [cpp_source(p; name, runtime, types = (V,))
                   for (p, (_, _, name, _)) in zip(plans, checks)]
        compiler = Sys.which("c++")
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for numerical ABI checks"
            continue
        end
        mktempdir() do dir
            file, library = joinpath(dir, "identity.cpp"), joinpath(dir, "identity." * Libdl.dlext)
            write(file, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (p, (_, _, name, expected)) in zip(plans, checks)
                    f = Libdl.dlsym(handle, name)
                    native = prepare(p)
                    for w in (Float64[], [1.0], [1.0, -0.0, NaN], fill(0.5, 129))
                        before = copy(w)
                        out = Ref(!expected)
                        if runtime === :portable
                            @test ccall(f, Cint, (Ptr{Float64}, Int64, Ref{Bool}), w, length(w), out) == 0
                        else
                            out[] = ccall(f, Bool, (Ptr{Float64}, Int64), w, length(w))
                        end
                        @test out[] === native(w) === expected
                        @test isequal(w, before)
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "identity selects a lazy arm in the ordinary reverse pass" begin
    native = prepare(selected; want = :score)
    source = cpp_source(selected; want = :score, name = :selected,
                        runtime = :portable, gradient = :w)
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            handle = Libdl.dlopen(cpp_library(source; dir))
            try
                f = Libdl.dlsym(handle, :selected_gradient)
                for w in (Float64[], [1.0, -2.0], fill(0.5, 129))
                    before, out, dw = copy(w), Ref(NaN), fill(NaN, length(w))
                    status = ccall(f, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                   w, length(w), out, dw)
                    @test status == 0
                    @test out[] == native(w)
                    @test dw == 2 .* w
                    @test w == before
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
