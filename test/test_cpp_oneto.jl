module CppOneToTests
# `Base.OneTo` in `cpp_source`: `Base.OneTo(n)` is the unit range
# `1:max(n, 0)`, its extent read at run time, and a `Base.OneTo` HAVE crosses
# the record ABI as a `UnitRange` does, by its endpoints, the first of them 1.
# The gradient check runs only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin and clang++-21 and opt-21 are found.
using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source, cpp_header

@kernel oneto_loop(theta::Float64, n::Int64) = result = begin
    s = 0.0
    for j in Base.OneTo(n)
        s += theta * j
    end
    s
end
@kernel oneto_plate(x::Vector{Float64}, n::Int64) = begin
    w = plate(Base.OneTo(n)) do i
        2.0 * x[i]
    end
    total = sum(w)
end
# The stop of an empty `OneTo` is 0, whatever negative count it was given.
@kernel oneto_ends(n::Int64) = result = begin
    r = Base.OneTo(n)
    length(r) + 10 * first(r) + 100 * last(r)
end
@kernel oneto_untyped(n) = result = sum(Base.OneTo(n))
@kernel oneto_slice(x::Vector{Float64}, n::Int64) = result = sum(x[Base.OneTo(n)])

@kernel range_sum(theta::Float64, r) = result = theta * sum(r)
@kernel range_gather(x::Vector{Float64}, r) = begin
    w = plate(eachindex(r)) do i
        x[r[i]]
    end
    total = sum(w)
end
@kernel range_record(theta::Float64, d) = result = theta * sum(d.rows)
range_kind(r::UnitRange) = 1.0
range_kind(r::Base.OneTo) = 2.0
@kernel range_dispatch(r) = result = range_kind(r) * length(r)
@kernel range_lp(q::Float64, x::Vector{Float64}, r) = begin
    w = plate(r) do i
        -0.5 * (q - x[i])^2
    end
    lp = sum(w)
end

struct SumInput
    theta::Float64
    first::Int64
    last::Int64
end
struct UnsignedSumInput{E}
    theta::Float64
    first::E
    last::E
end
struct GatherInput
    x::Ptr{Float64}
    length::Int64
    first::Int64
    last::Int64
end
struct GradientInput
    q::Float64
    x::Ptr{Float64}
    length::Int64
    first::Int64
    last::Int64
end
struct DispatchInput
    first::Int64
    last::Int64
end

const COUNTS = (-3, 0, 1, 2, 17)

@testset "cpp_source: Base.OneTo is a unit range" begin
    Rows = Base.OneTo{Int64}
    rows = NamedTuple{(:rows,),Tuple{Rows}}
    inputs = [cpp_source(range_sum; want = :result, name = :range_sum, types = (Float64, Rows), runtime = :portable),
              cpp_source(range_gather; want = :total, name = :range_gather, types = (Vector{Float64}, Rows),
                         runtime = :portable),
              cpp_source(range_record; want = :result, name = :range_record, types = (Float64, rows),
                         runtime = :portable),
              cpp_source(range_sum; want = :result, name = :range_sum_u64, types = (Float64, Base.OneTo{UInt64}),
                         runtime = :portable),
              cpp_source(range_sum; want = :result, name = :range_sum_u32, types = (Float64, Base.OneTo{UInt32}),
                         runtime = :portable),
              cpp_source(range_dispatch; want = :result, name = :range_dispatch, types = (Rows,), runtime = :portable)]
    # The caller's record is the one a `UnitRange` HAVE has.
    @test cpp_header(inputs[1]) == cpp_header(range_sum; want = :result, name = :range_sum,
        types = (Float64, UnitRange{Int64}), runtime = :portable)
    # A range of another integer type has entries of that type in Julia, and
    # the runtime's endpoints are `int64_t`.
    @test cpp_source(oneto_untyped; want = :result, types = (Int64,)) isa AbstractString
    @test_throws r"`Base.OneTo` of a Int32 is not translated yet" cpp_source(oneto_untyped; want = :result,
        types = (Int32,))

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    x = [0.5 * i^2 - 3 for i in 1:17]
    native_loop, native_ends = prepare(oneto_loop; want = :result), prepare(oneto_ends; want = :result)
    native_plate, native_slice = prepare(oneto_plate; want = :total), prepare(oneto_slice; want = :result)
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(oneto_loop; want = :result, name = :oneto_loop, runtime),
                   cpp_source(oneto_plate; want = :total, name = :oneto_plate, runtime),
                   cpp_source(oneto_ends; want = :result, name = :oneto_ends, runtime),
                   cpp_source(oneto_slice; want = :result, name = :oneto_slice, runtime)]
        runtime === :portable && append!(sources, inputs)
        mktempdir() do dir
            source, library = joinpath(dir, "oneto.cpp"), joinpath(dir, "oneto." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
            # Clang refuses a narrowing endpoint that GCC only warns about.
            clang = Sys.which("clang++")
            clang === nothing || run(`$clang -std=c++17 -fsyntax-only $flags $source`)
            handle = Libdl.dlopen(library)
            try
                entry(name) = Libdl.dlsym(handle, name)
                portable = runtime === :portable
                # An entry's result: the returned value, or the output of a
                # portable entry that returned status 0.
                loop(theta, n) = if portable
                    out = Ref(NaN)
                    @test ccall(entry(:oneto_loop), Cint, (Float64, Int64, Ref{Float64}), theta, n, out) == 0
                    out[]
                else
                    ccall(entry(:oneto_loop), Float64, (Float64, Int64), theta, n)
                end
                ends(n) = if portable
                    out = Ref(Int64(-1))
                    @test ccall(entry(:oneto_ends), Cint, (Int64, Ref{Int64}), n, out) == 0
                    out[]
                else
                    ccall(entry(:oneto_ends), Int64, (Int64,), n)
                end
                over(name, n) = if portable
                    out = Ref(NaN)
                    @test ccall(entry(name), Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}),
                                x, length(x), n, out) == 0
                    out[]
                else
                    ccall(entry(name), Float64, (Ptr{Float64}, Int64, Int64), x, length(x), n)
                end
                for n in COUNTS
                    @test loop(1.5, n) == native_loop(1.5, n)
                    @test ends(n) == native_ends(n)
                    @test over(:oneto_plate, n) ≈ native_plate(x, n)
                    @test over(:oneto_slice, n) ≈ native_slice(x, n)
                end
                portable || return
                # Past the end of `x` the slice is Julia's bounds error.
                out = Ref(NaN)
                @test ccall(entry(:oneto_slice), Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}),
                            x, length(x), 18, out) == 3
                call(name, input) = (out = Ref(NaN); (ccall(entry(name), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                                                            Ref(input), out), out[]))
                for n in (0, 1, 2, 17)
                    r = Base.OneTo(n)
                    @test call(:range_sum, SumInput(1.5, 1, n)) == (0, 1.5 * sum(r))
                    @test call(:range_record, SumInput(1.5, 1, n)) == (0, 1.5 * sum(r))
                    @test call(:range_dispatch, DispatchInput(1, n)) == (0, 2.0 * n)
                    GC.@preserve x begin
                        status, total = call(:range_gather, GatherInput(pointer(x), length(x), 1, n))
                        @test status == 0 && total ≈ sum(x[r])
                    end
                end
                # Endpoints no `Base.OneTo` has are a refused input.
                for (first, last) in ((2, 5), (0, 3), (1, -1))
                    status, value = call(:range_sum, SumInput(1.5, first, last))
                    @test status == 1 && isnan(value)
                end
                # Unsigned endpoints convert to the runtime's `int64_t`, checked.
                for (E, name) in ((UInt64, :range_sum_u64), (UInt32, :range_sum_u32))
                    for n in (0, 1, 17)
                        @test call(name, UnsignedSumInput{E}(1.5, 1, n)) == (0, 1.5 * sum(Base.OneTo(E(n))))
                    end
                    @test call(name, UnsignedSumInput{E}(1.5, 2, 5))[1] == 1
                end
                @test call(:range_sum_u64, UnsignedSumInput{UInt64}(1.5, 1, typemax(UInt64)))[1] == 7
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "cpp_source: static Enzyme reverse of a plate over a Base.OneTo HAVE" begin
    source = cpp_source(range_lp; want = :lp, name = :range_lp, runtime = :portable, gradient = :q,
                        types = (Float64, Vector{Float64}, Base.OneTo{Int64}))
    @test occursin("rk_last", cpp_header(source))
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    mktempdir() do dir
        file, ll, ell, bc = (joinpath(dir, "range_lp" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        library = joinpath(dir, "range_lp." * Libdl.dlext)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            fg, x = Libdl.dlsym(handle, :range_lp_gradient), [0.5, -1.5, 2.0, 0.25]
            lp = prepare(range_lp; want = :lp)
            call(q, first, last) = GC.@preserve x begin
                value, dq = Ref(NaN), Ref(0.0)
                status = ccall(fg, Cint, (Ptr{Cvoid}, Ref{Float64}, Ref{Float64}),
                               Ref(GradientInput(q, pointer(x), length(x), first, last)), value, dq)
                (status, value[], dq[])
            end
            for n in (0, 1, 4), q in (0.75, -2.0)
                status, value, dq = call(q, 1, n)
                @test status == 0
                @test value ≈ lp(q, x, Base.OneTo(n)) atol = 1e-12
                # The closed form, an independent reference.
                @test dq ≈ sum(x[1:n] .- q; init = 0.0) atol = 1e-12
            end
            status, value, _ = call(0.75, 2, 4)
            @test status == 1 && isnan(value)
        finally
            Libdl.dlclose(handle)
        end
    end
end
end
