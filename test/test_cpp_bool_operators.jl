module CppBoolOperatorTests

# `&`, `|` and `xor` of Bool operands are Bool in Julia, while C++ promotes
# `bool & bool` to `int`. The emitted expression keeps Julia's Bool, so a
# portable store (`rk_cpp::store<T>` deduces `T` from the array and the value)
# and every binding of it see `bool` (snag `portable-c-store-442bb5d8`).

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source

@kernel mask_and(a::Vector{Float64}, b::Vector{Float64}) = begin
    result = (a .> 0.5) .& (b .> 0.5)
end
@kernel mask_or(a::Vector{Float64}, b::Vector{Float64}) = begin
    result = (a .> 0.5) .| (b .> 0.5)
end
@kernel mask_xor(a::Vector{Float64}, b::Vector{Float64}) = begin
    result = xor.(a .> 0.5, b .> 0.5)
end
@kernel mask_selected(a::Vector{Float64}, b::Vector{Float64}) = begin
    both = (a .> 0.5) .& (b .> 0.5)
    result = ifelse.(both, 1.0, 0.0)
end
@kernel mask_written(a::Vector{Float64}, b::Vector{Float64}) = begin
    result = begin
        m = zeros(Bool, length(a))
        for i in eachindex(a)
            m[i] = ((a[i] > 0.5) & (b[i] > 0.5)) | xor(a[i] < 0.0, b[i] < 0.0)
        end
        m
    end
end
@kernel scalar_and(x::Bool, y::Bool) = begin
    result = x & y
end
@kernel scalar_or(x::Bool, y::Bool) = begin
    result = x | y
end
@kernel scalar_xor(x::Bool, y::Bool) = begin
    result = xor(x, y)
end

const MASKS = (mask_and = mask_and, mask_or = mask_or, mask_xor = mask_xor,
               mask_selected = mask_selected, mask_written = mask_written)
const SCALARS = (scalar_and = scalar_and, scalar_or = scalar_or, scalar_xor = scalar_xor)
const FIXTURES = (
    ([0.0, 1.0, 1.0, -1.0, 0.7, -0.2], [1.0, 1.0, 0.0, -2.0, 0.2, 0.9]),
    ([0.9], [0.0, 1.0, -1.0]),
    ([0.0, 1.0, -1.0], [0.9]),
    (Float64[], Float64[]),
)

function sources(runtime)
    prefix = runtime === :portable ? :bp_ : :be_
    [cpp_source(spec; want=:result, name=Symbol(prefix, name), runtime)
     for (name, spec) in pairs(merge(MASKS, SCALARS))]
end

function compiled(f, runtime)
    compiler = Sys.which("c++")
    compiler === nothing && return @test_skip "a C++17 compiler is needed for compiled Bool operator checks"
    mktempdir() do dir
        source, library = joinpath(dir, "bool.cpp"), joinpath(dir, "bool." * Libdl.dlext)
        write(source, join(sources(runtime), "\n"))
        flags = runtime === :portable ? `-fno-exceptions` : ``
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ Bool &, | and xor keep Julia's Bool" begin
    # The C++ operation is cast back to bool, as Julia's result type.
    @test occursin("static_cast<bool>((", cpp_source(scalar_and; want=:result, runtime=:portable))

    compiled(:portable) do handle
        for (name, spec) in pairs(MASKS), (a, b) in FIXTURES
            pointer = Libdl.dlsym(handle, Symbol(:bp_, name))
            expected = prepare(spec; want=:result)(a, b)
            T = eltype(expected)
            out, count = fill(T === Bool ? true : -99.0, length(expected)), Ref(Int64(-1))
            @test ccall(pointer, Cint,
                (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{T}, Int64, Ref{Int64}),
                a, length(a), b, length(b), out, length(out), count) == 0
            @test count[] == length(expected)
            @test out == expected
        end
        for (name, spec) in pairs(SCALARS), x in (false, true), y in (false, true)
            expected = prepare(spec; want=:result)(x, y)
            value = Ref(!expected)
            @test ccall(Libdl.dlsym(handle, Symbol(:bp_, name)), Cint,
                        (Bool, Bool, Ref{Bool}), x, y, value) == 0
            @test value[] === expected
        end
    end

    compiled(:exceptions) do handle
        for (name, spec) in pairs(MASKS), (a, b) in FIXTURES
            expected = prepare(spec; want=:result)(a, b)
            T = eltype(expected)
            out = fill(T === Bool ? true : -99.0, length(expected))
            @test ccall(Libdl.dlsym(handle, Symbol(:be_, name)), Int64,
                (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{T}, Int64),
                a, length(a), b, length(b), out, length(out)) == length(expected)
            @test out == expected
        end
        for (name, spec) in pairs(SCALARS), x in (false, true), y in (false, true)
            @test ccall(Libdl.dlsym(handle, Symbol(:be_, name)), Bool, (Bool, Bool), x, y) ===
                  prepare(spec; want=:result)(x, y)
        end
    end
end

end # module
