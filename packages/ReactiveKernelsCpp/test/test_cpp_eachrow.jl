module CppEachRowTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, Enzyme

@kernel row_squares(Y::Matrix{Float64}, mu::Vector{Float64}) = begin
    rows = eachrow(Y)
    squares = plate(rows) do row
        sum(abs2, row .- mu)
    end
    total::Float64 = sum(squares)
    return total
end

# The row's type selects a method. Its entries must still come from the
# original matrix when the call becomes a separate C++ function.
@traceable function distance(y::AbstractVector, m::AbstractVector)
    s = 0.0
    for j in firstindex(y):length(y)
        s += abs2(y[j] - m[j])
    end
    return s
end

@kernel paired(Y::Matrix{Float64}, q::Vector{Float64}) = begin
    M = 1.5 .* reshape(q, :, size(Y, 2))
    squares = plate(eachrow(Y), eachrow(M)) do y, m
        distance(y, m)
    end
    total::Float64 = sum(squares)
    return total
end

@kernel columns(Y::Matrix{Float64}, q::Vector{Float64}) = begin
    M = reshape(q, size(Y, 1), :) .+ 0.5
    squares = plate(eachcol(Y), eachcol(M)) do y, m
        distance(y, m)
    end
    total::Float64 = sum(squares)
    return total
end

@kernel computed(q::Vector{Float64}, m::Int64, n::Int64) = begin
    M = reshape(q, m, n)
    scores = plate(eachrow(M)) do y
        isempty(y) ? 0.0 : y[begin] + 2.0 * y[end]
    end
    total::Float64 = sum(scores)
    return total
end

@kernel selected(q::Vector{Float64}, m::Int64, n::Int64) = begin
    M = reshape(q, m, n)
    total::Float64 = Float64(length(eachrow(transpose(M))[1]))
    return total
end

# Portable entries with matrix inputs take a record of array descriptors.
struct Inputs
    Y::Tuple{Ptr{Float64},Int64,Int64}
    q::Tuple{Ptr{Float64},Int64}
end

function check_entry(handle, name, spec, Y, q, reverse)
    native = prepare(spec)
    expected = native(Y, q)
    oldY, oldq = copy(Y), copy(q)
    out = Ref(NaN)
    GC.@preserve Y q begin
        args = Ref(Inputs((pointer(Y), size(Y)...), (pointer(q), length(q))))
        @test ccall(Libdl.dlsym(handle, name), Cint, (Ref{Inputs}, Ref{Float64}), args, out) == 0
        @test out[] ≈ expected
        if reverse
            dq = fill(NaN, length(q))
            grad = Libdl.dlsym(handle, Symbol(name, :_gradient))
            @test ccall(grad, Cint, (Ref{Inputs}, Ref{Float64}, Ptr{Float64}), args, out, dq) == 0
            @test out[] ≈ expected
            @test dq ≈ only(Enzyme.gradient(Enzyme.Reverse, x -> native(Y, x), q))
        end
    end
    @test Y == oldY && q == oldq
end

@testset "matrix slices in a plate" begin
    cases = (; row_squares, paired, columns)
    reverse = !any(isnothing, cpp_library_tools())
    sources = [cpp_source(spec; name, runtime = :portable, gradient = reverse ? active : ())
               for ((name, spec), active) in zip(pairs(cases), (:mu, :q, :q))]
    @test all(s -> occursin("for (int64_t rk_plate_index", s), sources)
    reverse || @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    if Sys.which("c++") !== nothing || cpp_library_tools().clang !== nothing
        Libdl.dlopen(cpp_library(join(sources, "\n"))) do handle
            Y = [0.2 0.1; -0.3 0.5; 0.8 -0.2; 0.4 0.9]
            check_entry(handle, :row_squares, row_squares, Y, [0.1, 0.2], reverse)
            # One compiled entry serves all sizes, including a singleton on
            # either side and a plate with no cells.
            for (r, c, k) in ((4, 2, 4), (2, 5, 1), (1, 3, 5), (0, 3, 0), (17, 7, 17))
                A = reshape(sin.(1:r*c), r, c)
                q = cos.(1:k*c)
                check_entry(handle, :paired, paired, A, q, reverse)
                check_entry(handle, :columns, columns, permutedims(A), q, reverse)
            end
            check_entry(handle, :row_squares, row_squares, zeros(3, 0), Float64[], reverse)
            q = ones(6)
            @test_throws DimensionMismatch prepare(paired)(Y, q)
            GC.@preserve Y q begin
                args = Ref(Inputs((pointer(Y), size(Y)...), (pointer(q), length(q))))
                out = Ref(-1.0)
                @test ccall(Libdl.dlsym(handle, :paired), Cint, (Ref{Inputs}, Ref{Float64}), args, out) == 1
                @test out[] == -1.0
            end
        end
    else
        @test_skip "a C++17 compiler is needed"
    end
end

@testset "matrix computed in the kernel" begin
    for runtime in (:portable, :exceptions)
        reverse = runtime === :portable && !any(isnothing, cpp_library_tools())
        source = cpp_source(computed; runtime, name = :computed, gradient = reverse ? :q : ())
        @test occursin("for (int64_t rk_plate_index", source)
        runtime === :portable && (source *= "\n" * cpp_source(selected; runtime, name = :selected))
        if Sys.which("c++") === nothing && cpp_library_tools().clang === nothing
            @test_skip "a C++17 compiler is needed"
            continue
        end
        Libdl.dlopen(cpp_library(source; exceptions = runtime === :exceptions)) do handle
            f = Libdl.dlsym(handle, :computed)
            for (m, n) in ((2, 5), (0, 4), (1, 1), (3, 0), (9, 2))
                q = sin.(1:m*n)
                out = Ref(NaN)
                if runtime === :portable
                    @test ccall(f, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}),
                                q, length(q), m, n, out) == 0
                    if reverse
                        grad = Libdl.dlsym(handle, :computed_gradient)
                        dq = fill(NaN, length(q))
                        @test ccall(grad, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                                    q, length(q), m, n, out, dq) == 0
                        native = prepare(computed)
                        @test dq ≈ only(Enzyme.gradient(Enzyme.Reverse, x -> native(x, m, n), q))
                    end
                    g = Libdl.dlsym(handle, :selected)
                    len = Ref(-1.0)
                    @test ccall(g, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}),
                                q, length(q), m, n, len) == (n == 0 ? 3 : 0)
                    @test len[] == (n == 0 ? -1 : m)
                else
                    out[] = ccall(f, Float64, (Ptr{Float64}, Int64, Int64, Int64), q, length(q), m, n)
                end
                @test out[] ≈ prepare(computed)(q, m, n)
            end
        end
    end
end

end
