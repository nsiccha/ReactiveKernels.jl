module IdentityMatrixTests

# An identity matrix in a kernel: `one(A)` of a matrix and an array type called
# with `I` give Julia's matrix in emitted JAX and C++. Each kernel weights the
# entries by a matrix `W` of distinct numbers, so its value depends on every one.

using ReactiveKernels, ReactiveKernelsCpp, Test, LinearAlgebra, Libdl
import Eigen_jll
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

const EIGEN_INCLUDE = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")

@kernel identity_of(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = sum(W .* one(A))
end
@kernel inverse_factor(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = begin
        L = rk_cholesky_lower(A)
        sum(W .* (transpose(L) \ one(A)))
    end
end
@kernel inverse_factor_sizes(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = begin
        L = rk_cholesky_lower(A)
        sum(W .* (transpose(L) \ Matrix{Float64}(I, size(A, 1), size(A, 2))))
    end
end
@kernel rectangular(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = sum(W .* Matrix{Float64}(I, size(W, 1), size(W, 2)))
end
@kernel shape_tuple(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = sum(W .* Array{Float64}(I, size(W)))
end
# Julia's `Matrix(I, m, n)` holds Booleans.
@kernel untyped(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = sum(W .* Matrix(I, size(W, 1), size(W, 2)))
end
# `one` of a triangle is a triangle, so its solve is the triangular one.
@kernel triangular(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = sum(one(LowerTriangular(A)) \ W)
end
@kernel symmetric(A::Matrix{Float64}, W::Matrix{Float64}) = begin
    total = sum(W .* one(Symmetric(A)))
end
@kernel identity_of_vector(x::Vector{Float64}) = begin
    total = one(x)
end
# Rows of different lengths: a padded square block has the identity of its own
# size, whose padding adds nothing.
@kernel function identity_cells(t::Float64, rows::Vector{Vector{Float64}})
    cells = plate(rows) do row
        block = diagm(exp.(t .* row))
        sum(UpperTriangular(block) \ one(block)) + 10.0 * sum(one(block)) +
            100.0 * sum(Matrix{Float64}(I, length(row), length(row)))
    end
    total = sum(cells .* cells)
    return total
end
# A vector in and a number out, for the exception runtime's pointer ABI.
@kernel vector_input(x::Vector{Float64}) = begin
    total = sum(one(x * transpose(x)) * x) + sum(Matrix{Float64}(I, length(x), length(x)))
end

const SQUARE = (; identity_of, inverse_factor, inverse_factor_sizes, triangular, symmetric)
const ANY_SIZE = (; rectangular, shape_tuple, untyped)
weights(m, n) = [0.7i - 1.3j + 0.1i * j for i in 1:m, j in 1:n]
positive(n) = (X = [0.3 * sin(i + 2j) for i in 1:n, j in 1:n]; X * X' + n * I)
native(spec, args...) = prepare(spec; want = :total)(args...)
const POINTS = [(positive(n), weights(n, n)) for n in (0, 1, 2, 5)]
const RECTANGLES = [(zeros(1, 1), weights(m, n)) for (m, n) in ((2, 5), (4, 3), (0, 2))]
const ROWS = [[0.3, -0.7], [0.1, 0.2, -0.4, 1.1], Float64[], [0.9]]

@testset "native values" begin
    A, W = POINTS[3]
    @test native(identity_of, A, W) ≈ tr(W)
    @test native(inverse_factor, A, W) ≈ sum(W .* inv(cholesky(A).U))
    @test_throws DimensionMismatch native(identity_of, zeros(2, 3), zeros(2, 3))
end

@testset "JAX" begin
    sources = map(spec -> jax_source(spec; have = (:A, :W), want = :total), merge(SQUARE, ANY_SIZE))
    @test all(s -> occursin("jnp.eye(", string(s)), sources)
    @test_throws JAXEmissionError jax_source(identity_of_vector; have = (:x,), want = :total)
    cells = jax_source(identity_cells; have = (:t, :rows), want = :total, data = (; rows = ROWS))
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
        return
    end
    # One Python process evaluates every module at every point.
    points = [(name, spec, args) for (specs, inputs) in ((SQUARE, POINTS), (ANY_SIZE, RECTANGLES))
              for (name, spec) in pairs(specs) for args in inputs]
    pair((A, W)) = "(" * _rk_py_input(A) * ", " * _rk_py_input(W) * ")"
    values, step = mktempdir() do dir
        foreach(((name, source),) -> write(joinpath(dir, "$name.py"), source), pairs(merge(sources, (; cells))))
        program = """
            import sys
            sys.path.insert(0, $(_rk_py(dir)))
            import importlib, numpy as np, jax
            def module(name): return importlib.import_module(name)
            for name, args in [$(join(("($(repr(string(name))), $(pair(args)))" for (name, _, args) in points), ", "))]:
                print(repr(float(jax.jit(module(name).kernel)(*args))))
            try: module("identity_of").kernel(np.zeros((2, 3)), np.zeros((2, 3)))
            except Exception as error: assert "defined only for square matrices" in str(error), error
            else: raise AssertionError("a matrix that is not square was accepted")
            cells = module("cells")
            data = cells.prepare_data(rows=$(_rk_py_input(ROWS)))
            value, slope = jax.jit(jax.value_and_grad(lambda t: cells.kernel(t, **data)))(0.4)
            print(repr(float(value)), repr(float(slope)))
            """
        lines = readlines(`$RK_JAX_PYTHON -B -c $program`)
        parse.(Float64, lines[1:length(points)]), parse.(Float64, split(lines[end]))
    end
    @test length(values) == length(points)
    for ((name, spec, args), value) in zip(points, values)
        @test value ≈ native(spec, args...) rtol = 1e-12
    end
    f = prepare(identity_cells; want = :total)
    @test step[1] ≈ f(0.4, ROWS) rtol = 1e-12
    @test step[2] ≈ (f(0.4 + 1e-5, ROWS) - f(0.4 - 1e-5, ROWS)) / 2e-5 rtol = 1e-8
end

# The portable record ABI: two matrices, one number.
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
port(x::Matrix{Float64}) = MatrixIn(pointer(x), size(x)...)

@testset "C++" begin
    source(name, spec) = cpp_source(spec; want = :total, name, runtime = :portable)
    sources = map(source, keys(merge(SQUARE, ANY_SIZE)), merge(SQUARE, ANY_SIZE))
    # The matrix itself needs no Eigen; the size stays a run-time value.
    @test !occursin("Eigen", source(:identity_of, identity_of))
    @test_throws CppEmissionError cpp_source(identity_of_vector; want = :total, runtime = :portable)
    exceptions = cpp_source(vector_input; want = :total, name = :vector_input, runtime = :exceptions)
    compiler = Sys.which("c++")
    if compiler === nothing || !isdir(EIGEN_INCLUDE)
        @test_skip "a C++17 compiler and Eigen's headers are needed for numerical checks"
        return
    end
    mktempdir() do dir
        file, library = joinpath(dir, "identity.cpp"), joinpath(dir, "identity." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions -isystem $EIGEN_INCLUDE $file -o $library`)
        handle = Libdl.dlopen(library)
        function call(name, args...)
            out, inputs = Ref(NaN), Ref(map(port, args))
            GC.@preserve args begin
                status = ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), inputs, out)
            end
            status, out[]
        end
        for (specs, points) in ((SQUARE, POINTS), (ANY_SIZE, RECTANGLES)), (name, spec) in pairs(specs), args in points
            status, value = call(name, args...)
            @test status == 0
            @test value ≈ native(spec, args...) rtol = 1e-12
        end
        # Not square: DimensionMismatch, status 1.
        @test first(call(:identity_of, zeros(2, 3), zeros(2, 3))) == 1
        Libdl.dlclose(handle)
        # The exception runtime's translation is a source of its own.
        file, library = joinpath(dir, "exceptions.cpp"), joinpath(dir, "exceptions." * Libdl.dlext)
        write(file, exceptions)
        run(`$compiler -std=c++17 -O2 -fPIC -shared $file -o $library`)
        handle = Libdl.dlopen(library)
        for x in ([0.5, -2.0, 4.0], Float64[])
            value = ccall(Libdl.dlsym(handle, :vector_input), Cdouble, (Ptr{Cdouble}, Int64), x, length(x))
            @test value ≈ native(vector_input, x) rtol = 1e-14
        end
        Libdl.dlclose(handle)
    end
end

end
