module TryFactorizationTests

# `rk_try_cholesky_lower` and `rk_try_triangular_solve` (src/cholesky.jl): one
# set of cases on every target. Native Julia is checked against LinearAlgebra,
# then JAX (one matrix, a batch with failed lanes, host preparation), the
# portable C++ runtime and WebAssembly are compared with native Julia: the same
# `ok`, the same entries after a failure, and the same factor and solution to
# rounding where it succeeds. Targets whose tools are missing are skipped
# (`jax_python.jl`, `test_cpp_linear_algebra.jl`). The nonallocating kernels
# are in `test_nonallocating_ownership.jl`.

using ReactiveKernels, Test, Libdl, LinearAlgebra
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme, Eigen_jll
include("jax_python.jl")

@kernel try_factor(A::Matrix{Float64}) = begin
    (L, ok) = rk_try_cholesky_lower(A)
end
# A chain of both: a failed factor makes the solve report failure.
@kernel try_solve(A::Matrix{Float64}, b::Vector{Float64}) = begin
    (L, factored) = rk_try_cholesky_lower(A)
    (z, ok) = rk_try_triangular_solve(L, b)
end
@kernel try_upper(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    (Z, ok) = rk_try_triangular_solve(UpperTriangular(A), B)
end
@kernel try_transposed(A::Matrix{Float64}, b::Vector{Float64}) = begin
    (z, ok) = rk_try_triangular_solve(transpose(LowerTriangular(A)), b)
end
# A method that keeps its previous factor when the new matrix has none.
@kernel try_metric(A::Matrix{Float64}, previous::Matrix{Float64}, b::Vector{Float64}) = begin
    (L, ok) = rk_try_cholesky_lower(A)
    factor = ok ? L : LowerTriangular(previous)
    loss = sum(abs2, factor \ b)
end
# A method that takes another branch after a failure.
@kernel try_loss(A::Matrix{Float64}, b::Vector{Float64}) = begin
    (L, factored) = rk_try_cholesky_lower(A)
    (z, ok) = rk_try_triangular_solve(L, b)
    loss = ok ? sum(abs2, z) + L[1, 1] : sum(abs2, b) + A[1, 1]
end

# Symmetric and well conditioned, with a NaN in every upper entry, which the
# factorization must not read. `n = 40` takes the libraries' blocked code.
function spd(n)
    A = [i == j ? 1.0 + i / n : 0.4 / (n * (1 + abs(i - j))) for i in 1:n, j in 1:n]
    for j in 1:n, i in 1:(j - 1)
        A[i, j] = NaN
    end
    A
end
function failing(n, pivot, value)
    A = spd(n)
    A[pivot, pivot] = value
    A
end
vector(n) = collect(range(0.5; step = -0.37, length = n))
const SUCCEED = [spd(n) for n in (1, 3, 8, 40)]
const FAIL = [fill(0.0, 1, 1), fill(-1.0, 1, 1), fill(NaN, 1, 1), failing(3, 1, 0.0),
              failing(3, 3, -2.0), failing(8, 5, NaN), failing(40, 37, -1.0), [1.0 NaN; 1.0 1.0]]
const CASES = [SUCCEED; FAIL]
close(a, b) = size(a) == size(b) && isapprox(a, b; rtol = 1e-10, atol = 1e-11)
# Equal after a failure, entry by entry with NaN equal to NaN; else to rounding.
same(ok, a, b) = ok ? close(a, b) : isequal(a, b)
failed_factor(n) = [i >= j ? NaN : 0.0 for i in 1:n, j in 1:n]
# The derivative of the branch `try_loss` takes after a failure.
fallback_gradient(A, b) = ([i == j == 1 ? 1.0 : 0.0 for i in axes(A, 1), j in axes(A, 2)], 2b)
# Whether elimination meets a pivot that is exactly zero, or NaN.
function zero_or_nan_pivot(A)
    F = [i >= j ? A[i, j] : 0.0 for i in axes(A, 1), j in axes(A, 2)]
    _, info = LAPACK.potrf!('L', F)
    pivot = info == 0 ? NaN : F[info, info]
    isnan(pivot) || pivot == 0
end
loss_reference(A, b) = sum(abs2, cholesky(Symmetric(A, :L)).L \ b) + cholesky(Symmetric(A, :L)).L[1, 1]

const factor = prepare(try_factor; want = (:L, :ok))
const solve = prepare(try_solve; want = (:z, :ok))
const upper = prepare(try_upper; want = (:Z, :ok))
const transposed = prepare(try_transposed; want = (:z, :ok))
const metric = prepare(try_metric; want = :loss)
const loss = prepare(try_loss; want = :loss)

@testset "success as a value: native Julia" begin
    for A in CASES
        n, b, before = size(A, 1), vector(size(A, 1)), copy(A)
        L, ok = @inferred rk_try_cholesky_lower(A)
        z, solved = @inferred rk_try_triangular_solve(L, b)
        @test isequal(A, before)
        @test ok === solved === any(isequal(A), SUCCEED)
        if ok
            @test L == rk_cholesky_lower(A) && z == L \ b
            @test close(Matrix(L), Matrix(cholesky(Symmetric(A, :L)).L))
        else
            @test_throws PosDefException rk_cholesky_lower(A)
            @test isequal(parent(L), failed_factor(n)) && isequal(z, fill(NaN, n))
        end
        @test isequal(Matrix(factor(A)[1]), Matrix(L)) && factor(A)[2] === ok
        @test isequal(solve(A, b), (z, ok))
    end
    @test rk_try_cholesky_lower(zeros(0, 0)) == (LowerTriangular(zeros(0, 0)), true)
    @test_throws ArgumentError rk_try_cholesky_lower(zeros(2, 3))
    @test_throws DimensionMismatch rk_try_triangular_solve(LowerTriangular(ones(2, 2)), ones(3))
    # Element types are those of `\`, after a failure too.
    for (T, b) in ((Float32[2 0; 1 4], Float32[1, 2]), ([2 0; 1 4], [1, 2]), ([2 0; 1 4], Float32[1 2; 3 4]))
        x, ok = rk_try_triangular_solve(LowerTriangular(T), b)
        T[1, 1] = 0
        y, failed = rk_try_triangular_solve(LowerTriangular(T), b)
        @test ok && !failed && typeof(x) === typeof(y) && all(isnan, y) && size(y) == size(b)
    end
end

@testset "success as a value: ordinary reverse" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for A in CASES
        n, b = size(A, 1), vector(size(A, 1))
        g = gradient(a -> loss(a, b), backend, A)
        gb = gradient(b -> loss(A, b), backend, b)
        if last(rk_try_cholesky_lower(A))
            @test loss(A, b) ≈ loss_reference(A, b)
            h = 1e-6
            for (i, j) in unique([(1, 1), (n, 1), (n, n)])
                E = zeros(n, n)
                E[i, j] = h
                @test g[i, j] ≈ (loss_reference(A + E, b) - loss_reference(A - E, b)) / 2h rtol = 1e-5 atol = 1e-7
            end
            @test all(iszero, triu(g, 1))
        else
            # The other branch's derivative, with nothing from the factor.
            @test isequal(loss(A, b), sum(abs2, b) + A[1, 1]) && gb == 2b
            if zero_or_nan_pivot(A)
                # Enzyme's reverse of a failed `potrf!` turns the discarded
                # factor's zero adjoint into NaN
                # (`benchmark/enzyme_failed_potrf_mwe.jl`).
                @test_broken g == first(fallback_gradient(A, b))
            else
                @test g == first(fallback_gradient(A, b))
            end
        end
    end
end

@testset "success as a value: JAX" begin
    source = jax_source(try_factor; want = (:L, :ok))
    # One emitted body whatever the matrix, and no check that raises.
    @test occursin("symmetrize_input=False", source.text) && !occursin("positive definite", source.text)
    hosted = [jax_source(try_solve; have = (:A, :b), want = (:z, :ok), data = (; A)) for A in (first(SUCCEED), last(FAIL))]
    @test hosted[1].text == hosted[2].text
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            sources = (; factor = source, solve = jax_source(try_solve; want = (:z, :ok)),
                       upper = jax_source(try_upper; want = (:Z, :ok)),
                       transposed = jax_source(try_transposed; want = (:z, :ok)),
                       metric = jax_source(try_metric; want = :loss), loss = jax_source(try_loss; want = :loss),
                       hosted = first(hosted))
            for (name, src) in pairs(sources)
                write(joinpath(dir, string(name) * ".py"), src)
            end
            program = """
                import importlib.util, pathlib
                import jax, jax.numpy as jnp, numpy as np
                def load(name):
                    spec = importlib.util.spec_from_file_location(name, pathlib.Path($(_rk_py(dir))) / (name + '.py'))
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    return m
                factor, solve, upper, transposed, metric, loss, hosted = map(load,
                    ('factor', 'solve', 'upper', 'transposed', 'metric', 'loss', 'hosted'))
                def same(got, expected, ok):
                    got, expected = np.asarray(got), np.asarray(expected)
                    assert got.shape == expected.shape, (got.shape, expected.shape)
                    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-11, equal_nan=True)
                    ok or np.testing.assert_array_equal(got, expected)
                """
            backend = AutoEnzyme(; mode = Enzyme.Reverse)
            loss_gradient(A, b) = last(rk_try_cholesky_lower(A)) ?
                (gradient(a -> loss(a, b), backend, A), gradient(b -> loss(A, b), backend, b)) :
                fallback_gradient(A, b)
            for A in CASES
                n = size(A, 1)
                b = vector(n)
                L, ok = rk_try_cholesky_lower(A)
                z, _ = rk_try_triangular_solve(L, b)
                g, gb = loss_gradient(A, b)
                program *= """
                    A, b, ok = $(_rk_py_input(A)), $(_rk_py_input(b)), $(_rk_py(ok))
                    L, got = jax.jit(factor.kernel)(A)
                    assert got.dtype == jnp.bool_ and bool(got) == ok
                    same(L, $(_rk_py_input(Matrix(L))), ok)
                    z, got = jax.jit(solve.kernel)(A, b)
                    assert bool(got) == ok
                    same(z, $(_rk_py_input(z)), ok)
                    z, got = jax.jit(hosted.kernel)(b=b, **hosted.prepare_data(A=A))
                    assert bool(got) == ok
                    same(z, $(_rk_py_input(z)), ok)
                    value, (g, gb) = jax.jit(jax.value_and_grad(loss.kernel, argnums=(0, 1)))(A, b)
                    np.testing.assert_allclose(value, $(_rk_py(loss(A, b))), rtol=1e-11, equal_nan=True)
                    np.testing.assert_allclose(g, $(_rk_py_input(g)), rtol=1e-9, atol=1e-11)
                    np.testing.assert_allclose(gb, $(_rk_py_input(gb)), rtol=1e-9, atol=1e-11)
                    """
            end
            # A batch: failed lanes beside lanes that succeed. Each lane's
            # value, flag and gradient are those of the lane alone.
            lanes = [failing(3, 1, 0.0), spd(3), failing(3, 3, -2.0), 2 .* spd(3), failing(3, 2, NaN)]
            b, previous = vector(3), [2.0 0 0; 1 3 0; 0.5 0.25 1.5]
            program *= """
                As = np.stack([$(join(_rk_py_input.(lanes), ", "))])
                b, previous = $(_rk_py_input(b)), $(_rk_py_input(previous))
                oks = $(_rk_py([last(rk_try_cholesky_lower(A)) for A in lanes]))
                Ls, got = jax.jit(jax.vmap(factor.kernel))(As)
                assert got.tolist() == oks
                same(Ls, np.stack([$(join((_rk_py_input(Matrix(first(rk_try_cholesky_lower(A)))) for A in lanes), ", "))]), True)
                values = jax.jit(jax.vmap(lambda A: metric.kernel(A, previous, b)))(As)
                np.testing.assert_allclose(values, $(_rk_py([metric(A, previous, b) for A in lanes])), rtol=1e-11)
                values, g = jax.jit(jax.vmap(jax.value_and_grad(loss.kernel), in_axes=(0, None)))(As, b)
                np.testing.assert_allclose(values, $(_rk_py([loss(A, b) for A in lanes])), rtol=1e-11)
                np.testing.assert_allclose(g, np.stack([$(join((_rk_py_input(first(loss_gradient(A, b))) for A in lanes), ", "))]), rtol=1e-9, atol=1e-11)
                """
            for U in (UpperTriangular([2.0 1; 0 4]), UpperTriangular([2.0 1; 0 0]), UpperTriangular([NaN 1; 0 4]))
                B = [1.0 2 3; 4 5 6]
                A = Matrix(U)
                Z, ok = rk_try_triangular_solve(U, B)
                lower = Matrix(transpose(U))
                z, _ = rk_try_triangular_solve(U, B[:, 1])
                program *= """
                    Z, got = jax.jit(upper.kernel)($(_rk_py_input(A)), $(_rk_py_input(B)))
                    assert bool(got) == $(_rk_py(ok))
                    same(Z, $(_rk_py_input(Z)), $(_rk_py(ok)))
                    z, got = jax.jit(transposed.kernel)($(_rk_py_input(lower)), $(_rk_py_input(B[:, 1])))
                    assert bool(got) == $(_rk_py(ok))
                    same(z, $(_rk_py_input(z)), $(_rk_py(ok)))
                    """
            end
            program *= """
                try:
                    jax.block_until_ready(factor.kernel(np.zeros((2, 3))))
                except Exception as e:
                    assert 'needs a square matrix' in str(e), str(e)
                else:
                    raise AssertionError('a matrix that is not square did not raise')
                jax.effects_barrier()
                print('success as a value in JAX passed')
                """
            script = joinpath(dir, "check.py")
            write(script, program)
            @test success(pipeline(`$RK_JAX_PYTHON $script`; stdout, stderr))
        end
    end
end

# --- C++ and WebAssembly -------------------------------------------------------

const EIGEN_INCLUDE = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct VectorIn; data::Ptr{Float64}; length::Int64; end
struct MatrixOut; data::Ptr{Float64}; capacity::Int64; rows::Int64; cols::Int64; end
struct VectorOut; data::Ptr{Float64}; capacity::Int64; length::Int64; end
port(x::Matrix{Float64}) = MatrixIn(pointer(x), size(x)...)
port(x::Vector{Float64}) = VectorIn(pointer(x), length(x))

# `(status, value, ok)` of an entry with an array output and a Bool output.
function call(handle, name, ::Type{O}, args...) where {O}
    buffer = fill(-99.0, 2048)
    inputs = Ref(map(port, args))
    GC.@preserve args buffer begin
        empty = O === MatrixOut ? MatrixOut(pointer(buffer), 2048, -1, -1) : VectorOut(pointer(buffer), 2048, -1)
        out = Ref((empty, 0x07))
        status = ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, out)
        status == 0 || return status, nothing, nothing
        r, ok = out[]
        value = O === MatrixOut ? reshape(buffer[1:(r.rows * r.cols)], r.rows, r.cols) : buffer[1:r.length]
        @assert ok in (0x00, 0x01)
        return status, value, ok == 0x01
    end
end

const ENTRIES = [cpp_entry(spec; want, name) for (spec, want, name) in (
    (try_factor, (:L, :ok), :try_factor), (try_solve, (:z, :ok), :try_solve),
    (try_upper, (:Z, :ok), :try_upper), (try_transposed, (:z, :ok), :try_transposed),
    (try_loss, :loss, :try_loss), (try_metric, :loss, :try_metric))]

@testset "success as a value: C++" begin
    @test_throws CppEmissionError cpp_source(try_factor; want = :L, runtime = :exceptions)
    compiler = Sys.which("c++")
    if compiler === nothing || !isdir(EIGEN_INCLUDE)
        @test_skip "a C++17 compiler and Eigen's headers are needed"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            write(file, join(getfield.(ENTRIES, :source), "\n"))
            run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions -isystem $EIGEN_INCLUDE $file -o $library`)
            handle = Libdl.dlopen(library)
            for A in CASES
                b = vector(size(A, 1))
                L, ok = rk_try_cholesky_lower(A)
                z, _ = rk_try_triangular_solve(L, b)
                status, value, got = call(handle, :try_factor, MatrixOut, A)
                @test status == 0 && got === ok && same(ok, value, Matrix(L))
                status, value, got = call(handle, :try_solve, VectorOut, A, b)
                @test status == 0 && got === ok && same(ok, value, z)
            end
            for A in ([2.0 1; 0 4], [2.0 1; 0 0], [NaN 1; 0 4])
                B = [1.0 2 3; 4 5 6]
                Z, ok = upper(A, B)
                status, value, got = call(handle, :try_upper, MatrixOut, A, B)
                @test status == 0 && got === ok && same(ok, value, Z)
                lower = Matrix(transpose(A))
                z, ok = transposed(lower, B[:, 1])
                status, value, got = call(handle, :try_transposed, VectorOut, lower, B[:, 1])
                @test status == 0 && got === ok && same(ok, value, z)
            end
            # A wrong shape is an argument error, status 1, not a failure.
            @test first(call(handle, :try_factor, MatrixOut, zeros(2, 3))) == 1
            @test first(call(handle, :try_solve, VectorOut, spd(3), vector(2))) == 1
            Libdl.dlclose(handle)
        end
    end
end

@testset "success as a value: WebAssembly" begin
    sysroot = get(ENV, "RK_WASI_SYSROOT", "")
    node = Sys.which("node")
    clang, clangxx = Sys.which("clang-21"), Sys.which("clang++-21")
    wasmld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
    if isempty(sysroot) || node === nothing || clang === nothing || clangxx === nothing || wasmld === nothing
        @test_skip "the WebAssembly build needs RK_WASI_SYSROOT, clang-21, clang++-21, wasm-ld and Node"
    else
        mktempdir() do dir
            target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
            cxx = [target; "-nostdinc++"; "-isystem"; joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1");
                   "-fno-exceptions"; "-std=c++17"; "-O2"; "-isystem"; EIGEN_INCLUDE]
            write(joinpath(dir, "unit.cpp"), join(getfield.(ENTRIES, :source), "\n"))
            run(`$clangxx $cxx -c $(joinpath(dir, "unit.cpp")) -o $(joinpath(dir, "kernel.o"))`)
            bindings = cpp_wasm_bindings(ENTRIES)
            write(joinpath(dir, "shim.c"), bindings.c)
            write(joinpath(dir, "bindings.mjs"), bindings.js)
            run(`$clang $target -O2 -c $(joinpath(dir, "shim.c")) -o $(joinpath(dir, "shim.o"))`)
            lib = joinpath(sysroot, "lib", "wasm32-wasip1")
            wasm = joinpath(dir, "module.wasm")
            run(`$wasmld --no-entry -o $wasm $(joinpath(dir, "kernel.o")) $(joinpath(dir, "shim.o"))
                 $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`)
            js(x::Float64) = isnan(x) ? "NaN" : repr(x)
            js(x::Vector) = "[" * join(js.(x), ", ") * "]"
            js(x::Matrix) = "{ data: " * js(vec(x)) * ", rows: $(size(x, 1)), cols: $(size(x, 2)) }"
            cases = [A for A in CASES if size(A, 1) <= 8]
            write(joinpath(dir, "driver.mjs"), """
            import { readFileSync } from 'node:fs';
            import { bind } from './bindings.mjs';
            const module = await WebAssembly.compile(readFileSync(process.argv[2]));
            const imports = {};
            for (const { module: m, name } of WebAssembly.Module.imports(module)) {
              imports[m] ??= {};
              imports[m][name] = () => { throw new Error(`import \${m}.\${name} called`); };
            }
            const rk = bind((await WebAssembly.instantiate(module, imports)).exports);
            for (const [A, b] of [$(join(("[$(js(A)), $(js(vector(size(A, 1))))]" for A in cases), ", "))]) {
              const f = rk.try_factor({ A }), s = rk.try_solve({ A, b });
              console.log([Number(f.ok), Number(s.ok), ...f.L.data, ...s.z].map(v => v.toPrecision(17)).join(' '));
            }
            """)
            lines = readlines(`$node $(joinpath(dir, "driver.mjs")) $wasm`)
            for (A, line) in zip(cases, lines)
                n = size(A, 1)
                L, ok = rk_try_cholesky_lower(A)
                z, _ = rk_try_triangular_solve(L, vector(n))
                values = parse.(Float64, split(line))
                @test values[1] == values[2] == ok
                @test same(ok, reshape(values[3:(2 + n^2)], n, n), Matrix(L)) && same(ok, values[(3 + n^2):end], z)
            end
            @test length(lines) == length(cases)
        end
    end
end

end
