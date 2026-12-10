module CppMatvecTests
using ReactiveKernels, Test, Libdl, LinearAlgebra
import Enzyme, Eigen_jll
using ReactiveKernels: cpp_source, rk_matvec, rk_matvec_transpose

const EIGEN_INCLUDE = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")
const ROOT = get(ENV, "RK_MATVEC_TEST_OUTPUT", mktempdir())
mkpath(ROOT)

@kernel matvec_loss(A::Matrix{Float64}, x::Vector{Float64}) = begin
    y = A * x
    loss = sum(y .* y)
end
@kernel matvec_transpose_loss(A::Matrix{Float64}, x::Vector{Float64}) = begin
    y = transpose(A) * x
    loss = sum(y .* y)
end
@kernel matvec_float_loss(A::Matrix{Float32}, x::Vector{Float32}) = begin
    y = A * x
    loss = sum(y .* y)
end
# A flat active port also exercises a matrix temporary and its adjoint.
@kernel matvec_flat_loss(a::Vector{Float64}, rows::Int64, cols::Int64, x::Vector{Float64}) = begin
    A = begin
        out = zeros(rows, cols)
        for j in 1:cols, i in 1:rows
            out[i, j] = a[(j - 1) * rows + i]
        end
        out
    end
    y = A * x
    loss = sum(y .* y)
end
# The rule must snapshot this temporary, whose contents change before reverse.
@kernel matvec_snapshot_loss(A::Matrix{Float64}, x::Vector{Float64}) = begin
    loss = begin
        work = copy(A)
        y = work * x
        for i in eachindex(work)
            work[i] += 3.0
        end
        sum(y .* y) + sum(work)
    end
end
@kernel matvec_guarded_loss(A::Matrix{Float64}, x::Vector{Float64}, take::Bool, z::Float64) = begin
    loss = (take ? sum(A * x) : 0.0) + z * z
end
# A retained view starts inside the owned allocation, not at its first byte.
@kernel matvec_view_loss(a::Vector{Float64}, rows::Int64, cols::Int64, x::Vector{Float64}) = begin
    loss = begin
        A = zeros(rows, cols)
        for j in 1:cols, i in 1:rows
            A[i, j] = a[(j - 1) * rows + i]
        end
        work = copy(x)
        y = A * view(work, 2:length(work))
        for i in eachindex(work)
            work[i] += 3.0
        end
        sum(y .* y) + sum(work)
    end
end

loss_builtin(A, x) = sum(abs2, A * x)
loss_owned(A, x) = sum(abs2, rk_matvec(A, x))
loss_transpose_builtin(A, x) = sum(abs2, transpose(A) * x)
loss_transpose_owned(A, x) = sum(abs2, rk_matvec_transpose(A, x))
function native_gradient(f, A, x, mask)
    dA, dx = zero(A), zero(x)
    AA = mask & 1 == 0 ? Enzyme.Const(A) : Enzyme.Duplicated(A, dA)
    XX = mask & 2 == 0 ? Enzyme.Const(x) : Enzyme.Duplicated(x, dx)
    Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, AA, XX)
    dA, dx
end

@testset "owned matrix-vector graphs, ordinary AD reference" begin
    for T in (Float64, Float32), (m, n) in ((0, 0), (0, 3), (3, 0), (1, 1), (2, 5), (5, 2))
        A = reshape(T.(sin.(1:m*n)), m, n)
        original = copy(A)
        for (rule, plain, owned, k) in ((rk_matvec, loss_builtin, loss_owned, n),
                                      (rk_matvec_transpose, loss_transpose_builtin, loss_transpose_owned, m))
            x = T.(cos.(1:k))
            @test owned(A, x) ≈ plain(A, x)
            for mask in 1:3
                expected = native_gradient(plain, A, x, mask)
                actual = native_gradient(owned, A, x, mask)
                @test all(isapprox.(actual, expected))
            end
            @test A == original && x == T.(cos.(1:k))
        end
    end
    @test_throws DimensionMismatch rk_matvec(ones(2, 3), ones(2))
    @test_throws DimensionMismatch rk_matvec_transpose(ones(2, 3), ones(3))
end

# C's records, including runtime extents. The same compiled functions run all
# sizes; no observation count enters the emitted source.
struct MatrixInput{T}
    data::Ptr{T}
    rows::Int64
    cols::Int64
end
struct VectorInput{T}
    data::Ptr{T}
    length::Int64
end
struct Inputs{T}
    A::MatrixInput{T}
    x::VectorInput{T}
end
struct GuardedInputs
    A::MatrixInput{Float64}
    x::VectorInput{Float64}
    take::Bool
    z::Float64
end
function gradient_call(handle, name, A::Matrix{T}, x::Vector{T}) where T
    value, dx = Ref{T}(T(NaN)), fill(T(NaN), length(x))
    ptr = Libdl.dlsym(handle, name)
    status = GC.@preserve A x begin
        inputs = Inputs(MatrixInput(pointer(A), size(A)...), VectorInput(pointer(x), length(x)))
        ccall(ptr, Cint, (Ref{Inputs{T}}, Ref{T}, Ptr{T}), inputs, value, dx)
    end
    status, value[], dx
end

@testset "generated matrix-vector adapters" begin
    specs = ((matvec_loss, :mv), (matvec_transpose_loss, :mt),
             (matvec_float_loss, :mf), (matvec_snapshot_loss, :ms))
    sources = [cpp_source(spec; want = :loss, runtime = :portable, name, gradient = :x)
               for (spec, name) in specs]
    flat = [cpp_source(matvec_flat_loss; want = :loss, runtime = :portable,
                       name = Symbol(:flat_, mask), gradient = ports)
            for (mask, ports) in ((1, :a), (2, :x), (3, (:a, :x)))]
    guarded = cpp_source(matvec_guarded_loss; want=:loss, runtime=:portable, name=:guarded, gradient=:z)
    offset_view = cpp_source(matvec_view_loss; want=:loss, runtime=:portable, name=:offset_view, gradient=:a)
    source = join([sources; flat; guarded; offset_view], "\n")
    @test occursin("#include <Eigen/Core>", source)
    @test occursin("RK_CPP_MATVEC_BLAS", source)
    @test !occursin("__RK_CPP_ERROR_RETURN__", source)
    file = joinpath(ROOT, "matvec.cpp")
    write(file, source)
    write(joinpath(ROOT, "matvec.h"), join(cpp_header.(sources), "\n"))
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    if clang === nothing || opt === nothing || isempty(plugin)
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for backend in ("loop", "eigen", "blas")
            # BLAS is an explicitly linked native option; Eigen and loop need
            # no linear algebra library. Tests fix its thread count externally.
            if backend == "blas"
                probe = joinpath(ROOT, "cblas_probe.cpp")
                write(probe, "#include <cblas.h>\nint main() { double a=1, x=2, y=0; cblas_dgemv(CblasColMajor, CblasNoTrans, 1, 1, 1, &a, 1, &x, 1, 0, &y, 1); return y != 2; }\n")
                available = success(pipeline(`$clang $probe -lblas -o $(joinpath(ROOT, "cblas_probe"))`;
                    stdout=devnull, stderr=joinpath(ROOT, "cblas_probe.log")))
                if !available
                    @test_skip "the optional native backend needs CBLAS headers and an LP64 library (-lblas)"
                    continue
                end
            end
            flags = backend == "loop" ? ["-DRK_CPP_MATVEC_LOOP"] :
                    backend == "blas" ? ["-DRK_CPP_MATVEC_BLAS"] : ["-isystem", EIGEN_INCLUDE]
            library = joinpath(ROOT, backend * ".so")
            ll, ad, bc = (joinpath(ROOT, backend * ext) for ext in (".ll", ".ad.ll", ".bc"))
            run(`$clang -std=c++17 -O2 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops -fPIC -fno-exceptions $flags -S -emit-llvm $file -o $ll`)
            run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ad`;
                         stderr = joinpath(ROOT, backend * ".enzyme.log")))
            run(`$opt -passes=default\<O2\> $ad -o $bc`)
            link = backend == "blas" ? ["-lblas"] : String[]
            run(`$clang -shared -fPIC $bc $link -o $library`)
            if Sys.islinux()
                allocations = joinpath(ROOT, backend * "-allocations")
                driver = joinpath(@__DIR__, "cpp_matvec_allocations.cpp")
                run(`$clang -std=c++17 -O2 -I $ROOT $driver $bc $link -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free -o $allocations`)
                allocation_log = read(`$allocations`, String)
                write(joinpath(ROOT, backend * "-allocations.txt"), allocation_log)
                @test count("live=0", allocation_log) == 6
            else
                @test_skip "allocation tracking needs the Linux linker's --wrap option"
            end
            handle = Libdl.dlopen(library)
            try
                for T in (Float64, Float32), (m, n) in ((0, 0), (0, 3), (3, 0), (1, 1), (2, 5), (5, 2), (17, 33))
                    A = reshape(T.(sin.(1:m*n)), m, n)
                    saved = copy(A)
                    cases = T === Float32 ? ((:mf, false, false),) :
                        ((:mv, false, false), (:mt, true, false), (:ms, false, true))
                    for (name, transposed, snapshot) in cases
                        x = T.(cos.(1:(transposed ? m : n)))
                        y = transposed ? transpose(A) * x : A * x
                        expected_dx = transposed ? A * (2 .* y) : transpose(A) * (2 .* y)
                        expected = sum(abs2, y) + (snapshot ? sum(A .+ 3) : zero(T))
                        for repeat in 1:2
                            status, value, dx = gradient_call(handle, Symbol(name, :_gradient), A, x)
                            @test status == 0
                            @test value ≈ expected
                            @test dx ≈ expected_dx
                            @test A == saved
                        end
                    end
                end
                for (m, n) in ((0, 0), (0, 3), (3, 0), (2, 5), (5, 2))
                    A, x = reshape(sin.(1:m*n), m, n), cos.(1:n)
                    a = vec(A)
                    expected_A, expected_x = native_gradient(loss_builtin, A, x, 3)
                    for mask in 1:3
                        value, dA, dx = Ref(NaN), zeros(length(a)), zeros(n)
                        ptr = Libdl.dlsym(handle, Symbol(:flat_, mask, :_gradient))
                        status = if mask == 3
                            ccall(ptr, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}, Ptr{Float64}),
                                  a, length(a), m, n, x, n, value, dA, dx)
                        else
                            ccall(ptr, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                  a, length(a), m, n, x, n, value, mask == 1 ? dA : dx)
                        end
                        @test status == 0 && value[] ≈ loss_builtin(A, x)
                        mask & 1 != 0 && @test dA ≈ vec(expected_A)
                        mask & 2 != 0 && @test dx ≈ expected_x
                    end
                    extended = cos.(1:(n + 1))
                    v = @view extended[2:end]
                    y = A * v
                    value, dA = Ref(NaN), zeros(length(a))
                    status = ccall(Libdl.dlsym(handle, :offset_view_gradient), Cint,
                        (Ptr{Float64}, Int64, Int64, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                        a, length(a), m, n, extended, length(extended), value, dA)
                    @test status == 0 && value[] ≈ sum(abs2, y) + sum(extended .+ 3)
                    @test dA ≈ vec((2 .* y) * transpose(v))
                end
                # Both matrix inputs are inactive; an untaken product must not
                # read invalid dimensions, while z still has an ordinary adjoint.
                for take in (false, true)
                    A, x = ones(2, 3), ones(take ? 3 : 2)
                    value, dz = Ref(NaN), Ref(NaN)
                    status = GC.@preserve A x begin
                        input = GuardedInputs(MatrixInput(pointer(A), size(A)...),
                            VectorInput(pointer(x), length(x)), take, 2.0)
                        ccall(Libdl.dlsym(handle, :guarded_gradient), Cint,
                            (Ref{GuardedInputs}, Ref{Float64}, Ref{Float64}), input, value, dz)
                    end
                    @test status == 0 && value[] == (take ? 10.0 : 4.0) && dz[] == 4.0
                end
                # Refused dimensions preserve the output and clear derivatives.
                for (name, A, x) in ((:mv_gradient, ones(2, 3), ones(2)),
                                     (:mt_gradient, ones(2, 3), ones(3)))
                    status, value, dx = gradient_call(handle, name, A, x)
                    @test status == 1 && isnan(value) && all(iszero, dx)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
