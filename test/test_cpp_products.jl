module CppProductTests

# Products of two matrices, and of a triangle and a vector, in the portable C++
# runtime: values and ordinary reverse with Eigen, the built-in loops and an
# optional CBLAS, against native Julia. `test_cpp_matvec.jl` has the plain
# matrix-vector product.

using ReactiveKernels, Test, Libdl, LinearAlgebra
import Enzyme, Eigen_jll
using ReactiveKernels: cpp_source, rk_matmul, rk_matmul_left, rk_matmul_right,
    rk_triangle_vector, rk_triangle_transpose_vector

const V = Vector{Float64}
const EIGEN_INCLUDE = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")

# Nonlinear in each entry, and different for each position.
@traceable function bent(y)
    t = 0.0
    for i in 1:length(y)
        t = 0.9 * t + 0.1 * i * y[i] * y[i] + sin(y[i])
    end
    t
end

@kernel k_product(a::V, b::V, m::Int64, k::Int64, n::Int64) = begin
    r = bent(vec(reshape(a, m, k) * reshape(b, k, n)))
end
@kernel k_left(a::V, b::V, m::Int64, k::Int64, n::Int64) = begin
    r = bent(vec(transpose(reshape(a, k, m)) * reshape(b, k, n)))
end
@kernel k_right(a::V, b::V, m::Int64, k::Int64, n::Int64) = begin
    r = bent(vec(reshape(a, m, k) * transpose(reshape(b, n, k))))
end
# The rule must keep what this temporary holds when it is multiplied.
@traceable function overwritten(A, B)
    work = copy(A)
    C = work * B
    for i in eachindex(work)
        work[i] += 3.0
    end
    bent(vec(C)) + bent(vec(work))
end
@kernel k_overwritten(a::V, b::V, m::Int64, k::Int64, n::Int64) = begin
    r = overwritten(reshape(a, m, k), reshape(b, k, n))
end
@kernel k_unequal(a::V, b::V, m::Int64, k::Int64, n::Int64) = begin
    r = bent(vec(reshape(a, m, k) * reshape(b, n, k)))
end
@kernel k_lower(a::V, b::V, m::Int64) = begin r = bent(LowerTriangular(reshape(a, m, m)) * b) end
@kernel k_upper(a::V, b::V, m::Int64) = begin r = bent(UpperTriangular(reshape(a, m, m)) * b) end
# The product is a step of the kernel itself, inside a dotted call.
@kernel k_step(a::V, b::V, m::Int64) = begin
    A = reshape(a, m, m)
    y = 0.5 .+ LowerTriangular(A) * b
    r = bent(y)
end
@kernel k_lower_transposed(a::V, b::V, m::Int64) = begin
    r = bent(transpose(LowerTriangular(reshape(a, m, m))) * b)
end
@kernel k_upper_transposed(a::V, b::V, m::Int64) = begin
    r = bent(transpose(UpperTriangular(reshape(a, m, m))) * b)
end
@kernel k_named(a::V, b::V, m::Int64) = begin
    L = LowerTriangular(reshape(a, m, m))
    y = L * b
    r = bent(y .+ L * y)
end
# A triangle times a matrix reads the wrapper's value, as before.
@kernel k_triangle_matrix(a::V, b::V, m::Int64) = begin
    r = bent(vec(LowerTriangular(reshape(a, m, m)) * (reshape(a, m, m) .+ 1.0)) .* sum(b))
end
@kernel k_not_square(a::V, b::V, m::Int64) = begin r = bent(LowerTriangular(reshape(a, m, 1)) * b) end

const PRODUCTS = (; k_product, k_left, k_right, k_overwritten)
const TRIANGLES = (; k_lower, k_upper, k_step, k_lower_transposed, k_upper_transposed, k_named, k_triangle_matrix)

# The same sums written as loops, which Enzyme.jl differentiates as they are.
function times(A, B, keep = (i, l) -> true)
    C = zeros(size(A, 1), size(B, 2))
    for j in axes(B, 2), l in axes(B, 1), i in axes(A, 1)
        keep(i, l) && (C[i, j] += A[i, l] * B[l, j])
    end
    C
end
turned(A) = [A[j, i] for i in axes(A, 2), j in axes(A, 1)]
reference(::Val{:k_product}, a, b, m, k, n) = bent(vec(times(reshape(a, m, k), reshape(b, k, n))))
reference(::Val{:k_left}, a, b, m, k, n) = bent(vec(times(turned(reshape(a, k, m)), reshape(b, k, n))))
reference(::Val{:k_right}, a, b, m, k, n) = bent(vec(times(reshape(a, m, k), turned(reshape(b, n, k)))))
reference(::Val{:k_overwritten}, a, b, m, k, n) = reference(Val(:k_product), a, b, m, k, n) + bent(a .+ 3.0)
column(b) = reshape(b, :, 1)
reference(::Val{:k_lower}, a, b, m) = bent(vec(times(reshape(a, m, m), column(b), >=)))
reference(::Val{:k_upper}, a, b, m) = bent(vec(times(reshape(a, m, m), column(b), <=)))
reference(::Val{:k_step}, a, b, m) = bent(0.5 .+ vec(times(reshape(a, m, m), column(b), >=)))
reference(::Val{:k_lower_transposed}, a, b, m) = bent(vec(times(turned(reshape(a, m, m)), column(b), <=)))
reference(::Val{:k_upper_transposed}, a, b, m) = bent(vec(times(turned(reshape(a, m, m)), column(b), >=)))
function reference(::Val{:k_named}, a, b, m)
    A = reshape(a, m, m)
    y = times(A, column(b), >=)
    bent(vec(y .+ times(A, y, >=)))
end
reference(::Val{:k_triangle_matrix}, a, b, m) =
    bent(vec(times(reshape(a, m, m), reshape(a, m, m) .+ 1.0, >=)) .* sum(b))
function reference_gradient(name, a, b, sizes)
    da, db = zero(a), zero(b)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(reference), Enzyme.Active,
        Enzyme.Const(Val(name)), Enzyme.Duplicated(a, da), Enzyme.Duplicated(b, db), Enzyme.Const.(sizes)...)
    da, db
end

@testset "The rules' native values" begin
    for T in (Float64, Float32), (m, k, n) in ((0, 2, 3), (2, 0, 3), (1, 1, 1), (3, 4, 2))
        A, B = reshape(T.(sin.(1:m*k)), m, k), reshape(T.(cos.(1:k*n)), k, n)
        @test rk_matmul(A, B, m) ≈ vec(A * B)
        @test rk_matmul_left(permutedims(A), B, m) ≈ vec(A * B)
        @test rk_matmul_right(A, permutedims(B), m) ≈ vec(A * B)
        S, x = reshape(T.(sin.(1:n*n)), n, n), T.(cos.(1:n))
        @test rk_triangle_vector(S, x, true) ≈ LowerTriangular(S) * x
        @test rk_triangle_vector(S, x, false) ≈ UpperTriangular(S) * x
        @test rk_triangle_transpose_vector(S, x, true) ≈ transpose(LowerTriangular(S)) * x
        @test rk_triangle_transpose_vector(S, x, false) ≈ transpose(UpperTriangular(S)) * x
    end
end

@testset "Generated products and their reverse" begin
    kernels = merge(PRODUCTS, TRIANGLES)
    sources = [cpp_source(k; want = :r, name, runtime = :portable, gradient = (:a, :b)) for (name, k) in pairs(kernels)]
    refused = [cpp_source(k; want = :r, name, runtime = :portable) for (name, k) in pairs((; k_unequal, k_not_square))]
    @test occursin("linalg_matmul<false, false>", sources[1])
    # A triangle written in the product is read from its matrix.
    @test all(i -> occursin("linalg_triangle_vector", sources[i]), 5:10)
    @test !any(i -> occursin("linalg_triangle<double>(rk_context", sources[i]), 5:7)
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    if clang === nothing || opt === nothing || isempty(plugin)
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            write(joinpath(dir, "cblas.cpp"), "#include <cblas.h>\nint main() { return 0; }\n")
            blas = success(pipeline(`$clang $(joinpath(dir, "cblas.cpp")) -lblas -o $(joinpath(dir, "cblas"))`;
                                    stdout = devnull, stderr = devnull))
            @testset "$backend" for backend in (blas ? ("eigen", "loop", "blas") : ("eigen", "loop"))
                # A triangle's value reads Eigen whatever multiplies it.
                flags = ["-isystem", EIGEN_INCLUDE, (backend == "loop" ? ["-DRK_CPP_MATVEC_LOOP"] :
                    backend == "blas" ? ["-DRK_CPP_MATVEC_BLAS"] : String[])...]
                file, ll, ad, bc, library = (joinpath(dir, backend * ext)
                    for ext in (".cpp", ".ll", ".ad.ll", ".bc", "." * Libdl.dlext))
                write(file, join([sources; refused], "\n"))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $flags -S -emit-llvm $file -o $ll`)
                run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ad`;
                             stderr = joinpath(dir, "enzyme.log")))
                run(`$opt -passes=default\<O2\> $ad -o $bc`)
                run(`$clang -shared -fPIC $bc $(backend == "blas" ? ["-lblas"] : String[]) -o $library`)
                handle = Libdl.dlopen(library)
                try
                    @testset "$name" for name in keys(PRODUCTS)
                        for sizes in ((0, 2, 3), (2, 0, 3), (2, 3, 0), (1, 1, 1), (2, 3, 4), (5, 4, 3), (17, 9, 11))
                            m, k, n = sizes
                            a, b = sin.(1.0:m*k), cos.(1.0:k*n)
                            value, da, db = Ref(NaN), fill(NaN, length(a)), fill(NaN, length(b))
                            @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                                (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Int64, Int64, Int64, Ref{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                                a, length(a), b, length(b), m, k, n, value, da, db) == 0
                            @test value[] ≈ prepare(kernels[name]; want = :r)(a, b, m, k, n)
                            @test all(isapprox.((da, db), reference_gradient(name, a, b, sizes); rtol = 1e-10, atol = 1e-12))
                        end
                    end
                    @testset "$name" for name in keys(TRIANGLES)
                        for m in (0, 1, 2, 5, 23), infinite in (false, true)
                            infinite && !(name in (:k_lower, :k_lower_transposed)) && continue
                            a, b = sin.(1.0:m*m), cos.(1.0:m)
                            value, da, db = Ref(NaN), fill(NaN, length(a)), fill(NaN, length(b))
                            finite = copy(a)
                            # Above a lower triangle nothing is read.
                            infinite && for j in 1:m, i in 1:j-1
                                a[(j-1)*m+i] = Inf
                            end
                            @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                                (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                                a, length(a), b, length(b), m, value, da, db) == 0
                            @test value[] ≈ prepare(kernels[name]; want = :r)(a, b, m)
                            @test all(isapprox.((da, db), reference_gradient(name, finite, b, (m,)); rtol = 1e-10, atol = 1e-12))
                        end
                    end
                    # Julia's DimensionMismatch is status 1.
                    out = Ref(NaN)
                    @test_throws DimensionMismatch prepare(k_unequal; want = :r)(ones(6), ones(12), 2, 3, 4)
                    @test ccall(Libdl.dlsym(handle, :k_unequal), Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Int64, Int64, Int64, Ref{Cdouble}),
                                ones(6), 6, ones(12), 12, 2, 3, 4, out) == 1
                    @test_throws DimensionMismatch prepare(k_not_square; want = :r)(ones(3), ones(1), 3)
                    @test ccall(Libdl.dlsym(handle, :k_not_square), Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}),
                                ones(3), 3, ones(1), 1, 3, out) == 1
                    @test isnan(out[])
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
