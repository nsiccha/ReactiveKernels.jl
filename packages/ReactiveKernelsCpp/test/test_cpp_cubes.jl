module CppCubeTests

# Arrays with three axes in `cpp_source`, both runtimes (src/cpp_cubes.jl). Each kernel
# shapes one from a vector, since a port cannot be one, and gives back numbers.
# Every compiled entry is compared with the native kernel on the same inputs, the
# errors included: a BoundsError is status 3 (`std::out_of_range`), a wrong shape
# status 1 (`std::invalid_argument`).

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source
using ReactiveKernels.Procedures
import Eigen_jll

const EIGEN_INCLUDE = get(ENV, "RK_CPP_EIGEN_INCLUDE", joinpath(Eigen_jll.artifact_dir, "include", "eigen3"))
const V = Vector{Float64}

# One element at three positions and at one, and the sizes.
@kernel cube_read(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = reshape(x, r, c, s)
        [A[i, j, k], A[(k - 1) * r * c + (j - 1) * r + i], Float64(length(A)), Float64(size(A, 2)), Float64(size(A, k)), Float64(sum(size(A)))]
    end
end
# A comprehension over three iterators, read as the matrix a Jacobian is read as.
@kernel cube_made(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        vec(reshape([x[a] * b - e for a in 1:r, b in 1:c, e in 1:s], r * c, s) * ones(s))
    end
end
# A slice along every axis, and a matrix of two kept axes.
@kernel cube_slices(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = reshape(x, r, c, s)
        vcat(A[i, j, :], A[i, :, k], A[:, j, k], vec(A[i, :, :]), vec(A[:, j, :]), vec(A[:, :, k]), vec(A[1:end, 1:j, :]))
    end
end
# Writes: an element, a slice along every axis, and an addition to a slice.
@kernel cube_written(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = copy(reshape(x, r, c, s))
        B = similar(A)
        B .= 1.0
        B .-= ones(r, c, s)
        A[i, j, k] = 7.0
        B[i, :, :] = A[i, :, :]
        B[:, j, :] .+= A[:, j, :]
        B[:, :, k] .= 2 .* A[:, :, k] .+ 1.0
        B[i, j, :] .= 0.5
        vec(B .- A)
    end
end
# Loops over the axes, and operands of extents that a broadcast repeats.
@kernel cube_loops(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = Array{Float64,3}(undef, r, c, s)
        for e in axes(A, 3), b in axes(A, 2), a in axes(A, 1)
            A[a, b, e] = x[a] + 10.0 * b + 100.0 * e
        end
        total = 0.0
        for v in A
            total += v
        end
        vcat(vec(A .+ reshape(x, r, c, s)[:, :, 1]), total, sum(A), maximum(A; init = 0.0))
    end
end
# A shape that does not fit, and the extent `:` leaves.
@kernel cube_shapes(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = reshape(x, i, j, :)
        B = zeros(i, j, size(A, 3))
        B[:, :, :] = A
        vec(B .+ 0.0)
    end
end
# A cube in a record, which the portable runtime alone keeps, and one that only
# one branch makes.
@kernel cube_kept(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        kept = (matrix = reshape(x, r, c * s), cube = fill(1.5, r, c, s))
        for pass in 1:3
            cube = pass > i ? kept.cube .* 2.0 : copy(kept.cube)
            kept = (matrix = kept.matrix .+ cube[:, 1, 1], cube = cube)
        end
        vcat(vec(kept.matrix .+ 0.0), vec(kept.cube .+ 0.0))
    end
end
# The value of `.=` is the array it wrote, a Boolean element is a value that later
# writes leave alone, and elements may be of any number type.
@kernel cube_values(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = reshape(x, r, c, s)
        flags = fill(false, r, c, s)
        corner = fill(false, r, c)
        before = flags[i, j, k]
        beside = corner[i, j]
        flags[i, j, k] = true
        corner[i, j] = true
        B = similar(A)
        doubled = sum(B .= 2 .* A)
        moved = sum(B .+= 1.0)
        # The destination and the number are computed once, before any store.
        made = sum(similar(A) .= 2 .* A)
        C = copy(A)
        C .= sum(C)
        C ./= sum(C)
        P = A[:, :, k]
        P[:, 1] .= sum(P)
        vcat(doubled, moved, made, vec(C .+ 0.0), vec(P .+ 0.0), before ? 1.0 : 0.0, beside ? 1.0 : 0.0, Float64(sum(flags)),
            Float64.(vec(Array{Float32}(A))), Float64.(vec(fill(i, r, c, s))), vec(A[[i, 1], :, k]))
    end
end
# Stores of arrays whose shapes fit at some positions alone.
@kernel cube_fits(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = reshape(x, r, c, s)
        B = zeros(r, c, s)
        B[:, :, 1:k] = A
        B[i:i, :, :] = 2 .* reshape(A[i, :, :], 1, c, s)
        vec(B .+ 0.0)
    end
end
# The axis of extent 1 stands elsewhere: no fit from Julia 1.14 on, unless `c` is 1 too.
@kernel cube_skips(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        A = reshape(x, r, c, s)
        B = zeros(r, c, s)
        B[i:i, :, :] = 2 .* reshape(A[i, :, :], c, 1, s)
        vec(B .+ 0.0)
    end
end
# `reshape` and `vec` share the array's storage, which the portable runtime alone can.
@kernel cube_shared(x::V, r::Int64, c::Int64, s::Int64, i::Int64, j::Int64, k::Int64) = begin
    y = begin
        B = copy(reshape(x, r, c, s))
        pages = reshape(B, r * c, s)
        flat = vec(B)
        B[i, j, k] = 5.0
        flat[1] = 9.0
        vcat(vec(pages .+ 0.0), flat, vec(B .+ 0.0))
    end
end


# A method whose open call gives a matrix and its derivatives, an array with three
# axes, which later steps slice along each axis and a kernel reads as a matrix.
@kernel metric_and_slope(q::V) = begin
    metric = [a == b ? 1.0 + q[a]^2 : q[a] * q[b] for a in 1:length(q), b in 1:length(q)]
    slope = [(a == e ? q[b] : 0.0) + (b == e ? q[a] : 0.0) for a in 1:length(q), b in 1:length(q), e in 1:length(q)]
end
@kernel metric_step(q::V, metric::Matrix{Float64}, slope::Array{Float64,3}, page::Matrix{Float64}, row::Matrix{Float64}) = begin
    moved = begin
        flat = reshape(slope, length(q)^2, length(q))
        [q[a] + 0.01 * (metric[a, a] - flat[a, a] + page[a, 1] - row[1, a]) for a in 1:length(q)]
    end
end
const CUBE_METHOD = let open = External(:geometry; inputs = (V,), outputs = (Matrix{Float64}, Array{Float64,3}))
    Procedure(:cube_method; inputs = [:x => V, :r => Int, :c => Int, :s => Int, :i => Int, :j => Int, :k => Int], outputs = :y,
        body = [Call((:metric, :slope), open, (:x,)), Assign(:y, :x),
            Repeat(:r, [ReadSlice(:page, :slope, :i; dimension = 3), ReadSlice(:row, :slope, :j; dimension = 1),
                ReplaceSlice(:slope, :slope, :k, :page; dimension = 2, add = true),
                Call(:y, KernelCallee(metric_step), (:y, :metric, :slope, :page, :row)),
                Call((:metric, :slope), open, (:y,))])])
end
const cube_method = KernelSpec(CUBE_METHOD; externals = (; geometry = metric_and_slope))

const SPECS = (; cube_read, cube_made, cube_slices, cube_written, cube_loops, cube_shapes, cube_kept, cube_values,
    cube_fits, cube_skips, cube_shared, cube_method)
# A record holds a cube, and two names share one, in the portable runtime alone.
const PORTABLE_ONLY = (:cube_kept, :cube_shared, :cube_method)
answer(name) = name === :cube_method ? :result : :y

const CHECKED_RUNTIME = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (...) { return 99; }
}
"""
checked(name) = "extern \"C\" int checked_$name(const double* x, int64_t n, int64_t r, int64_t c, int64_t s, int64_t i, " *
    "int64_t j, int64_t k, double* out, int64_t capacity, int64_t* count) {\n" *
    "  return rk_checked([&] { *count = $name(x, n, r, c, s, i, j, k, out, capacity); });\n}\n"

function compiled(fn, x, sizes, at)
    out, count = V(undef, 512), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Int64, Int64, Int64, Int64, Int64, Ptr{Float64}, Int64, Ref{Int64}),
        x, length(x), sizes[1], sizes[2], sizes[3], at[1], at[2], at[3], out, 512, count)
    status, status == 0 ? out[1:count[]] : nothing
end
function native(f, args...)
    try
        0, f(args...)
    catch error
        error isa BoundsError ? (3, nothing) :
            error isa Union{DimensionMismatch,ArgumentError,DivideError} ? (1, nothing) : rethrow()
    end
end
agree(a, b) = first(a) == first(b) && (first(a) != 0 || isapprox(last(a), last(b); rtol = 1e-14, nans = true))

const SHAPES = ((3, 2, 4), (1, 4, 2), (2, 1, 1), (3, 2, 0))
const POSITIONS = ((1, 1, 1), (2, 1, 2), (3, 2, 4), (1, 4, 2), (0, 1, 1), (1, 3, 1), (1, 1, 5))

@testset "cpp_source: arrays with three axes" begin
    prepared = NamedTuple(name => prepare(SPECS[name]; want = answer(name)) for name in keys(SPECS))
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    for runtime in (:exceptions, :portable)
        names = [name for name in keys(SPECS) if !(runtime === :exceptions && name in PORTABLE_ONLY)]
        sources = String[cpp_source(SPECS[name]; want = answer(name), name, runtime) for name in names]
        runtime === :exceptions && append!(sources, [CHECKED_RUNTIME; map(checked, names)])
        mktempdir() do dir
            source, library = joinpath(dir, "cubes.cpp"), joinpath(dir, "cubes." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? `-fno-exceptions` : ``
            log = joinpath(dir, "warnings.txt")
            # Not every kernel reads every one of the inputs they share.
            run(pipeline(ignorestatus(`$compiler -std=c++17 -O1 -Wall -Wextra -Wno-unused-parameter -isystem $EIGEN_INCLUDE
                -fPIC -shared $flags $source -o $library`); stderr = log))
            warnings = read(log, String)
            isempty(warnings) || println(first(warnings, 3000))
            @test warnings == ""
            handle = Libdl.dlopen(library)
            try
                @testset "$runtime: $name" for name in names
                    fn = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
                    for sizes in SHAPES, at in POSITIONS
                        x = collect(range(-1.0; step = 0.31, length = prod(sizes)))
                        name in (:cube_made, :cube_loops) && isempty(x) && (x = [1.0, 2.0, 3.0])
                        # What `:` leaves of no entries over an extent 0: a DivideError until Julia 1.11, 0 since.
                        name === :cube_shapes && isempty(x) && at[1] * at[2] == 0 && continue
                        got, expected = compiled(fn, x, sizes, at), native(prepared[name], x, sizes..., at...)
                        agree(got, expected) || println("C++ and native differ: ", (; runtime, name, sizes, at, got, expected))
                        @test agree(got, expected)
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# What stays refused names the type, and at an entry the port.
@kernel cube_input(A::Array{Float64,3}) = total = sum(A)
@kernel cube_output(x::V) = A = reshape(x, 2, 2, :)
@kernel cube_two_positions(x::V) = total = reshape(x, 2, 2, :)[1, 2]
@kernel cube_two_called(x::V) = total = getindex(reshape(x, 2, 2, :), 1, 2)
@kernel cube_two_sliced(x::V) = total = sum(getindex(reshape(x, 2, 2, :), :, 1))
@kernel cube_two_stored(x::V) = total = begin
    A = zeros(2, 2, 2)
    A[1, 2] = x[1]
    sum(A)
end

# A scan's outputs would take the three axes, and so would tuples.
@kernel cube_scanned(x::V) = begin
    A = reshape(x, 2, 2, :)
    sums = scan(A; init = 0.0) do carry, a
        (carry + a, carry + a)
    end
    total = sum(sums)
end
@kernel cube_of_complex(x::V) = total = begin
    numbers = complex.(reshape(x, 2, 2, :), 1.0)
    real(numbers[1, 1, 1])
end

@testset "cpp_source: a cube stays inside the kernel" begin
    @test_throws r"shares its storage in Julia" cpp_source(cube_shared; want = :y, runtime = :exceptions)
    for runtime in (:exceptions, :portable)
        for (spec, want, port) in ((cube_input, :total, "A"), (cube_output, :A, "A"))
            text = try cpp_source(spec; want, runtime); "" catch error; sprint(showerror, error) end
            @test occursin("Array{Float64, 3}", text) && occursin("`$port`", text)
        end
        for spec in (cube_two_positions, cube_two_called, cube_two_sliced, cube_two_stored)
            @test_throws r"three positions or at one, not at two" cpp_source(spec; want = :total, runtime)
        end
        @test_throws r"a scan over an array with three axes" cpp_source(cube_scanned; want = :total, runtime)
        @test_throws r"over three axes with elements of type Complex" cpp_source(cube_of_complex; want = :total, runtime)
    end
end

end
