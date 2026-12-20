module CppAxesTests
# `axes(x, d)` and `axes(x)` in `cpp_source`: `axes(x, d)` is the range
# `1:size(x, d)`, its extent read at run time, and `axes(x)` the tuple of
# those ranges. A plate over `axes(v, 1)` is how a graph iterates a vector's
# positions (an HSGP's spectral weights, one per frequency).
# The gradient check runs only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin and clang++-21 and opt-21 are found.
using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source

@kernel axes_weights(omega2::Vector{Float64}, rho::Float64) = begin
    w = plate(axes(omega2, 1)) do b
        exp(-0.25 * rho^2 * omega2[b])
    end
    total = sum(w)
end

# Loops over a matrix's axes, its axes tuple, and a dimension known only at
# run time: past a vector's or matrix's rank the axis is `1:1`, below 1 it is
# a bounds error.
@kernel axes_loops(x::Vector{Float64}, m::Int64, d::Int64) = begin
    result = begin
        A = fill(1.0, length(x), m)
        s = 0.0
        for j in axes(A, 2)
            for i in axes(A, 1)
                s += x[i] * j * A[i, j]
            end
        end
        columns = axes(A)[2]
        s + length(columns) + 10 * length(axes(x, d)) + 100 * length(axes(A, d))
    end
end

@kernel axes_lp(q::Vector{Float64}, omega2::Vector{Float64}) = begin
    w = plate(axes(omega2, 1)) do b
        q[2] * exp(-0.25 * q[1]^2 * omega2[b])
    end
    lp = sum(w)
end

@kernel cell_axes(rows::Vector{Int64}, cols::Vector{Int64}, scales::Vector{Float64},
                  height::Int64, width::Int64) = begin
    sizes = plate(eachindex(rows)) do index
        matrix = fill(0.0, rows[index], cols[index])
        scale = fill(0.0, height, width)
        pair = Base.Broadcast.broadcast_shape(axes(matrix), axes(scale))
        scalar = Base.Broadcast.broadcast_shape(axes(matrix), axes(scales[index]))
        shape = Base.Broadcast.broadcast_shape(axes(scales[index]), pair, scalar)
        length(shape[1]) + 100 * length(shape[2])
    end
    total = sum(sizes)
end

@kernel range_axes(start::Int64, count::Int64, dimension::Int64) = begin
    result = begin
        left = (start:(start + count - 1),)
        right = (1:count, axes(count, dimension))
        shape = Base.Broadcast.broadcast_shape(left, right)
        first(shape[1]) + length(shape[2]) + length(axes(count))
    end
end

const LENGTHS = (0, 1, 3, 17)
frequencies(n) = [(pi * k / 4)^2 for k in 1:n]

@testset "cpp_source: axes(x, d) and axes(x) are runtime ranges" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    weights = prepare(axes_weights; want = :total)
    loops = prepare(axes_loops; want = :result)
    cells = prepare(cell_axes; want = :total)
    ranges = prepare(range_axes; want = :result)
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(axes_weights; want = :total, name = :axes_weights, runtime),
                   cpp_source(axes_loops; want = :result, name = :axes_loops, runtime),
                   cpp_source(cell_axes; want = :total, name = :cell_axes, runtime),
                   cpp_source(range_axes; want = :result, name = :range_axes, runtime)]
        mktempdir() do dir
            source, library = joinpath(dir, "axes.cpp"), joinpath(dir, "axes." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                fw, fl = Libdl.dlsym(handle, :axes_weights), Libdl.dlsym(handle, :axes_loops)
                cell_entry = Libdl.dlsym(handle, :cell_axes)
                range_entry = Libdl.dlsym(handle, :range_axes)
                output = Ref{Int64}(-1)
                portable_cells(rows, cols, scales, height, width) =
                    ccall(cell_entry, Cint, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ptr{Float64},
                          Int64, Int64, Int64, Ref{Int64}), rows, length(rows), cols, length(cols),
                          scales, length(scales), height, width, output)
                for (rows, cols, height, width) in (([2, 1], [2, 3], 1, 1), ([1, 3], [4, 1], 3, 4),
                                                    ([0, 1], [1, 2], 0, 2), (Int64[], Int64[], 1, 1))
                    scales = ones(length(rows))
                    actual = if runtime === :portable
                        @test portable_cells(rows, cols, scales, height, width) == 0
                        output[]
                    else
                        ccall(cell_entry, Int64, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ptr{Float64},
                              Int64, Int64, Int64), rows, length(rows), cols, length(cols), scales,
                              length(scales), height, width)
                    end
                    @test actual == cells(rows, cols, scales, height, width)
                end
                for (start, count) in ((1, 3), (4, 1), (2, 0))
                    actual = if runtime === :portable
                        @test ccall(range_entry, Cint, (Int64, Int64, Int64, Ref{Int64}),
                                    start, count, 2, output) == 0
                        output[]
                    else
                        ccall(range_entry, Int64, (Int64, Int64, Int64), start, count, 2)
                    end
                    @test actual == ranges(start, count, 2)
                end
                if runtime === :portable
                    output[] = -1
                    @test_throws DimensionMismatch cells([2], [3], [1.0], 2, 4)
                    @test portable_cells([2], [3], [1.0], 2, 4) == 1
                    @test portable_cells([2], [3], Float64[], 1, 1) == 3
                    @test_throws DimensionMismatch ranges(2, 3, 1)
                    @test ccall(range_entry, Cint, (Int64, Int64, Int64, Ref{Int64}), 2, 3, 1, output) == 1
                    @test ccall(range_entry, Cint, (Int64, Int64, Int64, Ref{Int64}), 1, 3, 0, output) == 3
                    @test output[] == -1
                end
                result = Ref(NaN)
                # One compiled program for every length: the extent is data.
                for n in LENGTHS, rho in (0.5, 2.0)
                    omega2 = frequencies(n)
                    actual = if runtime === :portable
                        @test ccall(fw, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}),
                                    omega2, n, rho, result) == 0
                        result[]
                    else
                        ccall(fw, Float64, (Ptr{Float64}, Int64, Float64), omega2, n, rho)
                    end
                    @test actual ≈ weights(omega2, rho)
                end
                for n in LENGTHS, m in (0, 2, 3), d in (1, 2, 3)
                    x = [0.25 * k - 1.0 for k in 1:n]
                    actual = if runtime === :portable
                        @test ccall(fl, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}),
                                    x, n, m, d, result) == 0
                        result[]
                    else
                        ccall(fl, Float64, (Ptr{Float64}, Int64, Int64, Int64), x, n, m, d)
                    end
                    @test actual ≈ loops(x, m, d)
                end
                if runtime === :portable
                    # A dimension below 1 is Julia's BoundsError, status 3.
                    @test_throws BoundsError loops([1.0], 2, 0)
                    @test ccall(fl, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}),
                                [1.0], 1, 2, 0, result) == 3
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "cpp_source: static Enzyme reverse through a plate over axes(v, 1)" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    source = cpp_source(axes_lp; want = :lp, name = :axes_lp, runtime = :portable, gradient = :q)
    mktempdir() do dir
        file, ll, ell, bc = (joinpath(dir, "axes_lp" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        library = joinpath(dir, "axes_lp." * Libdl.dlext)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            fg = Libdl.dlsym(handle, :axes_lp_gradient)
            lp = prepare(axes_lp; want = :lp)
            for n in LENGTHS, q in ([0.7, 1.3], [-1.5, 0.25])
                omega2 = frequencies(n)
                value, dq = Ref(NaN), fill(NaN, 2)
                @test ccall(fg, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                            q, 2, omega2, n, value, dq) == 0
                @test value[] ≈ lp(q, omega2)
                # The closed form, an independent reference.
                e = exp.(-0.25 .* q[1]^2 .* omega2)
                @test dq ≈ [sum(q[2] .* e .* (-0.5 * q[1]) .* omega2; init = 0.0), sum(e; init = 0.0)] atol = 1e-12
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
