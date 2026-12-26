module CppGroupedSumTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: _grouped_sum

# `_grouped_sum` is the optional sum producer of a port that also has a direct
# formula (`duplicate_cells.jl`). Without bound data the planner may choose it
# for an entry, so `cpp_source` translates it as the sum of its rows plus its
# offset. ReactiveKernelsPPL's `test_cpp_source.jl` has the end-to-end case:
# the fused Binomial form, whose coefficient a C++ entry takes as an input.
@kernel grouped_total(xs::Vector{Float64}) = begin total = _grouped_sum(xs) end
@kernel grouped_offset(xs::Vector{Float64}, c::Float64) = begin total = _grouped_sum(xs, c) end

@testset "C++ of the optional grouped sum" begin
    sources = [cpp_source(spec; want = :total, name, runtime = :portable)
               for (spec, name) in ((grouped_total, :grouped_total), (grouped_offset, :grouped_offset))]
    @test all(s -> occursin("rk_cpp::sum<double>(", s), sources)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the entries"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "grouped.cpp"), joinpath(dir, "grouped." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                total = Libdl.dlsym(handle, :grouped_total)
                offset = Libdl.dlsym(handle, :grouped_offset)
                # Dyadic rows, so every summation order gives the same total.
                for xs in ([0.5, -1.25, 3.0], Float64[])
                    out = Ref(NaN)
                    @test ccall(total, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        xs, length(xs), out) == 0
                    @test out[] == sum(xs)
                    @test ccall(offset, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                        xs, length(xs), 2.5, out) == 0
                    @test out[] == sum(xs) + 2.5
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
