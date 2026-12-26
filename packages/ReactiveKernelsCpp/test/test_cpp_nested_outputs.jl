module CppNestedOutputsTests
using ReactiveKernels, ReactiveKernelsCpp, Test
include("fixtures/cpp_nested_outputs.jl")

@kernel echo_rows(rows::Vector{Vector{Int64}}, k::Int64, enabled::Bool) = begin
    result = (rows, enabled ? rows[k] : rows[1])
end

@testset "Caller-owned nested C results" begin
    entries = nested_output_entries()
    push!(entries, cpp_entry(echo_rows; want=:result, name=:echo_rows))
    native = prepare(nested_rows; have=(:n,), want=(:result, :rows))
    for n in (0, 3, 257)
        @test native(n) == (n, [collect(1:n)])
    end
    grouped = prepare(grouped_rows; want=(:count, :rows))
    consume = prepare(read_rows; want=:total)
    for widths in (Int[], [0], [2, 0, 3], fill(1, 20000))
        count, rows = grouped(widths)
        @test count == length(widths)
        @test rows == [collect(1:n) for n in widths]
        @test consume(rows) == sum((g * sum(1:n) for (g, n) in enumerate(widths)); init=0)
        @test cpp_source(grouped_rows; want=(:count, :rows), name=:grouped, runtime=:portable,
                         types=(typeof(widths),)) == entries[3].source
    end
    @test occursin("rk_cpp::abi_pass::measure", entries[3].source)
    @test occursin("for (int64_t index_", entries[3].source)
    @test occursin("const int64_t* data", cpp_header(entries[1]))
    cc, cxx = Sys.which("cc"), Sys.which("c++")
    if cc === nothing || cxx === nothing
        @test_skip "The nested output host needs C11 and C++17 compilers"
    else
        mktempdir() do dir
            write(joinpath(dir, "kernel.cpp"), join(getfield.(entries, :source), "\n"))
            write(joinpath(dir, "kernel.h"), join(cpp_header.(entries), "\n"))
            host = joinpath(@__DIR__, "fixtures", "cpp_nested_outputs.c")
            run(`$cc -std=c11 -Wall -Wextra -Werror -I$dir -c $host -o $dir/host.o`)
            run(`$cxx -std=c++17 -O2 -fno-exceptions $dir/kernel.cpp $dir/host.o -o $dir/check`)
            @test success(pipeline(`$dir/check`; stdout, stderr))
        end
    end
end
end
