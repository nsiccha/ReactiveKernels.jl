module CppAggregateTests
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("fixtures/cpp_aggregate_kernels.jl")

# A fresh entry does not make its sibling, the input, one to write into.
const MIXED_OWNERSHIP = :(@kernel mixed_ownership(x::Vector{Float64}) = begin
    result = begin
        pair = (copy(x), x)
        pair[2][1] = 0.0
        pair[1]
    end
end)

@testset "Portable aggregate C ABI" begin
    sources = aggregate_fixture_sources()
    @test all(s -> !occursin("__RK_CPP_ERROR_RETURN__", s), sources)
    @test !occursin("boost/", join(sources))
    @test occursin("for (", sources[1])
    @test occursin("const agg_transition_inputs*", cpp_header(sources[1]))
    @test cpp_header(aggregate_swap; want = :result, name = :agg_swap, runtime = :portable) == cpp_header(sources[2])
    # The portable boundary promises to leave caller inputs untouched during evaluation:
    # `@kernel` refuses the write, so there is no kernel to translate.
    refusal = try
        Core.eval(@__MODULE__, MIXED_OWNERSHIP)
        "accepted"
    catch e
        e = e isa LoadError ? e.error : e
        e isa ArgumentError ? e.msg : rethrow()
    end
    @test occursin("writes into `x`, an input of the kernel", refusal)

    native = prepare(aggregate_transition; want = (:result, :score))
    for n in (0, 1, 7, 32), active in (false, true)
        active && n == 0 && continue
        x, bank = collect(1.0:n), reshape(collect(0.0:(2n - 1)), n, 2)
        saved = copy(bank)
        state, score = native((3.0, x), bank, 4, active, 1, 2.0)
        @test state[1][1] == 11.0
        @test state[2] == (total = sum(x), values = x)
        expected = copy(bank)
        active && (expected[1, end] += 8.0)
        @test state[1][2] == expected
        @test bank == saved
        @test score == (active ? log(2.0) : 2.0)
        # Source depends on the type/rank, never on this input's dimensions.
        @test cpp_source(aggregate_transition; want = (:result, :score), name = :agg_transition,
                         runtime = :portable, types = (typeof((3.0, x)), typeof(bank), Int64, Bool, Int64, Float64)) == sources[1]
    end

    compiler, ccompiler = Sys.which("c++"), Sys.which("cc")
    if compiler === nothing || ccompiler === nothing
        @test_skip "C and C++ compilers are needed for aggregate ABI checks"
    else
        mktempdir() do dir
            write(joinpath(dir, "kernel.cpp"), join(sources, "\n"))
            write(joinpath(dir, "kernel.h"), join(cpp_header.(sources), "\n"))
            host = joinpath(@__DIR__, "fixtures", "cpp_aggregate_host.c")
            run(`$ccompiler -std=c11 -Wall -Wextra -Werror -I$dir -c $host -o $dir/host.o`)
            run(`$compiler -std=c++17 -O1 -fno-exceptions -c $dir/kernel.cpp -o $dir/kernel.o`)
            run(`$compiler $dir/host.o $dir/kernel.o -o $dir/check`)
            @test occursin("checks passed", read(`$dir/check`, String))
        end
    end
end
end
