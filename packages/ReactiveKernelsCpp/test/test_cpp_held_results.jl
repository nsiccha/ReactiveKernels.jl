module CppHeldResultsTests
# An entry with array results is also two C functions: `name_hold` evaluates it
# and keeps the result in the workspace, `name_take` copies the result out. A
# caller that does not know the sizes needs one evaluation (snag
# wasm-binding-eva-75c74378). The R and JavaScript bindings call these
# (`test_cpp_bindings.jl`); here a C host does.
using ReactiveKernels, ReactiveKernelsCpp, Test
include("fixtures/cpp_nested_outputs.jl")

@kernel held_scaled(x::Vector{Float64}, s::Float64) = begin
    y = (log(s)) .* x
end
@kernel held_shifted(x::Vector{Float64}, s::Float64) = begin
    y = x .+ s
end
@kernel held_tail(x::Vector{Float64}) = begin
    y = view(x, 2:length(x))
end
@kernel held_parts(x::Vector{Float64}, y::Vector{Float64}) = begin
    pair = (x, y)
    table = hcat(x, y)
    total = sum(x) + sum(y)
end

@testset "C results held and taken" begin
    entries = [cpp_entry(held_scaled; want = :y, name = :scaled), cpp_entry(held_shifted; want = :y, name = :shifted),
               cpp_entry(held_tail; want = :y, name = :tail),
               cpp_entry(held_parts; want = (:pair, :table, :total), name = :parts),
               cpp_entry(grouped_rows; want = (:count, :rows), name = :grouped)]
    header = cpp_header(entries[1])
    @test occursin("int scaled_hold(rk_cpp_workspace* rk_workspace, const double* rk_x_data, int64_t rk_x_size, double rk_s, int64_t* rk_result_length);\n" *
        "int scaled_take(rk_cpp_workspace* rk_workspace, double* rk_result_data, int64_t rk_result_capacity, int64_t* rk_result_length);", header)
    @test occursin("int parts_hold(rk_cpp_workspace* rk_workspace, const parts_inputs* rk_inputs, parts_outputs* rk_outputs);\n" *
        "int parts_take(rk_cpp_workspace* rk_workspace, parts_outputs* rk_outputs);", cpp_header(entries[4]))
    # The plan stands once in the source, and an entry of numbers alone has no such functions.
    @test all(e -> count("rk_$(e.name)_value(rk_cpp::context& rk_context", e.source) == 1, entries)
    total = cpp_entry(held_parts; want = :total, name = :total)
    @test !occursin("total_hold", total.source) && !occursin("rk_total_value(", total.source)

    cc, cxx = Sys.which("cc"), Sys.which("c++")
    if cc === nothing || cxx === nothing
        @test_skip "The host of held results needs C11 and C++17 compilers"
    else
        mktempdir() do dir
            write(joinpath(dir, "kernel.cpp"), join(getfield.(entries, :source), "\n"))
            write(joinpath(dir, "kernel.h"), join(cpp_header.(entries), "\n"))
            host = joinpath(@__DIR__, "fixtures", "cpp_held_results.c")
            check(name, c, flags) = begin
                run(`$cc -std=c11 -Wall -Wextra -Werror -I$dir $c $flags -c $host -o $dir/$name.host.o`)
                run(`$cxx -std=c++17 -O2 -fno-exceptions $flags -c $dir/kernel.cpp -o $dir/$name.kernel.o`)
                wrap = isempty(c) ? `` : `-Wl,--wrap=malloc`
                run(`$cxx $flags $wrap $dir/$name.host.o $dir/$name.kernel.o -o $dir/$name`)
                success(pipeline(`$dir/$name`; stdout, stderr))
            end
            # Linux's linker counts the allocations.
            @test check("counted", Sys.islinux() ? `-DRK_COUNT_ALLOCATIONS` : ``, ``)
            # Leaks and reads of freed blocks, where the compiler has the sanitizer.
            write(joinpath(dir, "probe.cpp"), "int main() { return 0; }\n")
            sanitize = `-fsanitize=address,undefined -fno-sanitize-recover=undefined`
            if success(pipeline(`$cxx $sanitize $dir/probe.cpp -o $dir/probe`; stdout = devnull, stderr = devnull)) &&
                    success(pipeline(`$dir/probe`; stdout = devnull, stderr = devnull))
                @test check("sanitized", ``, sanitize)
            else
                @test_skip "the leak check needs a compiler with AddressSanitizer"
            end
        end
    end
end
end
