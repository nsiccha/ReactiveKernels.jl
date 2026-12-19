# Included inside CppAuthoredErrorTests, sharing its guarded source kernels.
using Enzyme

@testset "Ordinary reverse through authored C++ error guards" begin
    specs = (checked_repeat, helper_guard, short_guard, first_error, check_argument, check_in_arm)
    natives = [prepare(spec; want=:result) for spec in specs]
    counts = (0, 1, 7)
    reference = [Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
        Enzyme.Active(1.5), Enzyme.Const(count))[1][1]
        for native in natives, count in counts]
    @test reference ≈ [1.0 1.0 1.0; 3.0 3.0 3.0; 3.0 3.0 3.0;
                       fill(0.5 / sqrt(1.5), 1, 3); fill(1 / 1.5, 1, 3); 3.0 3.0 3.0]

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for runtime in (:portable, :exceptions)
            sources = [cpp_source(spec; want=:result, name=Symbol("guarded_", i), runtime)
                       for (i, spec) in enumerate(specs)]
            push!(sources, """
                #include <cstdio>
                extern "C" { extern int enzyme_const;
                    double __enzyme_autodiff(void*, ...); }
                """)
            for i in eachindex(specs)
                call = runtime === :portable ?
                    "double out = 0; if (guarded_$i(x, n, &out)) return 1e300; return out;" :
                    "return guarded_$i(x, n);"
                push!(sources, "static double f$i(double x, int64_t n) { $call }")
            end
            push!(sources, "int main() { for (int64_t n : {0, 1, 7}) {")
            for i in eachindex(specs)
                push!(sources, "std::printf(\"%.17g %.17g\\n\", f$i(1.5, n), __enzyme_autodiff((void*)f$i, 1.5, enzyme_const, n));")
            end
            push!(sources, "} }")
            mktempdir() do directory
                source, primal, differentiated, executable =
                    [joinpath(directory, name) for name in ("guards.cpp", "primal.ll", "reverse.ll", "reverse")]
                write(source, join(sources, "\n"))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$clang -std=c++17 -O2 $flags -S -emit-llvm $source -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $differentiated`)
                run(`$clang -O2 $differentiated -o $executable`)
                rows = [parse.(Float64, split(line)) for line in readlines(`$executable`)]
                @test length(rows) == length(specs) * length(counts)
                for (j, count) in enumerate(counts), (i, native) in enumerate(natives)
                    @test rows[(j - 1) * length(specs) + i] ≈ [native(1.5, count), reference[i, j]]
                end
            end
        end
    end
end
