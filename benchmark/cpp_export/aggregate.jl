# Deterministic acceptance of the aggregate interface through ordinary Enzyme
# and LLVM-CBE. Run in an RK consumer environment with Enzyme available:
#   julia --project=<env> benchmark/cpp_export/aggregate.jl <new artifact dir>
# Add --primal-only to check the C ABI independently of derivative generation.
# The default requires both ordinary reverse routes to pass.
# RK_CPP_ENZYME_PLUGIN, RK_CPP_CBE name the maintained tools; optionally set
# RK_CPP_ENZYME_CLANG / RK_CPP_ENZYME_OPT (defaults clang++-21 / opt-21).
using ReactiveKernels, ReactiveKernelsCpp, Enzyme, Test
include(joinpath(@__DIR__, "..", "..", "packages", "ReactiveKernelsCpp", "test", "fixtures", "cpp_aggregate_kernels.jl"))

const transition_native = prepare(aggregate_transition; want = (:result, :score))
function native_loss(theta, n, active)
    x = zeros(n)
    bank = zeros(n, 2)
    for i in 1:n
        x[i] = i
    end
    state, score = transition_native((3.0, x), bank, 4, active, 1, theta)
    state[1][1] + sum(state[1][2]) + score
end

primal_only = "--primal-only" in ARGS
output = abspath(only(filter(!=("--primal-only"), ARGS)))
ispath(output) && error("artifact directory already exists: $output")
mkpath(output)
native_derivatives = Dict{Tuple{Int,Bool},Float64}()
if !primal_only
    @testset "Native ordinary reverse" begin
        for n in (0, 1, 7, 32), active in (false, true)
            active && n == 0 && continue
            native = Enzyme.autodiff(Reverse, native_loss, Active(2.0), Const(n), Const(active))[1][1]
            native_derivatives[(n, active)] = native
            @test native ≈ (active ? 8.5 : 5.0)
        end
    end
    write(joinpath(output, "native-ad.txt"), repr(native_derivatives) * "\n")
end
sources = aggregate_fixture_sources()
derivative_source = raw"""
static double aggregate_loss(double theta, int64_t n, bool active) {
  double x[32] = {}, bank[64] = {}, result[64] = {};
  for (int64_t i = 0; i < n; ++i) x[i] = i + 1;
  agg_transition_inputs in = {{3.0, {x, n}}, {bank, n, 2}, 4, active, 1, theta};
  agg_transition_outputs out = {};
  out.rk_result.item_1.item_2.data = result;
  out.rk_result.item_1.item_2.capacity = 64;
  if (agg_transition(&in, &out)) return -1e300;
  double value = out.rk_result.item_1.item_1 + out.rk_score;
  for (int64_t i = 0; i < 2 * n; ++i) value += result[i];
  return value;
}
extern "C" double __enzyme_autodiff(void*, ...);
extern "C" double agg_derivative(double theta, int64_t n, bool active) {
  return __enzyme_autodiff((void*)aggregate_loss, theta, n, active);
}
"""
write(joinpath(output, "aggregate.cpp"), join(sources, "\n") * (primal_only ? "" : derivative_source))
clang = get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")
opt = get(ENV, "RK_CPP_ENZYME_OPT", "opt-21")
plugin, cbe = ENV["RK_CPP_ENZYME_PLUGIN"], ENV["RK_CPP_CBE"]
exportdir = joinpath(output, "export")
run(`python3 $(@__DIR__)/export.py $output/aggregate.cpp $exportdir --clang $clang --opt $opt --enzyme $plugin --cbe $cbe`)
host = joinpath(@__DIR__, "..", "..", "packages", "ReactiveKernelsCpp", "test", "fixtures", "cpp_aggregate_host.c")
cc = get(ENV, "CC", "cc")
defines = primal_only ? String[] : ["-DRK_AGGREGATE_AD"]
run(`$cc -std=c11 -O2 $defines -I$exportdir -c $host -o $output/host.o`)
run(`$cc -std=c11 -O2 -c $exportdir/kernel.c -o $output/kernel.o`)
run(`$cc $output/host.o $output/kernel.o -lm -o $output/check`)
result = read(`$output/check`, String)
write(joinpath(output, "c-checks.txt"), result)
print(result)

if !primal_only
@testset "Native and C ordinary reverse" begin
    rows = filter(l -> startswith(l, "AD "), split(result, '\n'))
    @test length(rows) == 7
    for row in rows
        _, n, flag, theta, derivative = split(row)
        n, active, theta = parse(Int, n), parse(Bool, flag), parse(Float64, theta)
        native = native_derivatives[(n, active)]
        expected = 4.0 + (active ? 4.0 + inv(theta) : 1.0)
        @test native ≈ expected
        @test parse(Float64, derivative) ≈ native
    end
end
end
