module CppStableNamesTests

using ReactiveKernels, Test
using ReactiveKernels: cpp_source

# A composed call whose typed formals the caller does not prove keeps a private
# `gensym(:checked_call)` boundary. Julia's gensym counter is process-wide, so
# the same program built in a fresh process and in a session that had built
# other kernels first numbered that boundary differently, and `cpp_source`
# spelled the number into the emitted C++ (`rk___checked_call_5092` versus
# `rk___checked_call_1254`): one model gave two source texts and two hashes
# (snag `cpp-source-names-73c294bc`). The emitted text now follows the
# program's structure alone.
const DEFINITIONS = (
    :(using ReactiveKernels),
    :(@kernel checked_child(y::Float64, mu::Float64) = begin
        lp = -abs2(y - mu)
    end),
    :(@kernel checked_caller(y, mu) = begin
        near = checked_child(y, mu)
        far = checked_child(y, 2.0 * mu)
        total = near + far
    end),
)

function build_caller()
    m = Module()
    foreach(ex -> Core.eval(m, ex), DEFINITIONS)
    Base.invokelatest(getfield, m, :checked_caller)
end

checked_names(spec) = sort!([String(v.name) for v in values(getfield(spec, :graph).values)
                             if occursin("checked_call", String(v.name))])

emit(spec, runtime) = cpp_source(spec; want = :total, name = :checked_total, runtime,
                                 types = (; y = Float64, mu = Float64))

@testset "cpp_source emits one text for one program whatever ran before it" begin
    first_build = build_caller()
    foreach(_ -> gensym(:unrelated), 1:20_000)
    second_build = build_caller()
    # Positive control: the two builds carry differently numbered boundaries,
    # with a different number of digits.
    first_names, second_names = checked_names(first_build), checked_names(second_build)
    @test length(first_names) == length(second_names) == 2
    @test isdisjoint(first_names, second_names)
    for runtime in (:exceptions, :portable)
        first_source, second_source = emit(first_build, runtime), emit(second_build, runtime)
        @test first_source == second_source
        # Both boundaries are emitted, numbered in emission order.
        @test occursin("auto rk___checked_call = ", first_source)
        @test occursin("auto rk___checked_call_2 = ", first_source)
        @test !occursin(r"checked_call_\d{3,}", first_source)
    end
end

end
