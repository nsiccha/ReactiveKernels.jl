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
@kernel checked_child(y::Float64, mu::Float64) = begin
    lp = (mu - y) * (y - mu)
end

@kernel checked_caller(y, mu) = begin
    near = checked_child(y, mu)
    far = checked_child(y, 2.0 * mu)
    total = near + far
end

# Each top-level statement is expanded when it runs, so the same program
# defined again after this one mints its boundaries from a later counter.
foreach(_ -> gensym(:unrelated), 1:20_000)

@kernel checked_caller_again(y, mu) = begin
    near = checked_child(y, mu)
    far = checked_child(y, 2.0 * mu)
    total = near + far
end

checked_names(spec) = sort!([String(v.name) for v in values(getfield(spec, :graph).values)
                             if occursin("checked_call", String(v.name))])

emit(spec, runtime) = cpp_source(spec; want = :total, name = :checked_total, runtime,
                                 types = (; y = Float64, mu = Float64))

@testset "cpp_source emits one text for one program whatever ran before it" begin
    # Positive control: the two definitions carry differently numbered
    # boundaries.
    first_names, second_names = checked_names(checked_caller), checked_names(checked_caller_again)
    @test length(first_names) == length(second_names) == 2
    @test isdisjoint(first_names, second_names)
    for runtime in (:exceptions, :portable)
        first_source = emit(checked_caller, runtime)
        @test emit(checked_caller_again, runtime) == first_source
        # Both boundaries are emitted, numbered in emission order.
        @test occursin("auto rk___checked_call = ", first_source)
        @test occursin("auto rk___checked_call_2 = ", first_source)
        @test !occursin(r"checked_call_\d{3,}", first_source)
    end
end

end
